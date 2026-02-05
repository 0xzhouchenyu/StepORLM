import argparse
import json
import os
from typing import Dict, List
import concurrent.futures
import requests
import re

from openai import OpenAI
from vllm import LLM, SamplingParams
from tqdm import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

TEMPLATES = {
    "q2mc_en": {
        "system": """You are a helpful assistant with expertise in mathematical modeling, Python code and the COPT solver. When the User provides an optimization question, you will analyze it, build a detailed mathematical model, and provide the COPT code to solve it.

Your response should follow these steps:
1. Problem Description
2. Sets and Parameters
3. Decision Variables
4. Objective Function
5. Constraints
6. Mathematical Model
7. Nonlinear Relationships
8. Final Model
9. Python Code Using `coptpy`

Please enclose the content within `<step>...</step>`.\n.""",
        "user": """Below is an optimization modeling question. Build a mathematical model and corresponding python code using `coptpy` that appropriately addresses the question: 
{Question}
        * Make sure to import necessary packages, such as 'import coptpy as cp' and 'from coptpy import COPT'.
        * When you create a model make sure to use 'env = cp.Envr()' and 'model = env.createModel'
        * When you add a variable, use 'vtype = COPT.'
        * Do not name variables and constraints
        * Use '.addConstr' or '.addConstrs' to add constraints. If you want to set 'lb' or 'ub' as infinity, please use 'lb=COPT.INFINITY' or 'ub=COPT.INFINITY' instead of 'cp.INFINITY'.
        * When you set objective, you should use the 'model.setObjective' method and use 'COPT.MINIMIZE' or 'COPT.MAXIMIZE'.
        * Do not use 'model.optimize()'.
        * Make sure to use 'model.solve()' to solve the question.
        * The code output statement is:
            if model.status == COPT.OPTIMAL:
                solution = {var.getName(): var.X for var in model.getVars()}
                print('Just print the best obj:', model.ObjVal)
            else:
                print('No Solution')
Think step by step."""
    },
}


def load_data(data_file: str, prompt_template: str) -> List[Dict]:
    samples = []
    with open(data_file, 'r', encoding='utf-8') as fd:
        for line in fd:
            example = json.loads(line)
            template = TEMPLATES[prompt_template]

            lang = prompt_template[-2:]
            question_key = f"{lang}_question"
            model_key = f"{lang}_math_model"

            system_prompt = template["system"]
            user_prompt = template["user"]
            
            user_prompt = user_prompt.replace("{Question}", example[question_key])
            
            if "qm" in prompt_template:
                if isinstance(example[model_key], list):
                    user_prompt = user_prompt.replace("{Model}", example[model_key][0])
                else:
                    user_prompt = user_prompt.replace("{Model}", example[model_key])

            user_prompt = user_prompt.strip()

            example_t = {k: v for k, v in example.items() if k not in ["prompt", "system_prompt", "user_prompt"]}
            example_t["system_prompt"] = system_prompt
            example_t["user_prompt"] = user_prompt
            example_t["prompt"] = f"{system_prompt}\n\n{user_prompt}"
            samples.append(example_t)

    print(f"Loaded {len(samples)} samples from '{data_file}'")

    for i, ex in enumerate(samples):
        if "id" not in ex:
            ex["id"] = i

    return samples


def init_model(args):
    if args.use_openai_api:
        return None
    else:
        model = LLM(
            model=args.model_name_or_path,
            tensor_parallel_size=args.tensor_parallel_size,
            trust_remote_code=True
        )
        print("Model initialized.")
        return model


def get_sampling_params(args):
    stop_tokens = ["</s>"]
    if args.decoding_method == "greedy":
        return SamplingParams(
            n=args.topk,
            temperature=0,
            top_p=1,
            top_k=1,
            max_tokens=args.max_tokens,
            stop=stop_tokens,
            repetition_penalty=args.repetition_penalty,
            skip_special_tokens=False,
        )
    elif args.decoding_method == "sampling":
        return SamplingParams(
            n=args.topk,
            temperature=0.6,
            top_p=0.95,
            max_tokens=args.max_tokens,
            stop=stop_tokens,
            repetition_penalty=args.repetition_penalty,
            skip_special_tokens=False,
        )
    else:
        raise ValueError(f"Unsupported decoding method: {args.decoding_method}")


def generate_with_openai(system_prompt: str, user_prompt: str, ex_id, args):
    api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY", "")
    client = OpenAI(
        api_key=api_key,
        base_url=args.openai_base_url
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    response = client.chat.completions.create(
        model=args.openai_model,
        messages=messages,
        max_tokens=args.max_tokens,
        temperature=0.6 if args.decoding_method == "sampling" else 0,
        n=args.topk
    )

    result_text = str(response.choices[0].message.content)
    
    reasoning_content = None
    if hasattr(response.choices[0].message, 'reasoning_content'):
        reasoning_content = str(response.choices[0].message.reasoning_content)
        
    print(f"Generated for id={ex_id}")
    return result_text, reasoning_content


def extract_code_block(llm_output: str) -> str:
    """
    Extract Python code from ```python ... ``` blocks using regex.
    Returns empty string if no match is found.
    """
    pattern = r'```python(.*?)```'
    match = re.search(pattern, llm_output, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def generate_and_save(model, samples, sampling_params, args):
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, args.save_file)

    if args.raw_output_dir:
        os.makedirs(args.raw_output_dir, exist_ok=True)

    system_prompts = [ex["system_prompt"] for ex in samples]
    user_prompts = [ex["user_prompt"] for ex in samples]
    prompts = [ex["prompt"] for ex in samples]
    ids = [ex["id"] for ex in samples]

    if not args.use_openai_api:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    else:
        tokenizer = None

    generations_k = [[] for _ in ids]

    for i in range(args.passk):
        if args.use_openai_api:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                futures = []
                for system_prompt, user_prompt, ex_id in zip(system_prompts, user_prompts, ids):
                    futures.append(executor.submit(generate_with_openai, system_prompt, user_prompt, ex_id, args))
                results = [f.result() for f in futures]
                reasoning_contents = None
        else:
            texts = []
            for system_prompt, user_prompt in zip(system_prompts, user_prompts):
                if tokenizer and tokenizer.chat_template:
                    msgs = [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ]
                    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    texts.append(text)
                else:
                    text = f"{system_prompt}\n\n{user_prompt}"
                    texts.append(text)

            results = model.generate(texts, sampling_params)
            results = [g.outputs[0].text for g in results]

        for idx, content in enumerate(results):
            generations_k[idx].append(content)

    with open(save_path, "w", encoding="utf-8") as fw:
        for example, prompt, outputs in tqdm(zip(samples, prompts, generations_k), total=len(samples)):
            updated_example = example.copy()
            updated_example[args.prompt_template + "_prompt"] = prompt
            updated_example["raw_generations"] = outputs

            if args.prompt_template in ["q2m_en", "q2m_zh"]:
                if isinstance(outputs[0], (tuple, list)):
                    updated_example[args.prompt_template[-2:] + "_math_model"] = [item[0] for item in outputs]
                else:
                    updated_example[args.prompt_template[-2:] + "_math_model"] = outputs

            elif args.prompt_template in [
                "qm2c_en", "qm2c_zh", "q2mc_en", "q2mc_zh"
            ]:
                final_codes = []
                for gen_idx, raw_code_text in enumerate(outputs):
                    if isinstance(raw_code_text, (tuple, list)):
                        raw_code_text = raw_code_text[0]
                    code_snippet = extract_code_block(raw_code_text)
                    if not code_snippet:
                        code_snippet = raw_code_text

                    final_codes.append(code_snippet)

                updated_example[args.prompt_template[-2:] + "_coptpy_code"] = final_codes

            else:
                raise ValueError(f"Unsupported prompt template: {args.prompt_template}")

            if args.verbose:
                print(f"--- PROMPT (ID={example['id']}) ---")
                print(prompt)
                print("--- OUTPUT (pass@k) ---")
                for j, out_str in enumerate(outputs):
                    print(f"[Generation {j+1}]:\n{out_str}\n")
                print("----------------------------------------------------")

            dump_str = json.dumps(updated_example, ensure_ascii=False)
            fw.write(dump_str + "\n")

    print(f"Saved {len(samples)} records to {save_path}")

    if args.raw_output_dir:
        for ex, outs in zip(samples, generations_k):
            ex_subdir = os.path.join(args.raw_output_dir, str(ex["id"]))
            os.makedirs(ex_subdir, exist_ok=True)

            with open(os.path.join(ex_subdir, "prompt.txt"), "w", encoding="utf-8") as pf:
                pf.write(ex["prompt"])

            for i, out_str in enumerate(outs, start=1):
                pass_file = os.path.join(ex_subdir, f"pass_{i}.txt")
                with open(pass_file, "w", encoding="utf-8") as of:
                    of.write(out_str)

        print(f"All raw generations saved to '{args.raw_output_dir}'.")


def main(args):
    data_samples = load_data(args.data_file, args.prompt_template)
    model = init_model(args)
    sampling_params = get_sampling_params(args) if not args.use_openai_api else None
    generate_and_save(model, data_samples, sampling_params, args)


def parse_args():
    parser = argparse.ArgumentParser(description="Optimized evaluation script for language models")
    parser.add_argument("--model_name_or_path", type=str, help="Path to the model")
    parser.add_argument("--data_file", type=str, required=True, help="Path to the input data file")
    parser.add_argument("--save_dir", type=str, required=True, help="Directory to save results")
    parser.add_argument("--save_file", type=str, default="generated.jsonl", help="Name of the output file")
    parser.add_argument("--prompt_template", type=str, required=True,
                        choices=TEMPLATES.keys(),
                        help="Prompt template to use")

    parser.add_argument("--tensor_parallel_size", type=int, default=8, help="Number of GPUs to use")
    parser.add_argument("--topk", type=int, default=1, help="Number of generations per prompt")
    parser.add_argument("--decoding_method", type=str, default="greedy",
                        choices=["greedy", "sampling"],
                        help="Decoding method")
    parser.add_argument("--max_tokens", type=int, default=8192, help="Maximum number of tokens to generate")
    parser.add_argument("--repetition_penalty", type=float, default=1.0, help="Repetition penalty")
    parser.add_argument("--verbose", action="store_true", help="Print verbose output")

    # OpenAI
    parser.add_argument("--use_openai_api", action="store_true", help="Use OpenAI API instead of local model")
    parser.add_argument("--openai_api_key", type=str, default=None, help="OpenAI API key (or set OPENAI_API_KEY)")
    parser.add_argument("--openai_base_url", type=str, default="https://api.openai.com/v1", help="OpenAI API base URL")
    parser.add_argument("--openai_model", type=str, default="gpt-4o-mini", help="OpenAI model to use")
    parser.add_argument("--max_workers", type=int, default=16, help="Number of workers for parallel generation")

    parser.add_argument("--passk", type=int, default=1, help="Number of top generations for pass@k")

    parser.add_argument("--raw_output_dir", type=str, default=None,
                        help="Directory to save raw generation outputs for each sample. If not set, won't save them.")

    return parser.parse_args()


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    args = parse_args()
    main(args)
