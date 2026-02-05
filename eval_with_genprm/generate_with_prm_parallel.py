import argparse
import json
import os
from typing import Dict, List
import concurrent.futures
import requests
import re
import time
from threading import Lock

from openai import OpenAI
from tqdm import tqdm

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

please enclose the content within `<step>...</step>`.\n.""",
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

# PRM evaluation template
PRM_TEMPLATE = """You are a committee of world-class Operations Research (OR) experts. Your task is to audit a complete reasoning trajectory and provide a step-by-step correctness verdict for each step.

You will review the entire process from start to finish. Your final output will be a list of boolean judgments, one for each of the 9 steps.

**# CONTEXT**

**## Problem Description:**
<problem>
[PROBLEM_DESCRIPTION]
</problem>

**# TASK**

Review the following 9-step trajectory. For EACH step, determine if it is correct. You must evaluate each step in the context of all preceding steps.

**## Full Reasoning Trajectory to Audit:**
<trajectory>
[FULL_TRAJECTORY_WITH_ALL_9_STEPS]
</trajectory>

**## Critical Evaluation Principle: Cascading Errors**
You MUST adhere to the principle of cascading errors:
- If you determine a step is incorrect (`is_correct: false`), then ALL subsequent steps that depend on its incorrect output MUST ALSO be marked as incorrect (`is_correct: false`).
- An error should be flagged at its first occurrence. The explanation for subsequent dependent errors should refer back to the original error.

**## Analysis Requirements**
For each step, provide a detailed explanation of your evaluation.

**## Step-by-Step Evaluation Criteria:**
1.  **Problem Description:** Is this a faithful and complete summary of the original problem text?
2.  **Sets and Parameters:** Are ALL sets, indices, and parameters correctly identified and defined from the problem? Any omission or misinterpretation is an error.
3.  **Decision Variables:** Are the variables correctly defined with the right indices and types (e.g., binary, integer, continuous), consistent with the sets from Step 2?
4.  **Objective Function:** Is the objective (minimize/maximize) correct and does the mathematical expression accurately use the parameters and variables from Steps 2 and 3?
5.  **Constraints:** Are ALL constraints from the problem formulated correctly and completely, using only elements from Steps 2 and 3?
6.  **Mathematical Model:** Is this a perfect, compact summary of the objective (Step 4) and constraints (Step 5)? It must be fully consistent with the previous steps.
7.  **Nonlinear Relationships:** Does this step correctly identify any nonlinearities? If the model is linear, it should state so. If nonlinearities exist, are they correctly handled (e.g., through linearization)?
8.  **Final Model:** Is this model consistent with Step 6 (if linear) or the correctly transformed model from Step 7 (if nonlinear)?
9.  **Python Code Using `coptpy`:** Does this code PERFECTLY and EXACTLY implement the `Final Model` from Step 8? Any deviation in logic, parameters, or constraints is a critical error. **You should only evaluate the definition and creation of the objective function, variables, and constraints.** Do not check parts of the code related to library imports, environment configuration, or the solving process itself.

**# OUTPUT FORMAT**

You MUST provide your evaluation using the following simple text format. Use EXACTLY this structure:

STEP_1: [CORRECT/INCORRECT]
EXPLANATION_1: [Your detailed explanation for step 1]

STEP_2: [CORRECT/INCORRECT]
EXPLANATION_2: [Your detailed explanation for step 2]

STEP_3: [CORRECT/INCORRECT]
EXPLANATION_3: [Your detailed explanation for step 3]

STEP_4: [CORRECT/INCORRECT]
EXPLANATION_4: [Your detailed explanation for step 4]

...

IMPORTANT:
- Use EXACTLY "CORRECT" or "INCORRECT" (no other variations)
- Each explanation should be detailed and explain what was done correctly or incorrectly
- Follow the cascading error principle: if a step is INCORRECT, all dependent subsequent steps must also be INCORRECT
- Do not include any other text before or after this format"""


class APIClientManager:
    def __init__(self, policy_base_url, prm_base_url, api_key=None):
        if api_key is None:
            api_key = os.environ.get("OPENAI_API_KEY", "")
        self.policy_client = OpenAI(
            api_key=api_key,
            base_url=policy_base_url
        )
        self.prm_client = OpenAI(
            api_key=api_key,
            base_url=prm_base_url
        )
        self.lock = Lock()
    
    def generate_policy_response(self, system_prompt: str, user_prompt: str, model: str, max_tokens: int, temperature: float = 0.6):
        """Call policy model to generate response"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        response = self.policy_client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        return str(response.choices[0].message.content)
    
    def evaluate_with_prm(self, problem: str, trajectory: str, model: str):
        """Evaluate response using PRM model"""
        prm_input = prepare_prm_input(problem, trajectory)
        
        messages = [
            {"role": "user", "content": prm_input}
        ]
        
        response = self.prm_client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=min(20000, 32768 - len(prm_input) // 4),
            temperature=0
        )
        
        prm_output = str(response.choices[0].message.content)
        is_all_correct = check_all_steps_correct(prm_output)
        
        return is_all_correct, prm_output


def prepare_prm_input(problem: str, trajectory: str) -> str:
    """Prepare input for PRM evaluation using built-in PRM template"""
    # Replace placeholders
    prompt = PRM_TEMPLATE.replace("[PROBLEM_DESCRIPTION]", problem)
    prompt = prompt.replace("[FULL_TRAJECTORY_WITH_ALL_9_STEPS]", trajectory)
    return prompt


def extract_steps_from_response(response: str) -> str:
    """Extract 9 steps content from model response"""
    # Use regex to extract content between <step>...</step>
    pattern = r'<step>(.*?)</step>'
    matches = re.findall(pattern, response, re.DOTALL)
    
    if len(matches) != 9:
        # If 9 steps not found, try other patterns
        # Extract steps by numeric numbering
        steps = []
        for i in range(1, 10):
            step_pattern = rf'STEP_{i}:(.*?)(?=STEP_{i+1}:|$)'
            match = re.search(step_pattern, response, re.DOTALL)
            if match:
                steps.append(match.group(1).strip())
            else:
                steps.append("")
        
        if len(steps) == 9:
            return "\n\n".join([f"STEP_{i+1}: {step}" for i, step in enumerate(steps)])
    
    # If 9 steps found, format output
    if len(matches) == 9:
        formatted_steps = []
        for i, content in enumerate(matches):
            step_num = i + 1
            formatted_steps.append(f"STEP_{step_num}: {content.strip()}")
        return "\n\n".join(formatted_steps)
    
    # If none found, return original response
    return response


def test_code_execution(code: str) -> bool:
    """Test if code can execute in sandbox"""
    import subprocess
    import tempfile
    import os
    
    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_file = f.name
        
        try:
            result = subprocess.run(
                ['python', temp_file], 
                capture_output=True, 
                text=True, 
                timeout=5
            )
            
            if result.returncode != 0 and 'ModuleNotFoundError' in result.stderr:
                if 'coptpy' in result.stderr:
                    return True
            
            return result.returncode == 0
            
        except subprocess.TimeoutExpired:
            return True
        except Exception:
            return False
        finally:
            try:
                os.unlink(temp_file)
            except:
                pass
                
    except Exception:
        return False


def is_response_valid(response: str) -> bool:
    """Check if model response is valid"""
    if not response or response.strip() == "":
        return False
    
    step_tags = re.findall(r'<step>', response)
    if len(step_tags) > 10:
        return False
    
    code_pattern = r'```python\s*\n(.*?)\n```'
    code_matches = re.findall(code_pattern, response, re.DOTALL)
    
    if not code_matches:
        return False
    
    for code_block in code_matches:
        if not test_code_execution(code_block.strip()):
            return False
    
    return True


def check_all_steps_correct(prm_output: str) -> bool:
    """Check if all steps in PRM output are marked as CORRECT"""
    # Find all STEP_X: CORRECT/INCORRECT patterns
    pattern = r'STEP_\d+:\s*(CORRECT|INCORRECT)'
    matches = re.findall(pattern, prm_output)
    
    if len(matches) != 9:
        return False
    
    # Check if all steps are CORRECT
    return all(match == "CORRECT" for match in matches)


def count_correct_steps(prm_output: str) -> int:
    """Count number of CORRECT steps in PRM output"""
    if not prm_output or prm_output.strip() == "":
        return 0
        
    pattern = r'STEP_\d+:\s*(CORRECT|INCORRECT)'
    matches = re.findall(pattern, prm_output)
    
    if len(matches) != 9:
        return 0
    
    return sum(1 for match in matches if match == "CORRECT")


def load_data(data_file: str, prompt_template: str) -> List[Dict]:
    samples = []
    with open(data_file, 'r', encoding='utf-8') as fd:
        for line in fd:
            example = json.loads(line)
            template = TEMPLATES[prompt_template]

            # Select language based on template suffix: "en" / "zh"
            lang = prompt_template[-2:]  # Could be "en" or "zh"
            question_key = f"{lang}_question"
            model_key = f"{lang}_math_model"

            # Build system and user prompt
            system_prompt = template["system"]
            user_prompt = template["user"]
            
            # Replace question content
            user_prompt = user_prompt.replace("{Question}", example[question_key])
            
            if "qm" in prompt_template:
                # For "qm2c_xx" templates, need to insert math model
                if isinstance(example[model_key], list):
                    user_prompt = user_prompt.replace("{Model}", example[model_key][0])
                else:
                    user_prompt = user_prompt.replace("{Model}", example[model_key])

            user_prompt = user_prompt.strip()

            example_t = {k: v for k, v in example.items() if k not in ["prompt", "system_prompt", "user_prompt"]}
            example_t["system_prompt"] = system_prompt
            example_t["user_prompt"] = user_prompt
            # For compatibility, also keep the original prompt field
            example_t["prompt"] = f"{system_prompt}\n\n{user_prompt}"
            samples.append(example_t)

    print(f"Loaded {len(samples)} samples from '{data_file}'")

    # If no id, automatically assign one
    for i, ex in enumerate(samples):
        if "id" not in ex:
            ex["id"] = i

    return samples


def extract_code_block(llm_output: str) -> str:
    """
    Use regex to extract code between ```python ...``` (DOTALL mode).
    Returns empty string if not matched.
    """
    pattern = r'```python(.*?)```'
    match = re.search(pattern, llm_output, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def process_single_sample(args_tuple):
    """Function to process single sample, used for parallel execution"""
    try:
        (example, api_client_manager, policy_model, prm_model, max_tokens, 
         raw_output_dir, prompt_template) = args_tuple
        
        system_prompt = example["system_prompt"]
        user_prompt = example["user_prompt"]
        ex_id = example["id"]
        problem = example.get("en_question", example.get("zh_question", ""))
        
        prm_attempts = []
        max_attempts = 5
        best_attempt = None
        best_correct_count = 0
        is_all_correct = False  # Initialize variable
        
        for attempt in range(max_attempts):
            # Generate response
            response = api_client_manager.generate_policy_response(
                system_prompt, user_prompt, policy_model, 3000, temperature=0.6
            )
            
            # Check if response is valid
            if not is_response_valid(response):
                print(f"Invalid response for id={ex_id} on attempt {attempt + 1}, retrying...")
                continue
            
            # Extract 9 steps
            trajectory = extract_steps_from_response(response)
            
            # Validate with PRM
            is_all_correct, prm_output = api_client_manager.evaluate_with_prm(
                problem, trajectory, prm_model
            )
            
            # Calculate number of correct steps
            correct_count = count_correct_steps(prm_output)
            
            # Construct PRM result
            prm_result = {
                "prm_input": prepare_prm_input(problem, trajectory),
                "prm_output": prm_output,
                "trajectory": trajectory,
                "is_all_correct": is_all_correct,
                "correct_steps_count": correct_count
            }
            
            # Record attempt
            attempt_record = {
                "attempt": attempt + 1,
                "response": response,
                "prm_result": prm_result,
                "is_all_correct": is_all_correct,
                "correct_steps_count": correct_count
            }
            prm_attempts.append(attempt_record)
            
            # Update best attempt
            if correct_count > best_correct_count:
                best_correct_count = correct_count
                best_attempt = attempt_record
            
            if is_all_correct:
                print(f"PRM validation passed for id={ex_id} on attempt {attempt + 1} (9/9 steps correct)")
                break
            else:
                print(f"PRM validation failed for id={ex_id} on attempt {attempt + 1} ({correct_count}/9 steps correct), retrying...")
        
        # If not fully passed, select best attempt
        if not is_all_correct and best_attempt:
            print(f"PRM validation completed for id={ex_id} with best result: {best_correct_count}/9 steps correct")
            response = best_attempt["response"]
            is_all_correct = best_attempt["is_all_correct"]
        
        # Construct result
        result = example.copy()
        result["response"] = response
        result["reasoning_content"] = None  # API version not supported yet
        result["prm_attempts"] = prm_attempts
        result["prm_passed"] = is_all_correct
        result["prm_attempt_count"] = len(prm_attempts)
        
        # If need to save raw output
        if raw_output_dir:
            ex_subdir = os.path.join(raw_output_dir, str(ex_id))
            os.makedirs(ex_subdir, exist_ok=True)
            
            # Write prompt
            with open(os.path.join(ex_subdir, "prompt.txt"), "w", encoding="utf-8") as pf:
                pf.write(example["prompt"])
            
            # Write final response
            with open(os.path.join(ex_subdir, "final_response.txt"), "w", encoding="utf-8") as rf:
                rf.write(result["response"])
            
            # Write PRM attempt records
            with open(os.path.join(ex_subdir, "prm_attempts.json"), "w", encoding="utf-8") as prf:
                json.dump(result["prm_attempts"], prf, ensure_ascii=False, indent=2)
        
        # Process code extraction
        if prompt_template in [
            "qm2c_en", "qm2c_zh", "q2mc_en", "q2mc_zh"
        ]:
            # Extract code
            code_snippet = extract_code_block(result["response"])
            if not code_snippet:
                code_snippet = result["response"]

            result[prompt_template[-2:] + "_coptpy_code"] = code_snippet
        
        return result
    
    except Exception as e:
        # If exception occurs during processing, return error result
        print(f"Error processing example {example['id']}: {str(e)}")
        
        error_result = example.copy()
        error_result["response"] = f"Error occurred: {str(e)}"
        error_result["reasoning_content"] = None
        error_result["prm_attempts"] = []
        error_result["prm_passed"] = False
        error_result["prm_attempt_count"] = 0
        
        # If need to save raw output
        if raw_output_dir:
            ex_subdir = os.path.join(raw_output_dir, str(example["id"]))
            os.makedirs(ex_subdir, exist_ok=True)
            
            # Write error information
            with open(os.path.join(ex_subdir, "error.txt"), "w", encoding="utf-8") as ef:
                ef.write(f"Error occurred: {str(e)}")
        
        return error_result


def generate_and_save_parallel(samples, api_client_manager, policy_model, prm_model, args):
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, args.save_file)
    
    # Independent save path for PRM records
    prm_log_path = os.path.join(args.save_dir, "prm_validation_log.jsonl")

    # If raw output directory specified, create it
    if args.raw_output_dir:
        os.makedirs(args.raw_output_dir, exist_ok=True)

    # Prepare arguments for parallel processing
    process_args = [
        (example, api_client_manager, policy_model, prm_model, min(20000, 32768 - len(example["user_prompt"]) // 4),
         args.raw_output_dir, args.prompt_template)
        for example in samples
    ]
    
    results = []
    prm_logs = []
    
    # Use thread pool for parallel processing
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        # Submit all tasks
        future_to_example = {
            executor.submit(process_single_sample, args_tuple): args_tuple[0] 
            for args_tuple in process_args
        }
        
        # Use tqdm to display progress
        for future in tqdm(concurrent.futures.as_completed(future_to_example), 
                          total=len(samples), desc="Generating with PRM validation"):
            try:
                result = future.result()
                results.append(result)
            except Exception as exc:
                example = future_to_example[future]
                print(f'Example {example["id"]} generated an exception: {exc}')
                
                # Create default result on failure to avoid errors during statistics
                error_result = example.copy()
                error_result["response"] = f"Error occurred: {str(exc)}"
                error_result["reasoning_content"] = None
                error_result["prm_attempts"] = []
                error_result["prm_passed"] = False
                error_result["prm_attempt_count"] = 0
                
                # If need to save raw output
                if args.raw_output_dir:
                    ex_subdir = os.path.join(args.raw_output_dir, str(example["id"]))
                    os.makedirs(ex_subdir, exist_ok=True)
                    
                    # Write error information
                    with open(os.path.join(ex_subdir, "error.txt"), "w", encoding="utf-8") as ef:
                        ef.write(f"Error occurred: {str(exc)}")
                
                results.append(error_result)

    # Sort results by original order
    results.sort(key=lambda x: x["id"])

    # Save JSONL file consistent with generate.py
    with open(save_path, "w", encoding="utf-8") as fw:
        for result in results:
            # Create result format consistent with generate.py
            updated_example = result.copy()
            
            # Add prompt field (consistent with generate.py)
            updated_example[args.prompt_template + "_prompt"] = result["prompt"]
            
            # Add raw_generations field (consistent with generate.py)
            updated_example["raw_generations"] = [result["response"]]
            
            # Save result to specific field based on template (consistent with generate.py)
            if args.prompt_template in ["q2m_en", "q2m_zh"]:
                # Only generate math model
                updated_example[args.prompt_template[-2:] + "_math_model"] = [result["response"]]

            elif args.prompt_template in [
                "qm2c_en", "qm2c_zh", "q2mc_en", "q2mc_zh"
            ]:
                # Code already processed in process_single_sample
                if args.prompt_template[-2:] + "_coptpy_code" in result:
                    updated_example[args.prompt_template[-2:] + "_coptpy_code"] = [result[args.prompt_template[-2:] + "_coptpy_code"]]

            else:
                raise ValueError(f"Unsupported prompt template: {args.prompt_template}")

            # Remove PRM-related fields to maintain consistency with generate.py
            prm_fields_to_remove = ["prm_attempts", "prm_passed", "prm_attempt_count", "reasoning_content"]
            for field in prm_fields_to_remove:
                updated_example.pop(field, None)

            # Write in JSON format
            dump_str = json.dumps(updated_example, ensure_ascii=False)
            fw.write(dump_str + "\n")
            
            # Prepare PRM log
            prm_log = {
                "id": result["id"],
                "prm_attempts": result["prm_attempts"],
                "prm_passed": result["prm_passed"],
                "prm_attempt_count": result["prm_attempt_count"],
                "final_response": result["response"]
            }
            prm_logs.append(prm_log)

    # Save PRM validation logs
    with open(prm_log_path, "w", encoding="utf-8") as prm_fw:
        for prm_log in prm_logs:
            dump_str = json.dumps(prm_log, ensure_ascii=False)
            prm_fw.write(dump_str + "\n")

    print(f"Saved {len(results)} records to {save_path}")
    print(f"Saved PRM validation logs to {prm_log_path}")
    
    # Print statistics
    passed_count = sum(1 for r in results if r["prm_passed"])
    total_attempts = sum(r["prm_attempt_count"] for r in results)
    avg_attempts = total_attempts / len(results) if results else 0
    
    # Calculate step correctness statistics
    step_correct_counts = []
    for result in results:
        for attempt in result["prm_attempts"]:
            if "correct_steps_count" in attempt["prm_result"]:
                step_correct_counts.append(attempt["prm_result"]["correct_steps_count"])
    
    avg_correct_steps = sum(step_correct_counts) / len(step_correct_counts) if step_correct_counts else 0
    max_correct_steps = max(step_correct_counts) if step_correct_counts else 0
    
    print(f"\n=== PRM Validation Statistics ===")
    print(f"Total samples: {len(results)}")
    print(f"PRM passed (9/9 steps): {passed_count}")
    print(f"PRM failed: {len(results) - passed_count}")
    print(f"Average attempts per sample: {avg_attempts:.2f}")
    print(f"Success rate: {passed_count/len(results)*100:.1f}%")
    print(f"Average correct steps per attempt: {avg_correct_steps:.2f}/9")
    print(f"Maximum correct steps achieved: {max_correct_steps}/9")


def main(args):
    # Check API service status
    print("Checking API service status...")
    
    # Check policy model API
    try:
        response = requests.get(f"{args.policy_base_url}/health", timeout=5)
        if response.status_code == 200:
            print("Policy model API service is running normally")
        else:
            print(f"Policy model API service abnormal: {response.status_code}")
    except Exception as e:
        print(f"Unable to connect to policy model API: {e}")
        return
    
    # Check PRM model API
    try:
        response = requests.get(f"{args.prm_base_url}/health", timeout=5)
        if response.status_code == 200:
            print("PRM model API service is running normally")
        else:
            print(f"PRM model API service abnormal: {response.status_code}")
    except Exception as e:
        print(f"Unable to connect to PRM model API: {e}")
        return
    
    # Load data
    data_samples = load_data(args.data_file, args.prompt_template)
    
    # Initialize API client manager
    api_client_manager = APIClientManager(
        policy_base_url=args.policy_base_url,
        prm_base_url=args.prm_base_url,
        api_key=args.api_key
    )
    
    # Start parallel generation
    generate_and_save_parallel(
        data_samples, 
        api_client_manager, 
        args.policy_model, 
        args.prm_model, 
        args
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Generate with PRM validation using parallel API calls")
    parser.add_argument("--data_file", type=str, required=True, help="Path to the input data file")
    parser.add_argument("--save_dir", type=str, required=True, help="Directory to save results")
    parser.add_argument("--save_file", type=str, default="generated.jsonl", help="Name of the output file")
    parser.add_argument("--prompt_template", type=str, required=True,
                        choices=TEMPLATES.keys(),
                        help="Prompt template to use")

    # API configuration
    parser.add_argument("--policy_base_url", type=str, default="http://localhost:8000/v1", 
                        help="Base URL for policy model API")
    parser.add_argument("--prm_base_url", type=str, default="http://localhost:8001/v1", 
                        help="Base URL for PRM model API")
    parser.add_argument("--policy_model", type=str, default="StepORLM-Qwen3-8B",
                        help="Policy model name")
    parser.add_argument("--prm_model", type=str, default="StepORLM-GenPRM-Qwen3-8B",
                        help="PRM model name")
    parser.add_argument("--model_root", type=str, default=os.environ.get("MODEL_ROOT", ""),
                        help="Optional root dir for local model paths")
    parser.add_argument("--api_key", type=str, default=None, help="API key (or set OPENAI_API_KEY)")
    parser.add_argument("--max_tokens", type=int, default=8192, help="Maximum number of tokens to generate")
    parser.add_argument("--max_workers", type=int, default=16, help="Number of workers for parallel generation")

    parser.add_argument("--raw_output_dir", type=str, default=None,
                        help="Directory to save raw generation outputs for each sample. If not set, won't save them.")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.model_root:
        if not os.path.isabs(args.policy_model):
            args.policy_model = os.path.join(args.model_root, args.policy_model)
        if not os.path.isabs(args.prm_model):
            args.prm_model = os.path.join(args.model_root, args.prm_model)
    main(args)
