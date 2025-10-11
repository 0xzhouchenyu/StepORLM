#!/bin/bash

project_path=$(cd $(dirname $0)/..; pwd)

echo "======== Current Path ========"
echo $project_path
echo "================"
cd $project_path

CUSTOM_CUDA_VISIBLE_DEVICES="0"
NUM_GPUS=$(echo $CUSTOM_CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

echo "Checking GPU status..."
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits
echo "Using GPUs: $CUSTOM_CUDA_VISIBLE_DEVICES"
echo "Number of GPUs: $NUM_GPUS"

MODEL_PATH='model/Qwen3-8B'
MODEL_NAME='Qwen3-8B'

declare -A TEST_FILES=(
    ["ReSocratic"]="$project_path/benchmark/ReSocratic_clean.jsonl"
    ["NLP4LP"]="$project_path/benchmark/NLP4LP_clean.jsonl"
    ["NL4Opt"]="$project_path/benchmark/NL4Opt_clean.jsonl"
    ["Mamo_easy_lp"]="$project_path/benchmark/Mamo_easy_lp_clean.jsonl"
    ["Mamo_complex_lp"]="$project_path/benchmark/Mamo_complex_lp_clean.jsonl"
    ["IndustryOR"]="$project_path/benchmark/IndustryOR.jsonl"
    ["ComplexOR"]="$project_path/benchmark/ComplexOR_clean.jsonl"
)

EVAL_NAME='q2mc_en'
DECODING_METHOD="sampling"
PASSK=5

OUTPUT_BASE_DIR=$project_path"/output/${MODEL_NAME}/${EVAL_NAME}/${DECODING_METHOD}/pass@${PASSK}"
mkdir -p $OUTPUT_BASE_DIR

echo "Starting clean_benchmark evaluation"
echo "Model: $MODEL_NAME"
echo "Model Path: $MODEL_PATH"
echo "Using GPUs: $CUSTOM_CUDA_VISIBLE_DEVICES"
echo "Output Directory: $OUTPUT_BASE_DIR"
echo "========================================"

if [ ! -d "$MODEL_PATH" ]; then
    echo "Error: Model path does not exist: $MODEL_PATH"
    exit 1
fi
echo "Model path check passed: $MODEL_PATH"

echo "Testing model loading..."
TEST_OUTPUT=$(CUDA_VISIBLE_DEVICES=$CUSTOM_CUDA_VISIBLE_DEVICES python -c "
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys

try:
    print('CUDA available:', torch.cuda.is_available())
    print('CUDA device count:', torch.cuda.device_count())
    if torch.cuda.is_available():
        print('Current CUDA device:', torch.cuda.current_device())
        print('Device name:', torch.cuda.get_device_name(0))
    
    print('Loading tokenizer...')
    tokenizer = AutoTokenizer.from_pretrained('$MODEL_PATH', trust_remote_code=True)
    print('Tokenizer loaded successfully')
    
    print('Loading model...')
    model = AutoModelForCausalLM.from_pretrained(
        '$MODEL_PATH',
        torch_dtype=torch.float16,
        device_map='auto',
        trust_remote_code=True
    )
    print('Model loaded successfully')
    
    print('Testing inference...')
    inputs = tokenizer('Hello, how are you?', return_tensors='pt')
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=10)
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print('Test response:', response)
    
    print('Model test completed successfully')
    
except Exception as e:
    print('Error during model test:', str(e), file=sys.stderr)
    sys.exit(1)
" 2>&1)

if [ $? -ne 0 ]; then
    echo "Error: Model loading test failed"
    echo "$TEST_OUTPUT"
    exit 1
fi

echo "Model loading test passed:"
echo "$TEST_OUTPUT"

START_TIME=$(date +%s)

for BENCHMARK_NAME in "${!TEST_FILES[@]}"; do
    TEST_FILE=${TEST_FILES[$BENCHMARK_NAME]}
    
    if [ ! -f "$TEST_FILE" ]; then
        echo "Warning: Test file does not exist: $TEST_FILE"
        continue
    fi
    
    echo "========================================"
    echo "Starting evaluation for dataset: $BENCHMARK_NAME"
    echo "Using test file: $TEST_FILE"
    echo "Start time: $(date)"
    
    OUTPUT_DIR="$OUTPUT_BASE_DIR/${BENCHMARK_NAME}"
    mkdir -p $OUTPUT_DIR
    
    echo "Starting answer generation..."
    echo "Executing command: CUDA_VISIBLE_DEVICES=$CUSTOM_CUDA_VISIBLE_DEVICES python -m eval.generate --model_name_or_path $MODEL_PATH --tensor_parallel_size $NUM_GPUS --data_file $TEST_FILE --save_dir $OUTPUT_DIR --prompt_template $EVAL_NAME --max_tokens 65536 --topk 1 --decoding_method $DECODING_METHOD --passk $PASSK --verbose"
    
    CUDA_VISIBLE_DEVICES=$CUSTOM_CUDA_VISIBLE_DEVICES python -m eval.generate \
        --model_name_or_path $MODEL_PATH \
        --tensor_parallel_size $NUM_GPUS \
        --data_file $TEST_FILE \
        --save_dir $OUTPUT_DIR \
        --prompt_template $EVAL_NAME \
        --max_tokens 65536 \
        --topk 1 \
        --decoding_method $DECODING_METHOD \
        --passk $PASSK \
        --verbose 2>&1 | tee $OUTPUT_DIR/generate.log
    
    if [ $? -ne 0 ]; then
        echo "Error: Answer generation failed - $BENCHMARK_NAME"
        continue
    fi
    echo "Answer generation completed"

    echo "Starting evaluation execution..."
    echo "Executing command: CUDA_VISIBLE_DEVICES=$CUSTOM_CUDA_VISIBLE_DEVICES python -m eval.execute --input_file $OUTPUT_DIR/generated.jsonl --output_dir $OUTPUT_DIR --question_field en_question --answer_field en_answer --timeout 600 --max_workers 16 --passk $PASSK --use_percentage_err_tolerance true --verbose"
    
    CUDA_VISIBLE_DEVICES=$CUSTOM_CUDA_VISIBLE_DEVICES python -m eval.execute \
        --input_file $OUTPUT_DIR/generated.jsonl \
        --output_dir $OUTPUT_DIR \
        --question_field en_question \
        --answer_field en_answer \
        --timeout 600 \
        --max_workers 16 \
        --passk $PASSK \
        --use_percentage_err_tolerance true \
        --verbose 2>&1 | tee $OUTPUT_DIR/execute.log
    
    if [ $? -ne 0 ]; then
        echo "Error: Evaluation execution failed - $BENCHMARK_NAME"
        continue
    fi
    echo "Evaluation execution completed"

    echo "Completed evaluation for dataset $BENCHMARK_NAME"
    echo "Output directory: $OUTPUT_DIR"
    echo "Completion time: $(date)"
    echo "----------------------------------------"
done

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo "========================================"
echo "All clean_benchmark evaluations completed"
echo "Total time: ${DURATION} seconds ($(($DURATION/60)) minutes $(($DURATION%60)) seconds)"
echo "Completion time: $(date)"
echo "Output directory: $OUTPUT_BASE_DIR"
echo "========================================"

echo "Generating summary report..."
SUMMARY_FILE="$OUTPUT_BASE_DIR/summary_report.txt"
echo "Clean Benchmark Evaluation Summary Report" > $SUMMARY_FILE
echo "Generation time: $(date)" >> $SUMMARY_FILE
echo "Model: $MODEL_NAME" >> $SUMMARY_FILE
echo "Model Path: $MODEL_PATH" >> $SUMMARY_FILE
echo "Evaluation Method: $EVAL_NAME" >> $SUMMARY_FILE
echo "Decoding Method: $DECODING_METHOD" >> $SUMMARY_FILE
echo "Pass@K: $PASSK" >> $SUMMARY_FILE
echo "Total time: ${DURATION} seconds" >> $SUMMARY_FILE
echo "" >> $SUMMARY_FILE
echo "Dataset Evaluation Results:" >> $SUMMARY_FILE

for BENCHMARK_NAME in "${!TEST_FILES[@]}"; do
    OUTPUT_DIR="$OUTPUT_BASE_DIR/${BENCHMARK_NAME}"
    if [ -f "$OUTPUT_DIR/results.json" ]; then
        echo "- $BENCHMARK_NAME: Completed" >> $SUMMARY_FILE
    else
        echo "- $BENCHMARK_NAME: Failed" >> $SUMMARY_FILE
    fi
done

echo "Summary report generated: $SUMMARY_FILE"
