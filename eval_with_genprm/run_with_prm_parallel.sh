#!/bin/bash

# Get parent directory path
project_path=$(cd $(dirname $0)/..; pwd)

# Print current path
echo "========Current Path========"
echo $project_path
echo "================"
cd $project_path

# API Configuration
POLICY_API_URL="http://localhost:8000/v1"
PRM_API_URL="http://localhost:8001/v1"
POLICY_MODEL_NAME='ORLM-LLaMA-3-8B'
PRM_MODEL_NAME='Qwen3-8B'

# Define test datasets
declare -A TEST_FILES=(
    ["ReSocratic"]="$project_path/data/clean_benchmark/ReSocratic_clean.jsonl"
    ["NLP4LP"]="$project_path/data/clean_benchmark/NLP4LP_clean.jsonl"
    ["NL4Opt"]="$project_path/data/clean_benchmark/NL4Opt_clean.jsonl"
    ["Mamo_easy_lp"]="$project_path/data/clean_benchmark/Mamo_easy_lp_clean.jsonl"
    ["Mamo_complex_lp"]="$project_path/data/clean_benchmark/Mamo_complex_lp_clean.jsonl"
    ["IndustryOR"]="$project_path/data/clean_benchmark/IndustryOR.jsonl"
    ["ComplexOR"]="$project_path/data/clean_benchmark/ComplexOR_clean.jsonl"
)

# Generation configuration
EVAL_NAME='q2mc_en'
MAX_TOKENS=30000
MAX_WORKERS=32

# Create output directory
OUTPUT_BASE_DIR=$project_path"/new_output/clean_benchmark_with_prm_parallel/${POLICY_MODEL_NAME}_${PRM_MODEL_NAME}/${EVAL_NAME}/NEW"
mkdir -p $OUTPUT_BASE_DIR

echo "Starting clean_benchmark evaluation with PRM validation (parallel API version)"
echo "Policy Model API: $POLICY_API_URL"
echo "PRM Model API: $PRM_API_URL"
echo "Policy Model: $POLICY_MODEL_NAME"
echo "PRM Model: $PRM_MODEL_NAME"
echo "Output Directory: $OUTPUT_BASE_DIR"
echo "Parallel Workers: $MAX_WORKERS"
echo "========================================"

# Check API service status
echo "Checking API service status..."
if ! curl -s http://localhost:8000/v1/models >/dev/null; then
    echo "Error: Policy model API (port 8000) is not running. Please run ./start_policy.sh first"
    exit 1
fi

if ! curl -s http://localhost:8001/v1/models >/dev/null; then
    echo "Error: PRM model API (port 8001) is not running. Please run ./start_prm.sh first"
    exit 1
fi

echo "✓ Both API services are running normally"

# Record start time
START_TIME=$(date +%s)

# Iterate through all test datasets for evaluation
for BENCHMARK_NAME in "${!TEST_FILES[@]}"; do
    TEST_FILE=${TEST_FILES[$BENCHMARK_NAME]}
    
    # Check if test file exists
    if [ ! -f "$TEST_FILE" ]; then
        echo "Warning: Test file does not exist: $TEST_FILE"
        continue
    fi
    
    echo "========================================"
    echo "Starting evaluation on dataset: $BENCHMARK_NAME"
    echo "Using test file: $TEST_FILE"
    echo "Start time: $(date)"
    
    # Create output directory for this dataset
    OUTPUT_DIR="$OUTPUT_BASE_DIR/${BENCHMARK_NAME}"
    mkdir -p $OUTPUT_DIR
    
    echo "Starting parallel generation with PRM validation..."
    echo "Executing command: python eval_with_prm/generate_with_prm_parallel.py --data_file $TEST_FILE --save_dir $OUTPUT_DIR --prompt_template $EVAL_NAME --policy_base_url $POLICY_API_URL --prm_base_url $PRM_API_URL --policy_model $POLICY_MODEL_NAME --prm_model $PRM_MODEL_NAME --max_tokens $MAX_TOKENS --max_workers $MAX_WORKERS --raw_output_dir $OUTPUT_DIR/raw_outputs"
    
    python eval_with_prm/generate_with_prm_parallel.py \
        --data_file $TEST_FILE \
        --save_dir $OUTPUT_DIR \
        --prompt_template $EVAL_NAME \
        --policy_base_url $POLICY_API_URL \
        --prm_base_url $PRM_API_URL \
        --policy_model $POLICY_MODEL_NAME \
        --prm_model $PRM_MODEL_NAME \
        --max_tokens $MAX_TOKENS \
        --max_workers $MAX_WORKERS \
        --raw_output_dir $OUTPUT_DIR/raw_outputs 2>&1 | tee $OUTPUT_DIR/generate_with_prm_parallel.log
    
    if [ $? -ne 0 ]; then
        echo "Error: Parallel generation with PRM validation failed - $BENCHMARK_NAME"
        continue
    fi
    echo "Parallel generation with PRM validation completed"

    echo "Starting execution evaluation..."
    echo "Executing command: python -m eval.execute --input_file $OUTPUT_DIR/generated.jsonl --output_dir $OUTPUT_DIR --question_field en_question --answer_field en_answer --timeout 600 --max_workers 16 --use_percentage_err_tolerance true --verbose"
    
    python -m eval.execute \
        --input_file $OUTPUT_DIR/generated.jsonl \
        --output_dir $OUTPUT_DIR \
        --question_field en_question \
        --answer_field en_answer \
        --timeout 600 \
        --max_workers 16 \
        --use_percentage_err_tolerance true \
        --verbose 2>&1 | tee $OUTPUT_DIR/execute.log
    
    if [ $? -ne 0 ]; then
        echo "Error: Execution evaluation failed - $BENCHMARK_NAME"
        continue
    fi
    echo "Evaluation execution completed"

    echo "Completed evaluation for dataset $BENCHMARK_NAME"
    echo "Output directory: $OUTPUT_DIR"
    echo "Completion time: $(date)"
    echo "----------------------------------------"
done

# Record end time
END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo "========================================"
echo "All clean_benchmark datasets evaluation with PRM validation completed"
echo "Total time: ${DURATION} seconds ($(($DURATION/60)) minutes $(($DURATION%60)) seconds)"
echo "Completion time: $(date)"
echo "Output directory: $OUTPUT_BASE_DIR"
echo "========================================"

# Generate summary report
echo "Generating summary report..."
SUMMARY_FILE="$OUTPUT_BASE_DIR/summary_report.txt"
echo "Clean Benchmark Parallel Evaluation with PRM Validation - Summary Report" > $SUMMARY_FILE
echo "Generated at: $(date)" >> $SUMMARY_FILE
echo "Policy Model API: $POLICY_API_URL" >> $SUMMARY_FILE
echo "PRM Model API: $PRM_API_URL" >> $SUMMARY_FILE
echo "Policy Model: $POLICY_MODEL_NAME" >> $SUMMARY_FILE
echo "PRM Model: $PRM_MODEL_NAME" >> $SUMMARY_FILE
echo "Parallel Workers: $MAX_WORKERS" >> $SUMMARY_FILE
echo "Evaluation Method: $EVAL_NAME" >> $SUMMARY_FILE
echo "Total Time: ${DURATION} seconds" >> $SUMMARY_FILE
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
