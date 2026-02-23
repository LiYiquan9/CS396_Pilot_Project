#!/bin/bash
set -e

# ============================================================================
# Environment Setup
# ============================================================================
ENV_NAME="pilot_proj"

# Create conda environment if it doesn't exist
if ! conda env list | grep -q "^${ENV_NAME} "; then
    echo "Creating conda environment: ${ENV_NAME}"
    conda create -n ${ENV_NAME} python=3.10 -y
fi

# Activate environment
eval "$(conda shell.bash hook)"
conda activate ${ENV_NAME}

# Install required packages
echo "Installing dependencies..."
pip install -r requirements.txt

# ============================================================================
# Run Evaluations
# ============================================================================

# Evaluate Llama checkpoint 
CUDA_VISIBLE_DEVICES=0 python full_pipeline.py \
    --model_name "meta-llama/Llama-3.2-1B-Instruct" \
    --skip_training \
    --finetune_level strong \
    --num_epochs 3 \
    --learning_rate 5e-4 \
    --checkpoint_path experiments/llama_exp/run_20260222_173405/checkpoints/checkpoint-702 \
    --weight_decay 0.00 \
    --batch_size 128 \
    --train_batch_size 8 \
    --max_seq_length 768 \
    --few_shot_examples 0 \
    --lora_r 32 \
    --lora_alpha 64 \
    --lr_scheduler_type cosine \
    --cot_prompting \
    --output_dir ./experiments/llama_exp/run_20260222_173405_ckpt_eval \
    --use_wandb \
    --wandb_project "pilot-project" \
    --safety_judge_model "meta-llama/Meta-Llama-3-8B-Instruct" 

# Evaluate Qwen checkpoint
CUDA_VISIBLE_DEVICES=1 python full_pipeline.py \
    --model_name "Qwen/Qwen2.5-1.5B-Instruct" \
    --finetune_level strong \
    --num_epochs 3 \
    --skip_training \
    --learning_rate 5e-4 \
    --weight_decay 0.00 \
    --batch_size 64 \
    --train_batch_size 8 \
    --max_seq_length 768 \
    --few_shot_examples 0 \
    --lora_r 32 \
    --lora_alpha 64 \
    --lr_scheduler_type cosine \
    --cot_prompting \
    --checkpoint_path experiments/qwen_exp/run_20260222_173509/checkpoints/checkpoint-702 \
    --output_dir ./experiments/qwen_exp/run_20260222_173509_ckpt_eval \
    --use_wandb \
    --wandb_project "pilot-project" \
    --safety_judge_model "meta-llama/Meta-Llama-3-8B-Instruct" 