# SkillCraft Task 2: Natural Language to SQL

## Project Overview

This project fine-tunes **Qwen3-4B-Instruct-2507** to convert natural language questions into SQL queries using Supervised Fine-Tuning (SFT), LoRA, and Unsloth.

The goal is to explore how parameter-efficient fine-tuning can improve the performance of a language model on text-to-SQL generation.

## Tech Stack

- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
- Unsloth
- PEFT (LoRA)
- TRL
- SQLGlot
- Hugging Face Datasets

## Dataset

**Dataset:** [SQL-Create-Context](https://huggingface.co/datasets/b-mc2/sql-create-context)

| Split | Examples |
|---|---:|
| Training | 12,000 |
| Validation | 1,000 |
| Testing | 1,000 |
| **Total** | **14,000** |

The selected dataset was checked to ensure there was no exact question overlap between training and test sets.

## Model and Training Configuration

- Base model: Qwen3-4B-Instruct-2507
- Quantization: 4-bit
- Fine-tuning: LoRA
- LoRA rank: 16
- Learning rate: 0.0002
- Training steps: 300
- Effective batch size: 8
- Maximum sequence length: 2048
- Training hardware: NVIDIA Tesla T4 GPU

Training completed for 300 steps, approximately 20% of one epoch.

## Evaluation Results

The base model and fine-tuned model were evaluated on the same 1,000 test examples.

| Metric | Base Model | Fine-Tuned Model |
|---|---:|---:|
| Exact Match Accuracy | 4.1% | **77.0%** |
| SQL Syntax Validity | Not measured | **99.4%** |

**Improvement:** 72.9 percentage points in exact-match accuracy.

The fine-tuned model achieved approximately 18.78 times the base model's exact-match accuracy.

Note: Exact-match evaluation normalizes SQL case and whitespace, but semantically equivalent queries can still be counted as incorrect. SQL syntax validity was checked separately using SQLGlot.

## Project Workflow

1. Dataset loading and preprocessing
2. Train, validation, and test split preparation
3. Qwen3 model loading with 4-bit quantization
4. LoRA configuration
5. Supervised fine-tuning using Unsloth
6. Adapter saving
7. Base versus fine-tuned model evaluation
8. SQL syntax validation

## Repository Contents

- `SkillCraft_Task02.ipynb` - Complete implementation, training, and evaluation notebook.

## How to Run

1. Open the notebook in Google Colab.
2. Select a GPU runtime.
3. Install the required dependencies.
4. Run the notebook cells in sequence.
5. Follow the dataset preparation, training, and evaluation workflow.

A GPU with sufficient memory is required for the model configuration used in this experiment.

## Limitations

- Training was limited to 300 steps due to available compute resources.
- The model was trained on a 12,000-example subset rather than the full dataset.
