# A5: Optimization Human Preference & LLM-as-a-Judge

This repository contains my solution for **AT82.05 NLU Assignment 5**.

## Files
- `A5.ipynb`: Full implementation for Tasks 1-4
- `lecture_notes/dpo-qlora-4bit.py`: Lecture reference code
- `A5.md`: Assignment description

## 1) Dataset Preparation (Task 1)
- Dataset: `jondurbin/truthy-dpo-v0.1`
- Required fields used for DPO:
  - `prompt`
  - `chosen`
  - `rejected`
- A train/eval split is created from the training split.

## 2) DPO Training (Task 2)
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Training method: `DPOTrainer` with QLoRA 4-bit setup (`bitsandbytes` + `peft`)
- Experiments are run with multiple hyperparameter settings (learning rate, beta).
- Training subset size: `500` samples (`TRAIN_SUBSET_SIZE = 500`)
- Loss and reward curves are plotted in the notebook (`dpo_loss_curves.png`, `dpo_reward_curves.png`, `dpo_training_dashboard.png`, `dpo_loss_comparison.png`).

### Hyperparameter Experiments
| Experiment | LR | Beta | Epochs | Batch Size | Grad Accum | Final Loss |
|---|---:|---:|---:|---:|---:|---:|
| exp1_lr5e-6_beta0.1 | 5e-6 | 0.1 | 1.0 | 1 | 2 | 0.6546 |
| exp2_lr1e-5_beta0.2 | 1e-5 | 0.2 | 1.0 | 1 | 2 | 0.5179 |
| exp3_lr2e-5_beta0.3 | 2e-5 | 0.3 | 1.0 | 1 | 4 | 0.3920 |
| exp4_lr5e-6_beta0.5 | 5e-6 | 0.5 | 1.0 | 1 | 2 | 0.5356 |

## 3) Push to Hugging Face Hub (Task 3)
- Model is saved after training and can be pushed with `push_to_hub`.
- Set environment variables before pushing:
  - `HF_TOKEN`
  - `HF_USERNAME`

### Uploaded Model Link
- `https://huggingface.co/PraZwal101/qwen2.5-1.5b-dpo-truthful`

## 4) LLM-as-a-Judge with AlpacaEval (Task 4)
- AlpacaEval loaded from raw JSON URL using `load_dataset("json", data_files=...)`
- Filter subset: `helpful_base`
- Randomly sample 15 instructions
- Generate responses from:
  - Model A: Base model
  - Model B: DPO model
- Judge model prompt follows assignment template and outputs only:
  - `Model A`, `Model B`, or `Tie`

### Judge Configuration
- API client: `groq` Python SDK
- Environment variables:
  - `GROQ_API_KEY`
- Judge model: `llama-3.3-70b-versatile`

### Result Table
The notebook produces a table with:
- Sample ID
- Truncated instruction
- Winner from judge

It also exports:
- `evaluation_results.csv`

## 5) Win Rate
Formula used:

`Win Rate = (Model B Wins + 0.5 * Ties) / Total Valid Evaluations * 100`

### Final Win Rate
- `43.3%`

## 6) Discussion
- On this run, DPO did not beat the base model on the 15-prompt AlpacaEval sample.
- Verdict breakdown: Model A (base) = 7, Model B (DPO) = 5, Tie = 3.
- With tie-adjusted scoring, the DPO model achieved a `43.3%` win rate.
- This result is plausible because training was limited to 500 preference examples for 1 epoch, and the training target (truthfulness) is not perfectly matched to AlpacaEval's general helpfulness prompts.
- The sweep still shows useful learning dynamics (best loss at `exp3_lr2e-5_beta0.3`), suggesting additional data, longer training, and broader evaluation could improve downstream wins.

## How to Run
1. Install dependencies:
  - `pip install -U transformers datasets trl peft bitsandbytes accelerate huggingface_hub matplotlib pandas groq`
2. Open and run `A5.ipynb` top-to-bottom.
3. Set env vars (`HF_TOKEN`, `GROQ_API_KEY`) as needed.
4. Collect plots, model link, verdict table, and final win-rate for submission.
