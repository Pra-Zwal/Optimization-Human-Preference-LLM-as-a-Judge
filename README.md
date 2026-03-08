# A5: Optimization Human Preference & LLM-as-a-Judge

This repository contains my solution for **AT82.05 NLU Assignment 5**.

## Project Structure
```
├── DPO.ipynb                           # DPO training implementation
├── LLM as Judge.ipynb                  # Complete pipeline: DPO + Evaluation
├── evaluation_results.csv              # Judge verdict results
├── README.md                           # This file
├── dpo_loss_curves.png                 # Training loss comparison
├── dpo_loss_comparison.png             # Bar chart of final losses
├── dpo_reward_curves.png               # Chosen vs rejected rewards
├── dpo_training_dashboard.png          # Complete training dashboard
├── evaluation_results.png              # Win rate visualization
├── dpo_final_model/                    # Final trained model artifacts
├── dpo_output/                         # Initial training checkpoint
├── dpo_output_exp1_lr5e-6_beta0.1/     # Experiment 1 checkpoints
├── dpo_output_exp2_lr1e-5_beta0.2/     # Experiment 2 checkpoints
├── dpo_output_exp3_lr2e-5_beta0.3/     # Experiment 3 checkpoints
└── dpo_output_exp4_lr5e-6_beta0.5/     # Experiment 4 checkpoints
```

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
- Loss and reward curves are plotted in the notebook.

### Hyperparameter Experiments
| Experiment | LR | Beta | Epochs | Batch Size | Grad Accum | Final Loss |
|---|---:|---:|---:|---:|---:|---:|
| exp1_lr5e-6_beta0.1 | 5e-6 | 0.1 | 1.0 | 1 | 2 | 0.6546 |
| exp2_lr1e-5_beta0.2 | 1e-5 | 0.2 | 1.0 | 1 | 2 | 0.5179 |
| exp3_lr2e-5_beta0.3 | 2e-5 | 0.3 | 1.0 | 1 | 4 | 0.3920 |
| exp4_lr5e-6_beta0.5 | 5e-6 | 0.5 | 1.0 | 1 | 2 | 0.5356 |

### Training Visualizations

**Loss Curves Comparison**
![DPO Loss Curves](dpo_loss_curves.png)

**Final Loss Bar Chart**
![Loss Comparison](dpo_loss_comparison.png)

**Reward Curves (Chosen vs Rejected)**
![Reward Curves](dpo_reward_curves.png)

**Complete Training Dashboard**
![Training Dashboard](dpo_training_dashboard.png)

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

### Evaluation Visualizations
![Evaluation Results](evaluation_results.png)

## 5) Win Rate
Formula used:

`Win Rate = (Model B Wins + 0.5 * Ties) / Total Valid Evaluations * 100`

### Final Win Rate
- **36.7%**

### Verdict Breakdown
- Model A (Base): 8 wins
- Model B (DPO): 4 wins
- Ties: 3 wins
- Total samples: 15

## 6) Discussion
- On this run, DPO did not beat the base model on the 15-prompt AlpacaEval sample.
- Verdict breakdown: Model A (base) = 8 wins, Model B (DPO) = 4 wins, Tie = 3.
- With tie-adjusted scoring, the DPO model achieved a **36.7%** win rate.
- This result is plausible because training was limited to 500 preference examples for 1 epoch, and the training target (truthfulness) is not perfectly matched to AlpacaEval's general helpfulness prompts.
- The sweep still shows useful learning dynamics (best loss at `exp3_lr2e-5_beta0.3`), suggesting additional data, longer training, and broader evaluation could improve downstream wins.

### Key Takeaways
- The DPO pipeline is correctly implemented end-to-end (dataset formatting, DPO training, model export, pairwise judge evaluation, win-rate computation).
- Hyperparameter sweeps produced meaningful loss differences, indicating the training process is responsive to configuration changes.
- The training-evaluation mismatch (truthfulness training vs. general helpfulness evaluation) may have contributed to the lower win rate.

### Suggested Improvements
- Increase training subset size (2k+ samples) and train for multiple epochs.
- Re-test hyperparameters around the best observed loss setting (lr=2e-5, beta=0.3).
- Expand evaluation beyond 15 prompts and consider multiple judges to reduce variance.
- Add domain-matched benchmarks (e.g., TruthfulQA) to better capture truthfulness gains.

## How to Run
1. Install dependencies:
   ```bash
   pip install -U transformers datasets trl peft bitsandbytes accelerate huggingface_hub matplotlib pandas groq
   ```
2. Open and run `LLM as Judge.ipynb` top-to-bottom (or use `DPO.ipynb` for training only).
3. Set environment variables as needed:
   - `HF_TOKEN` - Hugging Face authentication token
   - `GROQ_API_KEY` - Groq API key for judge evaluation
4. Collect plots, model link, verdict table, and final win rate for submission.

## Output Files
- **Model artifacts**: `dpo_final_model/`
- **Training checkpoints**: `dpo_output_exp{1-4}_*/`
- **Visualizations**: `*.png` files
- **Evaluation results**: `evaluation_results.csv`

## Credits & Acknowledgments

### Datasets
This project uses the following datasets:

1. **Truthy DPO Dataset**
   - Name: `jondurbin/truthy-dpo-v0.1`
   - Source: [Hugging Face Dataset](https://huggingface.co/datasets/jondurbin/truthy-dpo-v0.1)
   - Purpose: Training preference dataset for Direct Preference Optimization (DPO)
   - Description: A curated dataset designed to teach language models to be truthful and avoid generating hallucinated or factually incorrect content. Each example contains a prompt with a chosen (factual) response and a rejected (hallucinated) response.
   - License: Check dataset page for specific license terms

2. **AlpacaEval Benchmark**
   - Name: `tatsu-lab/alpaca_eval`
   - Source: [Hugging Face Dataset](https://huggingface.co/datasets/tatsu-lab/alpaca_eval)
   - Purpose: Evaluation benchmark for instruction-following capabilities
   - Description: A widely-adopted benchmark with diverse instruction-following prompts used to evaluate model response quality. This project specifically uses the `helpful_base` subset for evaluation.
   - Citation: 
     ```
     @misc{alpaca_eval,
       author = {Xuechen Li and Tianyi Zhang and Yann Dubois and Rohan Taori and Ishaan Gulrajani and Carlos Guestrin and Percy Liang and Tatsunori B. Hashimoto},
       title = {AlpacaEval: An Automatic Evaluator of Instruction-following Models},
       year = {2023},
       publisher = {GitHub},
       howpublished = {\url{https://github.com/tatsu-lab/alpaca_eval}}
     }
     ```
   - License: Apache 2.0

### Models
1. **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct`
   - Source: [Hugging Face Model Hub](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
   - Provider: Alibaba Cloud
   - Purpose: Base instruction-tuned model for DPO fine-tuning
   - License: Check model card for specific license terms

2. **Judge Model**: `llama-3.3-70b-versatile` (via Groq API)
   - Provider: Groq
   - Purpose: LLM-as-a-Judge for automated evaluation
   - Description: Used to automatically evaluate and compare responses from base and DPO-tuned models

### Frameworks & Libraries
- **Transformers** & **Datasets** - Hugging Face
- **TRL** (Transformer Reinforcement Learning) - Hugging Face
- **PEFT** (Parameter-Efficient Fine-Tuning) - Hugging Face
- **bitsandbytes** - Quantization library by Tim Dettmers
- **Groq Python SDK** - For LLM inference
