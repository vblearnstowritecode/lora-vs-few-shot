# AGENT_REPLICATE.md — LoRA vs. Few-Shot Prompting

This repository is an experiment log (no checked-in Python scripts). Use the exact specification below to reproduce the three runs.

## 1. Prerequisites

- Python 3.10+ with PyTorch (CPU is sufficient; original run took ~85s on an Intel i5 laptop CPU) and `transformers` (or equivalent loader for `LiquidAI/LFM2.5-230M`).
- Base model: [`LiquidAI/LFM2.5-230M`](https://huggingface.co/LiquidAI/LFM2.5-230M)
- Dataset & exercise: **Get to the point** (32 short-answer training pairs + 5 held-out test questions) from the [Hugging Face LoRA Guide](https://huggingface.co/spaces/webgpu-kernels/LoRA-Guide).

## 2. Experimental Runs

Evaluate all three setups on the same 5 unseen guide test questions:
1. Who discovered penicillin?
2. How do I keep basil alive?
3. Why do leaves change color in autumn?
4. What is the capital of Japan?
5. Who painted the Mona Lisa?

### Generation Settings (all 3 runs)
- Decoding: greedy (`do_sample=False`, argmax next token)
- Max new tokens: `96`

### Run A: Original Model
- Prompt each test question directly using frozen `LiquidAI/LFM2.5-230M` weights.

### Run B: LoRA Fine-Tune
- Training data: 32 short-answer pairs from the guide (none overlap with the 5 test questions).
- Loss masking: question tokens are context only; compute loss only on reply tokens.
- Frozen base model with LoRA injected into `q`, `k`, `v`, and `o` projections across all 6 attention blocks (24 adapters total, `344,064` trainable parameters).
- Hyperparameters:
  - Rank `r`: `8`
  - `lora_alpha`: `16`
  - Optimizer: `AdamW`
  - Learning rate: `0.001`
  - Batch size: `4`
  - Steps: `48`
  - Seed: `7`
- Expected training signal: loss drops from `~4.68` to `~0.016` on the same 4-example batch.

### Run C: Three-Shot Prompt
- Use original frozen weights.
- Instruction: ask for an answer in a few words or one short sentence.
- Include 3 examples from the training set:
  - Capital of France → `"Paris."`
  - How to make tea → `"Steep a tea bag in hot water for three minutes."`
  - Chemical symbol for gold → `"Au."`
- Note: few-shot output echoed the question on each test case; word counts (`13.6` avg vs `4.2` for LoRA) included those echoes.

## 3. Verification Targets

- Original model: 3/3 factual questions correct; basil and autumn hit the 96-token cap.
- LoRA: ~4.2 words average; 2/3 factual questions correct (Mona Lisa flips to `"Vincent van Gogh."`).
- 3-shot prompt: ~13.6 words average; 3/3 factual questions correct; Japan answer repeats the gold example after `"Tokyo."`.

## 4. Key Files

- `README.md` — Human summary and result table.
- `AGENT_REPLICATE.md` — This replication spec.
