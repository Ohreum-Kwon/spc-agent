# SPC-Agent

**Training, fine-tuning and evaluating models and LLM agents that diagnose manufacturing control charts.**

A process engineer looks at an individuals (I) chart and asks two questions: *did the process go out of control,* and *how?* (a shifted mean, a drift, a cycle, a spike, more spread, or suspiciously little spread). This repo builds a series of increasingly capable systems to answer those questions, from textbook Nelson rules up to an RL-trained tool-using LLM agent. Every system is scored by **one shared evaluation harness**.

The data is synthetic, and the faults are injected with known type and onset, so the ground truth is exact. That makes this a clean testbed for comparing classic ML, deep learning, fine-tuned LLMs and agents on equal terms.

## Results (validation set, n = 2,100, balanced over 7 classes)

| System | Stage | Accuracy (95% CI) | Macro-F1 | Onset MAE |
|---|---|---|---|---|
| Nelson rules + hand mapping | 0 | 0.351 (0.330–0.371) | 0.353 | — |
| Gradient boosting on 13 features | 1 | 0.877 (0.863–0.891) | 0.877 | — |
| 1D CNN, trained from scratch (CPU, ~1 min) | 1 | 0.891 (0.877–0.905) | 0.892 | — |
| Qwen2.5-0.5B-Instruct, zero-shot | 2 | *todo* | | |
| Qwen2.5-0.5B + LoRA SFT | 2 | *todo* | | |
| Tool-using agent (prompted) | 3 | *todo* | | |
| Tool-using agent + GRPO | 4 | *todo* | | |

CIs are from a 1,000-sample bootstrap. A paired bootstrap shows CNN vs. GBM is +1.4 pts, 95% CI [−0.1, +2.9]: **not a clear win yet**. That is exactly the kind of claim this harness exists to keep honest.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ,llm for Stage 2+
pytest -q

python -m spc_agent data           # 14k train / 2.1k val / 2.1k test
python -m spc_agent rules          # Stage 0
python -m spc_agent gbm            # Stage 1
python -m spc_agent cnn            # Stage 1
python -m spc_agent compare runs/gbm/preds_val.jsonl runs/cnn/preds_val.jsonl
```

Stage 2 (on a GPU; a free Colab T4 is fine for 0.5B):

```bash
pip install -e ".[llm]"
python -m spc_agent sft-data --limit 4000
python scripts/llm_predict.py --model Qwen/Qwen2.5-0.5B-Instruct --split val --limit 300   # zero-shot
python scripts/sft_lora.py --out runs/sft-qwen0.5b
python scripts/llm_predict.py --model runs/sft-qwen0.5b --split val --limit 300
python -m spc_agent eval runs/sft-qwen0.5b/preds_val.jsonl
```

## Task

* 60-point I-chart. Points 0–19 are a known in-control reference (Phase I).
* A fault starts at an index in [25, 45]. Labels: `normal, mean_shift, trend, cycle, outlier, variance_increase, stratification`.
* Mean and sigma are randomized per chart (5–100 units, 0.5–5% CV), so models can't memorize a scale.
* Systems output `{"id", "pred", "onset"?}` JSONL. Missing or unparseable answers are scored as **wrong**, never dropped.

## Layout

```
src/spc_agent/
  data.py        fault injection, Phase I standardization (moving-range sigma)
  rules.py       Nelson rules 1–8: the baseline, and later an agent tool
  baselines.py   GBM features + 1D CNN training loop
  prompts.py     chart → text serialization, robust answer parsing
  evaluate.py    accuracy/F1, bootstrap CIs, onset error, paired comparison
  cli.py         python -m spc_agent <command>
scripts/         LLM fine-tuning and inference
tests/
```

See **[ROADMAP.md](ROADMAP.md)** for Stages 2–4 and the write-up plan.
