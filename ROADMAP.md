# Roadmap

Each stage ends with a row in the README results table and a short note on what you learned. Commit after every stage; your Git history is part of the showcase.

## Stage 0–1: Baselines ✅ (scaffolded)
- [x] Fault-injection generator, Nelson rules, GBM, 1D CNN, eval harness
- [ ] **Run the test split once at the end.** Tune only on val. Write down that you did this.
- [ ] Error analysis: open the confusion matrices in `runs/*/metrics_val.json`. Which classes get confused? (Hint: `normal` vs. small `mean_shift`, and `trend` vs. `mean_shift`.) Plot 5 failure cases per model.
- [ ] Add difficulty: smaller shifts (0.5–1σ), autocorrelated noise (AR(1)), two faults in one chart. Does the ranking of models change?

## Stage 2: Fine-tuning an LLM
Goal: learn the SFT workflow end to end and measure what it buys you.
- [ ] Zero-shot Qwen2.5-0.5B-Instruct on 300 val charts. Expect it to be bad, with many format errors. Record both.
- [ ] LoRA SFT with `scripts/sft_lora.py`. Log curves to Weights & Biases (`--report-to wandb`).
- [ ] Experiments (pick 2–3; each is one table or plot):
  - data scaling: 500 / 2k / 8k examples → accuracy
  - LoRA rank 8 vs. 32
  - prompt format: raw values vs. z-scores vs. 1 decimal
  - 0.5B vs. 1.5B model
- [ ] Question for the write-up: does the fine-tuned LLM beat the 1D CNN? (It may not. Say so clearly: that's a real finding.)

## Stage 3: Tool-using agent
Goal: the LLM stops reading 60 numbers by eye and *investigates* with tools.
- [ ] Tools (plain Python functions with JSON outputs):
  - `nelson_rules(series)` already exists in `rules.py`
  - `summary_stats(start, end)`: mean, std, MR-bar for a window
  - `fit_trend(start, end)`: slope and p-value
  - `dominant_period(start, end)`: FFT peak
- [ ] Agent loop: model emits a tool call, you run it and append the result, repeat until it emits a final `{"label", "onset"}` (cap the loop at ~6 steps). Use a 1.5B–7B instruct model with native tool calling (Qwen2.5 supports it).
- [ ] Agent-specific metrics: steps per episode, invalid tool calls, cost/latency, accuracy vs. step budget.
- [ ] Trajectory viewer: dump each episode to JSONL and render a few in the README.

## Stage 4: RL with verifiable rewards (GRPO)
Goal: train the agent (or the Stage 2 model) with reinforcement learning, not just imitation.
- [ ] Reward function, all programmatic, no reward model:
  - +1.0 correct label
  - +0.5 × max(0, 1 − |onset error| / 10)
  - −0.5 malformed output; small penalty per tool call over budget
- [ ] Start single-turn: GRPO on the SFT checkpoint with TRL's `GRPOTrainer` (it's in TRL 1.x). Then try multi-turn with tools.
- [ ] Watch for reward hacking: does it learn to always guess the most common class? Does format reward dominate? Show the reward curves next to val accuracy.
- [ ] Compare SFT only vs. SFT + GRPO vs. GRPO from base.

## Stage 5: Evaluating the evaluation
This is where your SPC background is a real edge.
- [ ] Rerun each system over 5 seeds. Report mean ± std, not one lucky run.
- [ ] Put eval metrics *on a control chart* across training checkpoints and reruns: is a new result a real shift or common-cause noise?
- [ ] Held-out distribution shift: train on N(0,1) noise, test on AR(1) or heavy-tailed noise.
- [ ] Contamination check: make sure no test chart (same seed) leaks into SFT data.

## Write-up (the part recruiters actually read)
- README results table filled in, with one plot of all systems
- A 1,000-word `REPORT.md` or blog post: question, setup, results, what surprised you, limitations
- Optional: push the best adapter and the dataset to the Hugging Face Hub with model and dataset cards
