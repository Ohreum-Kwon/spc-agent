"""Stage 2 — LoRA fine-tune a small instruct LLM on chart diagnosis.

Runs on a free Colab T4 with the 0.5B model. First:
    python -m spc_agent data
    python -m spc_agent sft-data --limit 4000

Then:
    python scripts/sft_lora.py --model Qwen/Qwen2.5-0.5B-Instruct --out runs/sft-qwen0.5b
    python scripts/llm_predict.py --model runs/sft-qwen0.5b --split val

Things to try and write up (this is the fun part):
  * zero-shot vs. few-shot vs. fine-tuned: how much does SFT buy you?
  * LoRA rank 8 vs 32; 1k vs 4k vs 14k examples (a data-scaling curve)
  * raw values vs. z-scored values in the prompt
"""
import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--out", default="runs/sft-qwen0.5b")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--report-to", default="none", help="set to 'wandb' to log curves")
    a = p.parse_args()

    ds = load_dataset("json", data_files={"train": "data/sft_train.jsonl",
                                          "validation": "data/sft_val.jsonl"})
    args = SFTConfig(
        output_dir=a.out,
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=2,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        assistant_only_loss=False,   # flip to True once your chat template supports it
        report_to=a.report_to,
        bf16=False, fp16=True,       # T4 has no bf16; use bf16=True on A100/L4
    )
    peft_config = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                             target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=a.model, args=args, train_dataset=ds["train"],
                         eval_dataset=ds["validation"], peft_config=peft_config)
    trainer.train()
    trainer.save_model(a.out)


if __name__ == "__main__":
    main()
