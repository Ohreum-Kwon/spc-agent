"""Run an LLM (base or fine-tuned LoRA) over a split and write predictions
in the shared format, so `python -m spc_agent eval` can score it.

    python scripts/llm_predict.py --model Qwen/Qwen2.5-0.5B-Instruct --split val --limit 300
    python scripts/llm_predict.py --model runs/sft-qwen0.5b --split val --limit 300
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spc_agent import data, prompts


def load(model_path: str):
    path = Path(model_path)
    if (path / "adapter_config.json").exists():          # a LoRA adapter dir
        from peft import AutoPeftModelForCausalLM
        model = AutoPeftModelForCausalLM.from_pretrained(path, torch_dtype="auto", device_map="auto")
        tok = AutoTokenizer.from_pretrained(model.peft_config["default"].base_model_name_or_path)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", device_map="auto")
        tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model.eval(), tok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    model, tok = load(a.model)
    samples = data.load_jsonl(f"data/{a.split}.jsonl")
    if a.limit:
        samples = samples[: a.limit]
    out = Path(a.out or f"runs/{Path(a.model).name}/preds_{a.split}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    n_fmt_err = 0
    with out.open("w") as f:
        for i in range(0, len(samples), a.batch):
            batch = samples[i : i + a.batch]
            texts = [tok.apply_chat_template(
                [{"role": "system", "content": prompts.SYSTEM},
                 {"role": "user", "content": prompts.user_prompt(s)}],
                tokenize=False, add_generation_prompt=True) for s in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=40, do_sample=False)
            for s, g in zip(batch, gen[:, enc["input_ids"].shape[1]:]):
                ans = prompts.parse_answer(tok.decode(g, skip_special_tokens=True))
                n_fmt_err += bool(ans.get("format_error"))
                f.write(json.dumps({"id": s.id, **ans}) + "\n")
            print(f"{min(i + a.batch, len(samples))}/{len(samples)}")
    print(f"wrote {out}; format errors: {n_fmt_err}/{len(samples)}")


if __name__ == "__main__":
    main()
