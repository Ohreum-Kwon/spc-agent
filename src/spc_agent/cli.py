"""Command line entry point:  python -m spc_agent <command>

  data      generate train/val/test splits
  rules     Baseline 0: Nelson rules, no learning
  gbm       Baseline 1: gradient boosting on features
  cnn       Baseline 2: 1D CNN trained from scratch
  sft-data  write chat-format JSONL for LLM fine-tuning (Stage 2)
  eval      score any predictions file against a split
  compare   paired bootstrap: is system B really better than A?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import baselines, data, evaluate, prompts, rules

DATA = Path("data")
RUNS = Path("runs")


def _write_preds(preds: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")


def _report(name: str, split: str, preds: list[dict], run_dir: Path):
    gold = data.load_jsonl(DATA / f"{split}.jsonl")
    r = evaluate.evaluate(gold, {p["id"]: p for p in preds})
    (run_dir / f"metrics_{split}.json").write_text(json.dumps(r, indent=2))
    print(evaluate.format_report(f"{name} on {split}", r))


def cmd_data(a):
    for split, n, seed in [("train", a.n_train, a.seed), ("val", a.n_eval, a.seed + 1),
                           ("test", a.n_eval, a.seed + 2)]:
        data.save_jsonl(data.generate(n, seed), DATA / f"{split}.jsonl")
        print(f"wrote {n} samples to {DATA / f'{split}.jsonl'}")


def cmd_rules(a):
    samples = data.load_jsonl(DATA / f"{a.split}.jsonl")
    preds = [{"id": s.id, "pred": rules.rules_classify(s.series)} for s in samples]
    run = RUNS / "rules"; _write_preds(preds, run / f"preds_{a.split}.jsonl")
    _report("rules", a.split, preds, run)


def cmd_gbm(a):
    run = RUNS / "gbm"
    clf = baselines.train_gbm(data.load_jsonl(DATA / "train.jsonl"), run, seed=a.seed)
    samples = data.load_jsonl(DATA / f"{a.split}.jsonl")
    preds = baselines.predict_gbm(clf, samples)
    _write_preds(preds, run / f"preds_{a.split}.jsonl")
    _report("gbm", a.split, preds, run)


def cmd_cnn(a):
    run = RUNS / "cnn"
    model = baselines.train_cnn(data.load_jsonl(DATA / "train.jsonl"),
                                data.load_jsonl(DATA / "val.jsonl"), run,
                                epochs=a.epochs, seed=a.seed)
    samples = data.load_jsonl(DATA / f"{a.split}.jsonl")
    preds = baselines.predict_cnn(model, samples)
    _write_preds(preds, run / f"preds_{a.split}.jsonl")
    _report("cnn", a.split, preds, run)


def cmd_sft_data(a):
    for split in ["train", "val"]:
        samples = data.load_jsonl(DATA / f"{split}.jsonl")
        if a.limit:
            samples = samples[: a.limit]
        out = DATA / f"sft_{split}.jsonl"
        with out.open("w") as f:
            for s in samples:
                f.write(json.dumps(prompts.to_chat(s)) + "\n")
        print(f"wrote {len(samples)} chat examples to {out}")


def cmd_eval(a):
    gold = data.load_jsonl(DATA / f"{a.split}.jsonl")
    r = evaluate.evaluate(gold, evaluate.load_preds(a.preds))
    print(evaluate.format_report(a.preds, r))


def cmd_compare(a):
    gold = data.load_jsonl(DATA / f"{a.split}.jsonl")
    r = evaluate.paired_bootstrap(gold, evaluate.load_preds(a.a), evaluate.load_preds(a.b))
    print(json.dumps(r, indent=2))


def main():
    p = argparse.ArgumentParser(prog="spc_agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("data"); s.add_argument("--n-train", type=int, default=14000)
    s.add_argument("--n-eval", type=int, default=2100); s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_data)

    for name, fn in [("rules", cmd_rules), ("gbm", cmd_gbm), ("cnn", cmd_cnn)]:
        s = sub.add_parser(name); s.add_argument("--split", default="val")
        s.add_argument("--seed", type=int, default=0)
        if name == "cnn":
            s.add_argument("--epochs", type=int, default=30)
        s.set_defaults(fn=fn)

    s = sub.add_parser("sft-data"); s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=cmd_sft_data)

    s = sub.add_parser("eval"); s.add_argument("preds"); s.add_argument("--split", default="val")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("compare"); s.add_argument("a"); s.add_argument("b")
    s.add_argument("--split", default="val"); s.set_defaults(fn=cmd_compare)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
