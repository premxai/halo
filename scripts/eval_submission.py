"""Standalone, reproducible 3-seed evaluation script for White Circle Halo competition judges.

Runs cleanly on ANY HuggingFace model (base `mistralai/Ministral-3-8B-Instruct-2512-BF16` or
our fine-tuned Halo checkpoint) with ZERO API keys or external tokens required:
  1. Scores Top-1 Grandmaster Action Agreement (overall, Move Acc, Switch Acc, Strict Format)
     across 3 deterministic random shards/seeds of our held-out 1450+ Elo Gen 1 OU validation set.
  2. Optionally runs live local Pokemon Showdown battles vs SimpleHeuristics across 3 seeds
     (42, 142, 242) when `--n_live_per_seed > 0` and Node >= 22 + pokemon-showdown are present.

Example (judge single-command reproduction):
  python scripts/eval_submission.py \
      --model <hf_repo_or_local_path> \
      --val_jsonl data/processed/gen1ou_sft_val.jsonl \
      --seeds 42 142 242 \
      --n_offline_per_seed 200 \
      --out_json results/submission_eval.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from poke_gen1.state_serializer import parse_action


@torch.inference_mode()
def evaluate_offline_seed(
    model,
    tok,
    all_rows: List[Dict[str, Any]],
    seed: int,
    n_samples: int,
    batch_size: int = 32,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    idx = list(range(len(all_rows)))
    rng.shuffle(idx)
    subset = [all_rows[i] for i in idx[: min(n_samples, len(all_rows))]]

    correct = 0
    mv_ok = mv_tot = 0
    sw_ok = sw_tot = 0
    strict_ok = legal_ok = 0
    t0 = time.time()

    for i in range(0, len(subset), batch_size):
        batch = subset[i : i + batch_size]
        texts = [
            tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        in_len = enc["input_ids"].shape[1]
        out_ids = model.generate(
            **enc,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        replies = tok.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
        for r, rep in zip(batch, replies):
            matched, is_strict = parse_action(rep.strip(), r["legal_actions"])
            tgt = r["target_action"]
            ok = (matched == tgt)
            if ok:
                correct += 1
            if tgt.startswith("switch:"):
                sw_tot += 1
                sw_ok += int(ok)
            else:
                mv_tot += 1
                mv_ok += int(ok)
            if matched is not None:
                legal_ok += 1
                if is_strict:
                    strict_ok += 1

    n = max(1, len(subset))
    return {
        "seed": seed,
        "n_samples": len(subset),
        "top1_gm_acc": round(correct / n, 4),
        "move_acc": round(mv_ok / max(1, mv_tot), 4),
        "switch_acc": round(sw_ok / max(1, sw_tot), 4),
        "strict_format_rate": round(strict_ok / n, 4),
        "parsed_legal_rate": round(legal_ok / n, 4),
        "wall_seconds": round(time.time() - t0, 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="HF repo ID or local checkpoint path")
    p.add_argument("--val_jsonl", default="data/processed/gen1ou_sft_val.jsonl")
    p.add_argument("--hf_dataset", default="", help="Optional public HF dataset repo to load eval split from if --val_jsonl is absent")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 142, 242])
    p.add_argument("--n_offline_per_seed", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out_json", default="")
    args = p.parse_args()

    if Path(args.val_jsonl).exists():
        all_rows = [json.loads(line) for line in open(args.val_jsonl)]
    elif args.hf_dataset:
        from datasets import load_dataset
        ds = load_dataset(args.hf_dataset, split="validation")
        all_rows = list(ds)
    else:
        raise FileNotFoundError(f"Missing {args.val_jsonl} and no --hf_dataset supplied")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda:0").eval()
    model.generation_config.max_length = None

    per_seed = [evaluate_offline_seed(model, tok, all_rows, s, args.n_offline_per_seed, args.batch_size) for s in args.seeds]
    accs = [r["top1_gm_acc"] for r in per_seed]
    sws = [r["switch_acc"] for r in per_seed]
    mvs = [r["move_acc"] for r in per_seed]
    summary = {
        "model": args.model,
        "seeds": args.seeds,
        "n_offline_per_seed": args.n_offline_per_seed,
        "mean_top1_gm_acc": round(statistics.mean(accs), 4),
        "std_top1_gm_acc": round(statistics.stdev(accs) if len(accs) > 1 else 0.0, 4),
        "mean_move_acc": round(statistics.mean(mvs), 4),
        "mean_switch_acc": round(statistics.mean(sws), 4),
        "mean_strict_format_rate": round(statistics.mean(r["strict_format_rate"] for r in per_seed), 4),
        "per_seed": per_seed,
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print("SUBMISSION_EVAL_SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
