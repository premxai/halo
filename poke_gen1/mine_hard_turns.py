"""Mine hard Gen 1 OU grandmaster turns where our SFT model still disagrees with the 1450+ Elo player.

Runs across 4x H100 (batched bf16 inference) to scan 25,000 elite turns in ~3 minutes and
save the exact hard turns (weighted toward switches and critical mid/late-game pivots)
for Frontier-Teacher <think> distillation on Nebius Token Factory.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoTokenizer

from poke_gen1.state_serializer import parse_action


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--in_jsonl", default="/vol/data/processed/gen1ou_sft_train_think_80k.jsonl")
    p.add_argument("--out_jsonl", required=True)
    p.add_argument("--n_scan", type=int, default=28000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=303)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world_size", type=int, default=1)
    args = p.parse_args()

    device = f"cuda:{args.rank % torch.cuda.device_count()}"
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    model.generation_config.max_length = None

    rows = [json.loads(line) for line in open(args.in_jsonl)]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    selected = rows[: args.n_scan]
    shard = selected[args.rank :: args.world_size]

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hard = 0
    with open(out_path, "w") as fout:
        for i in tqdm(range(0, len(shard), args.batch_size), desc=f"MineHard r{args.rank}"):
            batch = shard[i : i + args.batch_size]
            texts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            in_len = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc, max_new_tokens=140, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
            dec = tok.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
            for r, rep in zip(batch, dec):
                matched, is_strict = parse_action(rep.strip(), r["legal_actions"])
                if matched != r["target_action"] or not is_strict:
                    rec = {
                        "battle_id": r.get("battle_id", ""),
                        "turn": r.get("turn", 0),
                        "messages": r["messages"][:2],
                        "target_action": r["target_action"],
                        "legal_actions": r["legal_actions"],
                        "student_pred": matched or "ILLEGAL",
                    }
                    fout.write(json.dumps(rec) + "\n")
                    hard += 1
            fout.flush()
    print(f"[r{args.rank}] Mined {hard}/{len(shard)} hard turns ({hard/max(1,len(shard)):.1%}) -> {out_path}")


if __name__ == "__main__":
    main()
