"""Mine surgical on-policy error pairs for White Circle Halo SMPO (Smooth Margin Preference Optimization).

Samples G=4 on-policy completions per natural-distribution elite Gen 1 OU state from the SFT checkpoint:
- chosen: strictly formatted <think> + exact grandmaster action (preferring the model's own correct rollout
  when available -> pure on-policy pair, else verified Nebius <think> ground truth)
- rejected: the model's own actual on-policy mistake (prioritizing illegal/malformed outputs, then wrong moves)
Zero artificial switch skew; zero noisy reward assignment.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoTokenizer

from poke_gen1.state_serializer import parse_action


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sft_think_jsonl", default="/vol/data/processed/gen1ou_sft_train_think_45k.jsonl")
    p.add_argument("--out_jsonl", required=True)
    p.add_argument("--n_prompts", type=int, default=12000)
    p.add_argument("--group_size", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--seed", type=int, default=101)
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

    rows = [json.loads(line) for line in open(args.sft_think_jsonl)]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    selected = rows[: args.n_prompts]
    shard = selected[args.rank :: args.world_size]

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pairs = 0
    pure_onpolicy = 0

    with open(out_path, "w") as fout:
        for i in tqdm(range(0, len(shard), args.batch_size), desc=f"SMPO-mine r{args.rank}"):
            batch = shard[i : i + args.batch_size]
            prompts = [r["messages"][:2] for r in batch]
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in prompts]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            in_len = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc,
                max_new_tokens=160,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                num_return_sequences=args.group_size,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            dec = tok.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)

            for bi, r in enumerate(batch):
                gens = [s.strip() for s in dec[bi * args.group_size : (bi + 1) * args.group_size] if s.strip()]
                target = r["target_action"]
                legal = r["legal_actions"]
                gt_reply = r["messages"][2]["content"].strip()

                good_onpolicy = []
                bad_illegal = []
                bad_wrong = []
                for g in gens:
                    matched, is_strict = parse_action(g, legal)
                    has_think = ("<think>" in g) and ("</think>" in g)
                    if matched == target and is_strict and has_think:
                        good_onpolicy.append(g)
                    elif matched is None or not is_strict:
                        bad_illegal.append(g)
                    elif matched != target:
                        bad_wrong.append(g)

                rejected = bad_illegal[0] if bad_illegal else (bad_wrong[0] if bad_wrong else None)
                if rejected is None:
                    continue
                if good_onpolicy:
                    chosen = good_onpolicy[0]
                    pure_onpolicy += 1
                else:
                    chosen = gt_reply
                if not chosen or not rejected or chosen == rejected:
                    continue

                fout.write(json.dumps({
                    "prompt": r["messages"][:2],
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                }) + "\n")
                pairs += 1
            fout.flush()

    print(f"[r{args.rank}] Mined {pairs} SMPO pairs ({pure_onpolicy} pure on-policy) from {len(shard)} prompts -> {out_path}")


if __name__ == "__main__":
    main()
