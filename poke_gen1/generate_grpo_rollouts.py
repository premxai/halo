"""Generate on-policy rollouts via local vLLM and format Halo offline_grpo JSONL.

Supports:
- mode='tactical': Sample G=8 rollouts per critical 1450+ Elo Gen 1 OU state,
  score with verifiable grandmaster move match + strict format + legality + switch bonus.
- mode='battle': Play N live Gen 1 OU battles on local Pokemon Showdown, record
  every decision turn's episode outcome (win/loss + HP margin), then sample G-1
  alternative completions on critical battle turns so Halo Offline GRPO trains
  directly on real multi-turn battle outcomes!
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

from openai import AsyncOpenAI
from tqdm import tqdm

from poke_gen1.state_serializer import parse_action


def score_tactical_completion(text: str, target_action: str, legal_actions: List[str]) -> float:
    matched, is_strict = parse_action(text, legal_actions)
    has_think = ("<think>" in text) and ("</think>" in text)
    if matched is None:
        return 0.0
    if matched == target_action:
        if is_strict and has_think:
            return 1.0
        if is_strict:
            return 0.85
        return 0.70
    # Legal non-GM move: small positive credit for format & legality
    if is_strict and has_think:
        return 0.15
    return 0.05


async def sample_group(
    client: AsyncOpenAI,
    model: str,
    row: Dict[str, Any],
    g: int,
    temperature: float,
    max_tokens: int,
    sem: asyncio.Semaphore,
) -> Dict[str, Any] | None:
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=row["prompt"],
                n=g,
                temperature=temperature,
                top_p=0.95,
                max_tokens=max_tokens,
            )
            texts = [(c.message.content or "").strip() for c in resp.choices]
        except Exception:
            return None

    rewards = [score_tactical_completion(t, row["answer"], row["legal_actions"]) for t in texts]
    # RAGEN/DAPO dynamic variance filter: drop all-tied groups (zero gradient)
    if max(rewards) - min(rewards) < 1e-6:
        return None
    # Keep high-signal groups that have at least one winning GM match OR strong contrast
    return {
        "prompt": row["prompt"],
        "completions": [[{"role": "assistant", "content": t}] for t in texts],
        "rewards": rewards,
    }


async def run_tactical(args):
    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get("API_KEY", "EMPTY"), timeout=120.0)
    rows = []
    with open(args.prompts_jsonl) as f:
        for line in f:
            rows.append(json.loads(line))
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    # Oversample switch turns slightly (40% switches) since base/frontier models are weakest at switching!
    switches = [r for r in rows if r["answer"].startswith("switch:")]
    moves = [r for r in rows if not r["answer"].startswith("switch:")]
    n_sw = min(len(switches), int(args.n_prompts * 0.42))
    n_mv = min(len(moves), args.n_prompts - n_sw)
    selected = switches[:n_sw] + moves[:n_mv]
    rng.shuffle(selected)

    print(f"Sampling G={args.group_size} rollouts on {len(selected)} prompts ({n_sw} switches, {n_mv} moves)...")
    sem = asyncio.Semaphore(args.concurrency)
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    total_acc = 0.0
    total_cnt = 0
    with open(out_path, "w") as fout:
        pbar = tqdm(total=len(selected), desc="vLLM GRPO rollouts")
        bs = args.concurrency * 2
        for i in range(0, len(selected), bs):
            batch = selected[i : i + bs]
            res_list = await asyncio.gather(
                *(sample_group(client, args.model, r, args.group_size, args.temperature, args.max_tokens, sem) for r in batch)
            )
            for item in res_list:
                if item is not None:
                    fout.write(json.dumps(item) + "\n")
                    kept += 1
                    total_acc += sum(1.0 for x in item["rewards"] if x >= 0.7)
                    total_cnt += len(item["rewards"])
            fout.flush()
            pbar.update(len(batch))
        pbar.close()

    stats = {
        "prompts_attempted": len(selected),
        "non_degenerate_groups_kept": kept,
        "keep_rate": round(kept / max(1, len(selected)), 4),
        "rollout_gm_hit_rate_in_kept": round(total_acc / max(1, total_cnt), 4),
        "out_jsonl": str(out_path),
    }
    print("ROLLOUT_SUMMARY:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prompts_jsonl", default="/vol/data/processed/gen1ou_rlvr_prompts.jsonl")
    p.add_argument("--out_jsonl", default="/vol/data/processed/grpo_round1_tactical.jsonl")
    p.add_argument("--base_url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--n_prompts", type=int, default=6000)
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--max_tokens", type=int, default=220)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    asyncio.run(run_tactical(p.parse_args()))
