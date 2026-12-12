"""Evaluate any OpenAI-compatible model on held-out Gen 1 OU high-Elo grandmaster turns.

Measures:
- top1_gm_acc: exact match with the 1450+ Elo winning player's action
- strict_format_rate: valid \\boxed{move/switch: ...} inside legal actions
- parsed_legal_rate: any legal action extracted
Also records computed metrics to Qualia runtime table `gen1ou-offline-eval` when available.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

from openai import AsyncOpenAI
from tqdm import tqdm

from poke_gen1.state_serializer import parse_action


async def eval_one(
    client: AsyncOpenAI,
    model: str,
    row: Dict[str, Any],
    sem: asyncio.Semaphore,
    temperature: float,
    max_tokens: int,
) -> Dict[str, Any]:
    async with sem:
        t0 = time.time()
        reply = ""
        err = False
        for attempt in range(5):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=row["messages"][:2],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                msg = resp.choices[0].message
                reply = (msg.content or "").strip()
                err = False
                break
            except Exception:
                err = True
                await asyncio.sleep(min(20.0, 1.5 * (2 ** attempt)))
        dt = time.time() - t0
        matched, is_strict = parse_action(reply, row["legal_actions"])
        target = row["target_action"]
        return {
            "correct": matched == target,
            "strict_legal": (matched is not None) and is_strict,
            "parsed_legal": matched is not None,
            "api_error": err and (not reply),
            "latency_s": dt,
            "predicted": matched,
            "target": target,
            "is_switch_target": target.startswith("switch:"),
            "switch_correct": (matched == target) if target.startswith("switch:") else None,
        }


async def run_eval(args) -> Dict[str, Any]:
    api_key = os.environ.get(args.api_key_env, "EMPTY")
    client = AsyncOpenAI(base_url=args.base_url, api_key=api_key, timeout=60.0)
    rows: List[Dict[str, Any]] = []
    with open(args.val_jsonl) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= args.n_samples:
                break

    sem = asyncio.Semaphore(args.concurrency)
    pbar = tqdm(total=len(rows), desc=f"OfflineVal {args.label or args.model}")
    results = []
    batch_sz = args.concurrency * 2
    for i in range(0, len(rows), batch_sz):
        batch = rows[i : i + batch_sz]
        out = await asyncio.gather(*(eval_one(client, args.model, r, sem, args.temperature, args.max_tokens) for r in batch))
        results.extend(out)
        pbar.update(len(out))
    pbar.close()

    n = max(1, len(results))
    switch_rows = [r for r in results if r["is_switch_target"]]
    move_rows = [r for r in results if not r["is_switch_target"]]
    summary = {
        "label": args.label or args.model,
        "model": args.model,
        "n_samples": len(results),
        "top1_gm_acc": round(sum(r["correct"] for r in results) / n, 4),
        "move_acc": round(sum(r["correct"] for r in move_rows) / max(1, len(move_rows)), 4),
        "switch_acc": round(sum(r["correct"] for r in switch_rows) / max(1, len(switch_rows)), 4),
        "strict_format_rate": round(sum(r["strict_legal"] for r in results) / n, 4),
        "parsed_legal_rate": round(sum(r["parsed_legal"] for r in results) / n, 4),
        "api_errors": sum(r["api_error"] for r in results),
        "avg_latency_s": round(sum(r["latency_s"] for r in results) / n, 3),
    }

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))

    # Write to Qualia runtime table for citation-backed comparison (only clean zero-error runs)
    if summary["api_errors"] <= 2:
        try:
            import qualia
            tbl = qualia.table("gen1ou-offline-eval")
            receipt = await tbl.write([summary], row_ids=[summary["label"]])
            print("Qualia table receipt:", receipt)
        except Exception as e:
            print("Qualia table skipped:", e)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--val_jsonl", default="data/processed/gen1ou_sft_val.jsonl")
    p.add_argument("--model", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--base_url", default="https://openrouter.ai/api/v1")
    p.add_argument("--api_key_env", default="OPENROUTER_API_KEY")
    p.add_argument("--n_samples", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=220)
    p.add_argument("--out_json", default="")
    asyncio.run(run_eval(p.parse_args()))
