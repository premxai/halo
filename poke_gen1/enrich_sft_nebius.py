"""Enrich high-Elo Gen 1 OU SFT turns with concise 1-2 sentence tactical <think> traces
using Nebius Token Factory (OpenAI-compatible API).

Preserves the exact ground-truth grandmaster action from the replay inside \\boxed{...},
and saves progress incrementally so interrupted runs resume cleanly.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Dict, Any

from openai import AsyncOpenAI
from tqdm import tqdm


TEACHER_SYS = (
    "You are a Gen 1 OU (Red/Blue) competitive Pokemon Showdown grandmaster analyst. Given a battle state and "
    "the winning player's chosen action, write ONLY a concise 1-2 sentence tactical rationale (under 40 words) "
    "explaining WHY that action is strong in Gen 1 OU. "
    "STRICT ACCURACY RULES: Never invent type weaknesses—rely ONLY on the exact multipliers shown in the prompt "
    "(e.g., Psychic resists Psychic 0.5x; Exeggutor resists Psychic and threatens Sleep Powder/Explosion; Chansey walls Special hits; "
    "Tauros is an endgame sweeper). Do NOT mention that the action was given to you. Output plain text only (no tags)."
)


async def enrich_one(
    client: AsyncOpenAI,
    model: str,
    row: Dict[str, Any],
    sem: asyncio.Semaphore,
) -> Dict[str, Any]:
    prompt_txt = row["messages"][1]["content"]
    target = row["target_action"]
    user_msg = f"{prompt_txt}\n\nGrandmaster chosen action: {target}\nExplain why in 1-2 short sentences:"
    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": TEACHER_SYS},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.3,
                    max_tokens=90,
                )
                rationale = (resp.choices[0].message.content or "").strip().replace("\n", " ")
                rationale = rationale.replace("<think>", "").replace("</think>", "").strip()
                if rationale:
                    out = dict(row)
                    msgs = [dict(m) for m in row["messages"]]
                    msgs[2]["content"] = f"<think>{rationale}</think>\n\\boxed{{{target}}}"
                    out["messages"] = msgs
                    return out
            except Exception:
                await asyncio.sleep(0.5 * (attempt + 1))
    # Fallback keeps concise deterministic rationale
    out = dict(row)
    msgs = [dict(m) for m in row["messages"]]
    msgs[2]["content"] = f"<think>Selecting {target} gives the best Gen 1 OU matchup and tempo here.</think>\n\\boxed{{{target}}}"
    out["messages"] = msgs
    return out


async def main_async(args):
    api_key = os.environ["NEBIUS_API_KEY"]
    client = AsyncOpenAI(base_url=args.base_url, api_key=api_key, timeout=45.0)
    in_path = Path(args.in_jsonl)
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_keys = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done_keys.add((r["battle_id"], r["turn"]))
                except Exception:
                    pass

    rows = []
    with open(in_path) as f:
        for line in f:
            r = json.loads(line)
            if (r["battle_id"], r["turn"]) in done_keys:
                continue
            rows.append(r)
            if len(rows) + len(done_keys) >= args.max_examples:
                break

    print(f"Already enriched: {len(done_keys)} | Remaining to enrich: {len(rows)}")
    sem = asyncio.Semaphore(args.concurrency)
    with open(out_path, "a") as fout:
        pbar = tqdm(total=len(rows), desc="Enriching Gen1OU <think>")
        batch_size = args.concurrency * 4
        for i in range(0, len(rows), batch_size):
            batch = rows[i : i + batch_size]
            results = await asyncio.gather(*(enrich_one(client, args.model, r, sem) for r in batch))
            for rec in results:
                fout.write(json.dumps(rec) + "\n")
            fout.flush()
            pbar.update(len(results))
        pbar.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in_jsonl", default="data/processed/gen1ou_sft_train.jsonl")
    p.add_argument("--out_jsonl", default="data/processed/gen1ou_sft_train_think.jsonl")
    p.add_argument("--base_url", default="https://api.tokenfactory.nebius.com/v1/")
    p.add_argument("--model", default="Qwen/Qwen3-32B-fast")
    p.add_argument("--max_examples", type=int, default=25000)
    p.add_argument("--concurrency", type=int, default=24)
    asyncio.run(main_async(p.parse_args()))
