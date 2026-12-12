"""Distill frontier-teacher <think> traces on the hardest Gen 1 OU grandmaster turns.

Uses Nebius Token Factory (`deepseek-ai/DeepSeek-V4-Pro-0813` or `google/gemma-3-27b-it`)
with dual API key pooling (NEBIUS_API_KEY + CUSTOM_GATEWAY_API_KEY when distinct) to write
concise, factually grounded Gen 1 OU tactical reasoning explaining why the 1450+ Elo
grandmaster's `target_action` beats the student's mistake (`student_pred`).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

from openai import AsyncOpenAI
from tqdm import tqdm

from poke_gen1.state_serializer import SYSTEM_PROMPT


TEACHER_SYS = (
    "You are a Gen 1 OU Pokemon Showdown grandmaster coach. "
    "Write ONE crisp tactical reasoning block (2-3 sentences, max 55 words) explaining why "
    "the grandmaster chose TARGET_ACTION over STUDENT_MISTAKE in Gen 1 OU mechanics "
    "(remember: Gen 1 has unified Special, Ghost=0x vs Psychic, Bug=2x vs Psychic/Poison, "
    "Sleep Clause, Freeze Clause, 25% full paralysis, crit rate = BaseSpeed/512, Hyper Beam skips recharge on KO). "
    "Output ONLY the reasoning text with NO tags, NO markdown, and NO action line."
)


def _clean_think(text: str) -> str:
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s+", " ", text).strip()
    # Remove accidental Action: tail if teacher included one
    text = re.split(r"\bAction\s*:", text, maxsplit=1)[0].strip()
    return text


async def distill_all(
    in_jsonl: str,
    out_jsonl: str,
    model: str,
    max_samples: int,
    concurrency: int,
):
    keys = []
    for kname in ("NEBIUS_API_KEY", "CUSTOM_GATEWAY_API_KEY"):
        val = os.environ.get(kname, "").strip()
        if val and val not in keys:
            keys.append(val)
    if not keys:
        raise RuntimeError("Need NEBIUS_API_KEY or CUSTOM_GATEWAY_API_KEY")

    base_url = os.environ.get("CUSTOM_GATEWAY_BASE_URL", "https://api.tokenfactory.nebius.com/v1").strip()
    clients = [AsyncOpenAI(api_key=k, base_url=base_url, timeout=60.0) for k in keys]
    print(f"Distilling with model={model} across {len(clients)} Nebius key(s), concurrency={concurrency}")

    rows = [json.loads(line) for line in open(in_jsonl)]
    # Prioritize switches first (highest leverage in Gen 1 OU), then moves
    switches = [r for r in rows if r["target_action"].startswith("switch ")]
    moves = [r for r in rows if not r["target_action"].startswith("switch ")]
    ordered = (switches + moves)[:max_samples]

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                rec = json.loads(line)
                done_keys.add((rec.get("battle_id"), rec.get("turn"), rec.get("target_action")))
            except Exception:
                pass

    todo = [r for r in ordered if (r.get("battle_id"), r.get("turn"), r.get("target_action")) not in done_keys]
    print(f"Selected {len(ordered)} hard turns ({len(switches)} switches available), {len(done_keys)} cached, {len(todo)} todo")

    sem = asyncio.Semaphore(concurrency)
    pbar = tqdm(total=len(todo), desc="NebiusHardDistill")
    written = 0

    async def worker(idx: int, r: dict) -> dict | None:
        client = clients[idx % len(clients)]
        user_state = r["messages"][1]["content"]
        prompt = (
            f"{user_state}\n\n"
            f"Grandmaster TARGET_ACTION: {r['target_action']}\n"
            f"Student mistake: {r.get('student_pred', 'unknown')}\n"
            f"Explain concisely in 2-3 sentences why {r['target_action']} is optimal here."
        )
        async with sem:
            for attempt in range(4):
                try:
                    resp = await client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": TEACHER_SYS},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.2,
                        max_tokens=220,
                    )
                    raw = (resp.choices[0].message.content or "").strip()
                    think = _clean_think(raw)
                    if len(think) >= 25:
                        return {
                            "battle_id": r.get("battle_id", ""),
                            "turn": r.get("turn", 0),
                            "target_action": r["target_action"],
                            "legal_actions": r["legal_actions"],
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": user_state},
                                {
                                    "role": "assistant",
                                    "content": f"<think>\n{think}\n</think>\nAction: {r['target_action']}",
                                },
                            ],
                        }
                except Exception:
                    await asyncio.sleep(min(10.0, 1.5 * (2 ** attempt)))
            return None

    with open(out_path, "a") as fout:
        batch_size = max(concurrency * 2, 64)
        for i in range(0, len(todo), batch_size):
            chunk = todo[i : i + batch_size]
            results = await asyncio.gather(*(worker(i + j, r) for j, r in enumerate(chunk)))
            for rec in results:
                if rec is not None:
                    fout.write(json.dumps(rec) + "\n")
                    written += 1
            fout.flush()
            pbar.update(len(chunk))
    pbar.close()
    print(f"Distilled {written} new hard turns -> {out_path} (total cached+new={len(done_keys) + written})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in_jsonl", required=True)
    p.add_argument("--out_jsonl", required=True)
    p.add_argument("--model", default="google/gemma-3-27b-it")
    p.add_argument("--max_samples", type=int, default=12000)
    p.add_argument("--concurrency", type=int, default=48)
    args = p.parse_args()
    asyncio.run(distill_all(args.in_jsonl, args.out_jsonl, args.model, args.max_samples, args.concurrency))


if __name__ == "__main__":
    main()
