"""Build leak-free Gen 1 OU SFT & RLVR datasets from Metamon parsed replays.

Streams data/raw/gen1ou.tar.gz directly (no huge unpack needed), selects WIN
trajectories with ELO >= min_elo, splits strictly by battle_id, and renders
every turn via poke_gen1.state_serializer (identical to live poke-env play).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lz4.frame
import os
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from poke_gen1.state_serializer import (
    SYSTEM_PROMPT,
    clean_id,
    render_state_from_universal_dict,
)


def parse_replay_filename(name: str) -> Optional[Dict[str, Any]]:
    base = name.split("/")[-1]
    if not base.endswith(".json.lz4"):
        return None
    stem = base[:-len(".json.lz4")]
    parts = stem.split("_")
    if len(parts) < 5:
        return None
    battle_id = parts[0]
    wl = parts[-1]
    try:
        elo = int(parts[1])
    except ValueError:
        elo = -1
    return {"battle_id": battle_id, "elo": elo, "outcome": wl, "filename": base}


def is_val_battle(battle_id: str, val_mod: int = 20) -> bool:
    """Deterministic 5% holdout split strictly by battle_id."""
    h = int(hashlib.sha256(battle_id.encode("utf-8")).hexdigest()[:8], 16)
    return (h % val_mod) == 0


def build_datasets(
    tar_path: str = "data/raw/gen1ou.tar.gz",
    out_dir: str = "data/processed",
    min_elo: int = 1400,
    max_train_turns: int = 60000,
    max_val_turns: int = 2500,
    max_rlvr_prompts: int = 20000,
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_path = out / "gen1ou_sft_train.jsonl"
    val_path = out / "gen1ou_sft_val.jsonl"
    rlvr_path = out / "gen1ou_rlvr_prompts.jsonl"

    stats = Counter()
    elo_hist = Counter()

    with (
        tarfile.open(tar_path, "r:gz") as tf,
        open(train_path, "w") as f_train,
        open(val_path, "w") as f_val,
        open(rlvr_path, "w") as f_rlvr,
    ):
        for member in tqdm(tf, desc="Scanning gen1ou.tar.gz"):
            if not member.isfile():
                continue
            meta = parse_replay_filename(member.name)
            if meta is None:
                continue
            stats["total_files"] += 1
            if meta["outcome"] != "WIN" or meta["elo"] < min_elo:
                continue
            stats["selected_battles"] += 1
            elo_hist[f"{(meta['elo'] // 100) * 100}+"] += 1

            raw_bytes = tf.extractfile(member).read()
            obj = json.loads(lz4.frame.decompress(raw_bytes))
            states: List[Dict[str, Any]] = obj["states"]
            actions: List[int] = obj["actions"]
            val_split = is_val_battle(meta["battle_id"])

            seen_opp: Dict[str, Dict[str, Any]] = {}
            recent_log: List[str] = []

            for t, (st, act_idx) in enumerate(zip(states, actions)):
                # Update seen opponent tracker BEFORE rendering
                opp = st["opponent_active_pokemon"]
                opp_name = clean_id(opp["name"])
                if opp_name and opp_name != "unknown":
                    entry = seen_opp.setdefault(opp_name, {"hp_pct": 1.0, "status": "nostatus", "moves": set()})
                    entry["hp_pct"] = float(opp.get("hp_pct", 1.0))
                    entry["status"] = opp.get("status", "nostatus")
                    for m in opp.get("moves", []):
                        mn = clean_id(m.get("name", ""))
                        if mn and mn != "nomove":
                            entry["moves"].add(mn)
                    opm = clean_id((st.get("opponent_prev_move") or {}).get("name", ""))
                    if opm and opm != "nomove":
                        entry["moves"].add(opm)

                if act_idx is None or act_idx < 0:
                    stats["skipped_missing_action"] += 1
                    continue
                if st.get("battle_won") or st.get("battle_lost"):
                    continue

                rendered = render_state_from_universal_dict(
                    st,
                    turn_idx=t + 1,
                    seen_opp_history={k: {**v, "moves": sorted(v["moves"])} for k, v in seen_opp.items()},
                    last_turns_summary=recent_log,
                )
                # Map universal idx back to legal action string
                idx_to_act = {v: k for k, v in rendered.action_to_universal_idx.items()}
                target_act = idx_to_act.get(int(act_idx))
                if target_act is None:
                    stats["skipped_unmapped_action"] += 1
                    continue

                # Skip trivial single-action forced turns from SFT/RLVR to keep signal dense
                if len(rendered.legal_actions) < 2:
                    stats["skipped_trivial_single_action"] += 1
                    recent_log.append(f"T{t+1}: {clean_id(st['player_active_pokemon']['name'])}->{target_act}")
                    continue

                # Concise baseline completion (Halo native \boxed{} format; enriched with <think> in Stage 1b)
                assistant_text = f"\\boxed{{{target_act}}}"
                record = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": rendered.prompt},
                        {"role": "assistant", "content": assistant_text},
                    ],
                    "battle_id": meta["battle_id"],
                    "elo": meta["elo"],
                    "turn": t + 1,
                    "target_action": target_act,
                    "target_universal_idx": int(act_idx),
                    "legal_actions": rendered.legal_actions,
                    "action_to_universal_idx": rendered.action_to_universal_idx,
                }

                if val_split:
                    if stats["val_turns"] < max_val_turns:
                        f_val.write(json.dumps(record) + "\n")
                        stats["val_turns"] += 1
                else:
                    if stats["train_turns"] < max_train_turns:
                        f_train.write(json.dumps(record) + "\n")
                        stats["train_turns"] += 1
                    if stats["rlvr_prompts"] < max_rlvr_prompts and t >= 2:
                        rlvr_rec = {
                            "prompt": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": rendered.prompt},
                            ],
                            "answer": target_act,
                            "battle_id": meta["battle_id"],
                            "elo": meta["elo"],
                            "turn": t + 1,
                            "legal_actions": rendered.legal_actions,
                            "target_universal_idx": int(act_idx),
                        }
                        f_rlvr.write(json.dumps(rlvr_rec) + "\n")
                        stats["rlvr_prompts"] += 1

                recent_log.append(f"T{t+1}: {clean_id(st['player_active_pokemon']['name'])}->{target_act}")

            if (
                stats["train_turns"] >= max_train_turns
                and stats["val_turns"] >= max_val_turns
                and stats["rlvr_prompts"] >= max_rlvr_prompts
            ):
                break

    summary = {"stats": dict(stats), "elo_hist": dict(sorted(elo_hist.items()))}
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar_path", default="data/raw/gen1ou.tar.gz")
    parser.add_argument("--out_dir", default="data/processed")
    parser.add_argument("--min_elo", type=int, default=1400)
    parser.add_argument("--max_train_turns", type=int, default=60000)
    parser.add_argument("--max_val_turns", type=int, default=2500)
    parser.add_argument("--max_rlvr_prompts", type=int, default=20000)
    args = parser.parse_args()
    build_datasets(
        tar_path=args.tar_path,
        out_dir=args.out_dir,
        min_elo=args.min_elo,
        max_train_turns=args.max_train_turns,
        max_val_turns=args.max_val_turns,
        max_rlvr_prompts=args.max_rlvr_prompts,
    )
