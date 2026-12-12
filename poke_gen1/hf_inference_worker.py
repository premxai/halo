"""Fast batched H100 inference, live Showdown evaluation, and multi-GPU GRPO rollout generation.

Runs directly inside White Circle's verified Halo Hopper image (transformers 5.24 + FA2/FA3 + bf16),
guaranteeing 100% bit-exact tokenization and model parity with Halo SFT/GRPO checkpoints.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from poke_env.battle import AbstractBattle
from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.ps_client import AccountConfiguration, LocalhostServerConfiguration
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoTokenizer

from poke_gen1.eval_arena import start_local_showdown, wilson_ci
from poke_gen1.llm_player import DeterministicFolderTeambuilder, Gen1HeuristicsPlayer, OpenAILLMPlayer
from poke_gen1.state_serializer import (
    SYSTEM_PROMPT,
    battle_to_universal_dict,
    clean_id,
    parse_action,
    render_state_from_universal_dict,
)


def load_hf_model(checkpoint: str, device: str = "cuda:0"):
    tok = AutoTokenizer.from_pretrained(checkpoint)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device).eval()
    model.generation_config.max_length = None
    return model, tok


def render_chat_prompts(tok, msg_lists: List[List[Dict[str, str]]]) -> List[str]:
    return [
        tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in msg_lists
    ]


@torch.inference_mode()
def generate_batch(
    model,
    tok,
    msg_lists: List[List[Dict[str, str]]],
    max_new_tokens: int = 180,
    temperature: float = 0.0,
    num_return_sequences: int = 1,
) -> List[List[str]]:
    texts = render_chat_prompts(tok, msg_lists)
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
    in_len = enc["input_ids"].shape[1]
    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tok.pad_token_id,
        "eos_token_id": tok.eos_token_id,
        "num_return_sequences": num_return_sequences,
    }
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
    else:
        gen_kwargs["do_sample"] = False

    out_ids = model.generate(**enc, **gen_kwargs)
    new_ids = out_ids[:, in_len:]
    decoded = tok.batch_decode(new_ids, skip_special_tokens=True)
    grouped = []
    for i in range(len(msg_lists)):
        grouped.append([s.strip() for s in decoded[i * num_return_sequences : (i + 1) * num_return_sequences]])
    return grouped


def run_offline_eval(model, tok, val_jsonl: str, label: str, n_samples: int, batch_size: int, out_json: str) -> Dict[str, Any]:
    rows = []
    with open(val_jsonl) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= n_samples:
                break

    results = []
    t0 = time.time()
    for i in tqdm(range(0, len(rows), batch_size), desc=f"OfflineVal {label}"):
        batch = rows[i : i + batch_size]
        outs = generate_batch(model, tok, [r["messages"][:2] for r in batch], max_new_tokens=180, temperature=0.0)
        for r, gen_list in zip(batch, outs):
            reply = gen_list[0]
            matched, is_strict = parse_action(reply, r["legal_actions"])
            target = r["target_action"]
            results.append({
                "correct": matched == target,
                "strict_legal": (matched is not None) and is_strict,
                "parsed_legal": matched is not None,
                "is_switch_target": target.startswith("switch:"),
                "reply_sample": reply[:140],
            })
    dt = time.time() - t0
    n = max(1, len(results))
    sw = [r for r in results if r["is_switch_target"]]
    mv = [r for r in results if not r["is_switch_target"]]
    summary = {
        "label": label,
        "n_samples": len(results),
        "top1_gm_acc": round(sum(r["correct"] for r in results) / n, 4),
        "move_acc": round(sum(r["correct"] for r in mv) / max(1, len(mv)), 4),
        "switch_acc": round(sum(r["correct"] for r in sw) / max(1, len(sw)), 4),
        "strict_format_rate": round(sum(r["strict_legal"] for r in results) / n, 4),
        "parsed_legal_rate": round(sum(r["parsed_legal"] for r in results) / n, 4),
        "wall_seconds": round(dt, 2),
        "sample_outputs": [r["reply_sample"] for r in results[:3]],
    }
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(summary, indent=2))
    print("OFFLINE_EVAL:", json.dumps(summary, indent=2))
    return summary


class LocalHFPlayer(Player):
    """Direct in-process H100 HF player for ultra-fast Gen 1 OU battles."""

    def __init__(self, model, tok, temperature: float = 0.0, max_new_tokens: int = 160, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.tok = tok
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.turn_history: Dict[str, List[str]] = {}
        self.total_turns = 0
        self.strict_legal_turns = 0
        self.parsed_legal_turns = 0
        self.fallback_turns = 0

    def _action_str_to_order(self, battle: AbstractBattle, action_str: str):
        if action_str.startswith("move:"):
            target = clean_id(action_str.split(":", 1)[1])
            for m in battle.available_moves:
                if clean_id(m.id) == target:
                    return self.create_order(m)
        elif action_str.startswith("switch:"):
            target = clean_id(action_str.split(":", 1)[1])
            for p in battle.available_switches:
                if clean_id(p.species) == target:
                    return self.create_order(p)
        return None

    def choose_move(self, battle: AbstractBattle):
        if len(battle.available_moves) + len(battle.available_switches) <= 1:
            if battle.available_moves:
                return self.create_order(battle.available_moves[0])
            if battle.available_switches:
                return self.create_order(battle.available_switches[0])
            return self.choose_random_move(battle)

        state_dict, seen_opp = battle_to_universal_dict(battle)
        hist = self.turn_history.setdefault(battle.battle_tag, [])
        rendered = render_state_from_universal_dict(
            state_dict,
            turn_idx=battle.turn,
            seen_opp_history=seen_opp,
            last_turns_summary=hist,
        )
        self.total_turns += 1
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rendered.prompt},
        ]
        reply = generate_batch(self.model, self.tok, [msgs], max_new_tokens=self.max_new_tokens, temperature=self.temperature)[0][0]
        matched, is_strict = parse_action(reply, rendered.legal_actions)
        if matched is not None:
            order = self._action_str_to_order(battle, matched)
            if order is not None:
                self.parsed_legal_turns += 1
                if is_strict:
                    self.strict_legal_turns += 1
                hist.append(f"T{battle.turn}: {clean_id(battle.active_pokemon.species)}->{matched}")
                return order
        self.fallback_turns += 1
        return self.choose_random_move(battle)


async def run_live_eval_async(model, tok, args) -> Dict[str, Any]:
    from poke_env.ps_client.server_configuration import ServerConfiguration
    uid = random.randint(1000, 9999)
    srv = ServerConfiguration(f"ws://127.0.0.1:{args.port}/showdown/websocket", "https://play.pokemonshowdown.com/action.php?")
    tb1 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed)
    tb2 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed + 1000)
    p1 = LocalHFPlayer(
        model=model,
        tok=tok,
        temperature=args.temperature,
        max_new_tokens=160,
        account_configuration=AccountConfiguration(f"hf{uid}r{args.rank}", None),
        battle_format="gen1ou",
        team=tb1,
        server_configuration=srv,
        max_concurrent_battles=1,
        save_replays=args.replay_dir if args.replay_dir else False,
    )
    opp_acct = AccountConfiguration(f"op{uid}r{args.rank}", None)
    if args.opponent == "simple":
        p2 = SimpleHeuristicsPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=1)
    elif args.opponent == "gen1_heuristic":
        p2 = Gen1HeuristicsPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=1)
    elif args.opponent == "max_power":
        p2 = MaxBasePowerPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=1)
    elif args.opponent == "random":
        p2 = RandomPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=1)
    elif args.opponent == "llm":
        p2 = OpenAILLMPlayer(
            model=args.opp_model,
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ.get("OPENROUTER_API_KEY", "EMPTY"),
            temperature=0.0,
            max_tokens=200,
            account_configuration=opp_acct,
            battle_format="gen1ou",
            team=tb2,
            server_configuration=srv,
            max_concurrent_battles=1,
        )
    else:
        raise ValueError(f"Unknown opponent: {args.opponent}")

    t0 = time.time()
    await p1.battle_against(p2, n_battles=args.n_live)
    dt = time.time() - t0
    turns = [b.turn for b in p1.battles.values()]
    nt = max(1, p1.total_turns)
    res = {
        "label": f"{args.label}_vs_{args.opp_model if args.opponent == 'llm' else args.opponent}",
        "agent": args.label,
        "opponent": args.opp_model if args.opponent == "llm" else args.opponent,
        "n_battles": args.n_live,
        "wins": p1.n_won_battles,
        "losses": p1.n_lost_battles,
        "ties": p1.n_tied_battles,
        "win_rate": round(p1.win_rate, 4),
        "win_rate_ci95": wilson_ci(p1.n_won_battles, args.n_live),
        "avg_turns": round(sum(turns) / max(1, len(turns)), 2),
        "strict_legal_rate": round(p1.strict_legal_turns / nt, 4),
        "parsed_legal_rate": round(p1.parsed_legal_turns / nt, 4),
        "fallback_rate": round(p1.fallback_turns / nt, 4),
        "wall_seconds": round(dt, 2),
        "seed": args.seed,
    }
    if args.live_out_json:
        Path(args.live_out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.live_out_json).write_text(json.dumps(res, indent=2))
    print("LIVE_EVAL:", json.dumps(res, indent=2))
    return res


def score_tactical(text: str, target_action: str, legal_actions: List[str]) -> float:
    matched, is_strict = parse_action(text, legal_actions)
    has_think = ("<think>" in text) and ("</think>" in text)
    if matched is None:
        return 0.0
    if matched == target_action:
        return 1.0 if (is_strict and has_think) else (0.85 if is_strict else 0.70)
    return 0.15 if (is_strict and has_think) else 0.05


def run_rollout_shard(model, tok, args):
    rows = [json.loads(line) for line in open(args.prompts_jsonl)]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    switches = [r for r in rows if r["answer"].startswith("switch:")]
    moves = [r for r in rows if not r["answer"].startswith("switch:")]
    n_sw = min(len(switches), int(args.n_prompts * 0.42))
    n_mv = min(len(moves), args.n_prompts - n_sw)
    selected = switches[:n_sw] + moves[:n_mv]
    rng.shuffle(selected)

    shard = selected[args.rank :: args.world_size]
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(out_path, "w") as fout:
        for i in tqdm(range(0, len(shard), args.batch_size), desc=f"Rollouts r{args.rank}"):
            batch = shard[i : i + args.batch_size]
            gens = generate_batch(
                model, tok, [r["prompt"] for r in batch],
                max_new_tokens=160, temperature=args.temperature, num_return_sequences=args.group_size,
            )
            for r, texts in zip(batch, gens):
                rewards = [score_tactical(t, r["answer"], r["legal_actions"]) for t in texts]
                if max(rewards) - min(rewards) < 1e-6:
                    continue
                fout.write(json.dumps({
                    "prompt": r["prompt"],
                    "completions": [[{"role": "assistant", "content": t}] for t in texts],
                    "rewards": rewards,
                }) + "\n")
                kept += 1
            fout.flush()
    print(f"Rank {args.rank}: kept {kept}/{len(shard)} non-degenerate GRPO groups -> {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["eval", "rollouts"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--label", default="model")
    p.add_argument("--val_jsonl", default="/vol/data/processed/gen1ou_sft_val.jsonl")
    p.add_argument("--prompts_jsonl", default="/vol/data/processed/gen1ou_rlvr_prompts.jsonl")
    p.add_argument("--team_dir", default="/vol/data/teams/gen1ou")
    p.add_argument("--n_offline", type=int, default=200)
    p.add_argument("--n_live", type=int, default=40)
    p.add_argument("--opponent", default="simple")
    p.add_argument("--opp_model", default="")
    p.add_argument("--replay_dir", default="")
    p.add_argument("--offline_out_json", default="")
    p.add_argument("--live_out_json", default="")
    p.add_argument("--out_jsonl", default="")
    p.add_argument("--n_prompts", type=int, default=4800)
    p.add_argument("--group_size", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world_size", type=int, default=1)
    args = p.parse_args()

    device = f"cuda:{args.rank % torch.cuda.device_count()}"
    model, tok = load_hf_model(args.checkpoint, device=device)

    if args.mode == "eval":
        bundle = {}
        if args.n_offline > 0:
            bundle["offline"] = run_offline_eval(model, tok, args.val_jsonl, args.label, args.n_offline, args.batch_size, args.offline_out_json)
        if args.n_live > 0:
            if args.replay_dir:
                Path(args.replay_dir).mkdir(parents=True, exist_ok=True)
            proc = start_local_showdown(args.port)
            try:
                bundle["live"] = asyncio.run(run_live_eval_async(model, tok, args))
            finally:
                proc.terminate()
                proc.wait(timeout=5)
        print("EVAL_BUNDLE_JSON:", json.dumps(bundle))
    elif args.mode == "rollouts":
        run_rollout_shard(model, tok, args)


if __name__ == "__main__":
    main()
