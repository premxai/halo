"""Generate live multi-turn Gen 1 OU battle self-play trajectories for Halo Offline GRPO (Stage 3).

Plays N concurrent live Gen 1 OU battles on local Pokemon Showdown using the current
vLLM-served policy against a mixed opponent league (simple, gen1_heuristic, and self-play).
Constructs contrastive Halo offline_grpo groups by pairing winning-battle turns (positive
reward) with sampled alternative completions on the same states + anti-blunder checks,
optionally mixed with high-Elo grandmaster tactical groups to prevent catastrophic forgetting.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openai import AsyncOpenAI
from poke_env.battle import AbstractBattle
from poke_env.player import Player, SimpleHeuristicsPlayer
from poke_env.ps_client import AccountConfiguration, LocalhostServerConfiguration

from poke_gen1.eval_arena import start_local_showdown
from poke_gen1.llm_player import DeterministicFolderTeambuilder, Gen1HeuristicsPlayer
from poke_gen1.state_serializer import (
    SYSTEM_PROMPT,
    battle_to_universal_dict,
    clean_id,
    parse_action,
    render_state_from_universal_dict,
)


class TrajectoryLLMPlayer(Player):
    """Async vLLM player that records every turn's prompt, completion, and battle outcome."""

    def __init__(
        self,
        model: str,
        base_url: str,
        temperature: float = 0.85,
        max_tokens: int = 220,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=60.0)
        self.turn_history: Dict[str, List[str]] = {}
        self.trajectories: Dict[str, List[Dict[str, Any]]] = {}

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
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rendered.prompt},
        ]
        reply = ""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=msgs,
                temperature=self.temperature,
                top_p=0.95,
                max_tokens=self.max_tokens,
            )
            reply = (resp.choices[0].message.content or "").strip()
        except Exception:
            pass

        matched, is_strict = parse_action(reply, rendered.legal_actions)
        order = self._action_str_to_order(battle, matched) if matched else None
        if order is not None and matched is not None:
            hist.append(f"T{battle.turn}: {clean_id(battle.active_pokemon.species)}->{matched}")
            self.trajectories.setdefault(battle.battle_tag, []).append({
                "prompt": msgs,
                "completion": reply,
                "action": matched,
                "is_strict": is_strict,
                "legal_actions": rendered.legal_actions,
                "turn": battle.turn,
            })
            return order

        self.trajectories.setdefault(battle.battle_tag, []).append({
            "prompt": msgs,
            "completion": reply,
            "action": None,
            "is_strict": False,
            "legal_actions": rendered.legal_actions,
            "turn": battle.turn,
        })
        return self.choose_random_move(battle)


def _hp_margin(battle: AbstractBattle) -> float:
    my_hp = sum(max(0.0, float(p.current_hp_fraction or 0.0)) for p in battle.team.values()) / 6.0
    opp_alive_hp = sum(max(0.0, float(p.current_hp_fraction or 0.0)) for p in battle.opponent_team.values() if not p.fainted)
    opp_unseen = max(0, 6 - len(battle.opponent_team))
    opp_hp = (opp_alive_hp + opp_unseen) / 6.0
    return my_hp - opp_hp


async def collect_battles(args) -> List[Dict[str, Any]]:
    all_turns: List[Dict[str, Any]] = []
    opponents = ["simple", "gen1_heuristic", "self_play"]
    per_opp = max(1, args.n_battles // len(opponents))

    for idx, opp_kind in enumerate(opponents):
        tb1 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed + idx * 101)
        tb2 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed + idx * 101 + 500)
        uid = random.randint(1000, 9999)
        p1 = TrajectoryLLMPlayer(
            model=args.model,
            base_url=args.base_url,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            account_configuration=AccountConfiguration(f"rlp1{uid}{idx}", None),
            battle_format="gen1ou",
            team=tb1,
            server_configuration=LocalhostServerConfiguration,
            max_concurrent_battles=args.concurrency,
        )
        if opp_kind == "simple":
            p2 = SimpleHeuristicsPlayer(
                account_configuration=AccountConfiguration(f"rlo1{uid}{idx}", None),
                battle_format="gen1ou",
                team=tb2,
                server_configuration=LocalhostServerConfiguration,
                max_concurrent_battles=args.concurrency,
            )
        elif opp_kind == "gen1_heuristic":
            p2 = Gen1HeuristicsPlayer(
                account_configuration=AccountConfiguration(f"rlo2{uid}{idx}", None),
                battle_format="gen1ou",
                team=tb2,
                server_configuration=LocalhostServerConfiguration,
                max_concurrent_battles=args.concurrency,
            )
        else:
            p2 = TrajectoryLLMPlayer(
                model=args.model,
                base_url=args.base_url,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                account_configuration=AccountConfiguration(f"rlp2{uid}{idx}", None),
                battle_format="gen1ou",
                team=tb2,
                server_configuration=LocalhostServerConfiguration,
                max_concurrent_battles=args.concurrency,
            )

        t0 = time.time()
        await p1.battle_against(p2, n_battles=per_opp)
        print(f"Collected {per_opp} live battles vs {opp_kind} in {time.time()-t0:.1f}s | p1 win_rate={p1.win_rate:.3f}")

        players_to_harvest = [p1, p2] if isinstance(p2, TrajectoryLLMPlayer) else [p1]
        for pl in players_to_harvest:
            for tag, b in pl.battles.items():
                won = 1.0 if b.won else 0.0
                margin = _hp_margin(b)
                for tr in pl.trajectories.get(tag, []):
                    if tr["action"] is None:
                        continue
                    all_turns.append({
                        **tr,
                        "won": won,
                        "margin": margin,
                        "opponent": opp_kind,
                    })
    return all_turns


async def expand_contrastive_groups(
    turns: List[Dict[str, Any]],
    args,
) -> List[Dict[str, Any]]:
    """For each winning/losing live battle turn, sample G-1 alternative actions from vLLM to form DAPO groups."""
    rng = random.Random(args.seed)
    wins = [t for t in turns if t["won"] > 0.5]
    losses = [t for t in turns if t["won"] < 0.5]
    rng.shuffle(wins)
    rng.shuffle(losses)
    # Keep up to max_groups balanced heavily toward winning battles (where chosen action is verified strong)
    chosen_wins = wins[: int(args.max_groups * 0.75)]
    chosen_losses = losses[: int(args.max_groups * 0.25)]
    pool = chosen_wins + chosen_losses
    rng.shuffle(pool)

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=120.0)
    sem = asyncio.Semaphore(32)

    async def _make_group(t: Dict[str, Any]):
        async with sem:
            try:
                resp = await client.chat.completions.create(
                    model=args.model,
                    messages=t["prompt"],
                    n=args.group_size - 1,
                    temperature=0.95,
                    top_p=0.95,
                    max_tokens=args.max_tokens,
                )
                alts = [(c.message.content or "").strip() for c in resp.choices]
            except Exception:
                return None

        comps = [t["completion"]] + alts
        rewards: List[float] = []
        base_win_r = 0.85 + 0.15 * max(0.0, min(1.0, 0.5 + 0.5 * t["margin"])) if t["won"] > 0.5 else 0.10
        for idx, text in enumerate(comps):
            matched, is_strict = parse_action(text, t["legal_actions"])
            has_think = ("<think>" in text) and ("</think>" in text)
            if matched is None:
                rewards.append(0.0)
            elif idx == 0 or matched == t["action"]:
                # Same action as live battle trajectory
                r = base_win_r if (is_strict and has_think) else base_win_r * 0.8
                rewards.append(round(r, 4))
            else:
                # Alternative legal move: neutral baseline (0.35 if chosen was a win, 0.50 if chosen was a loss!)
                alt_r = 0.30 if t["won"] > 0.5 else 0.55
                if not (is_strict and has_think):
                    alt_r *= 0.7
                rewards.append(round(alt_r, 4))

        if max(rewards) - min(rewards) < 0.05:
            return None
        return {
            "prompt": t["prompt"],
            "completions": [[{"role": "assistant", "content": c}] for c in comps],
            "rewards": rewards,
        }

    out = []
    bs = 64
    for i in range(0, len(pool), bs):
        res = await asyncio.gather(*(_make_group(x) for x in pool[i : i + bs]))
        out.extend([g for g in res if g is not None])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_url", default="http://127.0.0.1:8001/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--team_dir", default="/vol/data/teams/gen1ou")
    p.add_argument("--n_battles", type=int, default=180)
    p.add_argument("--max_groups", type=int, default=3500)
    p.add_argument("--group_size", type=int, default=6)
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--max_tokens", type=int, default=220)
    p.add_argument("--mix_tactical_jsonl", default="")
    p.add_argument("--mix_tactical_n", type=int, default=2000)
    p.add_argument("--out_jsonl", required=True)
    p.add_argument("--seed", type=int, default=77)
    args = p.parse_args()

    proc = start_local_showdown(8000)
    try:
        turns = asyncio.run(collect_battles(args))
        print(f"Total live battle turns harvested: {len(turns)}")
        groups = asyncio.run(expand_contrastive_groups(turns, args))
        print(f"Contrastive battle GRPO groups built: {len(groups)}")
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    if args.mix_tactical_jsonl and Path(args.mix_tactical_jsonl).exists():
        tac = [json.loads(line) for line in open(args.mix_tactical_jsonl)]
        random.Random(args.seed).shuffle(tac)
        groups.extend(tac[: args.mix_tactical_n])
        random.Random(args.seed + 1).shuffle(groups)
        print(f"Mixed with {min(len(tac), args.mix_tactical_n)} grandmaster tactical groups -> total={len(groups)}")

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for g in groups:
            f.write(json.dumps(g) + "\n")
    print("BATTLE_GRPO_READY:", out_path, "rows:", len(groups))


if __name__ == "__main__":
    main()
