"""Reproducible local Gen 1 OU evaluation arena for Base vs SFT vs GRPO vs Frontier models."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

from poke_env.player import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.ps_client import LocalhostServerConfiguration

from poke_gen1.llm_player import (
    DeterministicFolderTeambuilder,
    Gen1HeuristicsPlayer,
    OpenAILLMPlayer,
)


def wilson_ci(wins: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def start_local_showdown(port: int = 8000) -> subprocess.Popen:
    import shutil
    showdown_dir = Path("external/pokemon-showdown").resolve()
    node_bin = shutil.which("node") or "/vol/node22/bin/node"
    err_log = Path(f"/tmp/showdown_{port}.log")
    err_fh = open(err_log, "w")
    proc = subprocess.Popen(
        [node_bin, "pokemon-showdown", "start", "--no-security", "--port", str(port)],
        cwd=str(showdown_dir),
        stdout=err_fh,
        stderr=subprocess.STDOUT,
    )
    for _ in range(360):
        if proc.poll() is not None:
            err_fh.close()
            raise RuntimeError(f"Pokemon Showdown exited {proc.returncode}: {err_log.read_text()[-1000:]}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return proc
        except OSError:
            time.sleep(0.25)
    proc.kill()
    err_fh.close()
    raise RuntimeError(f"Pokemon Showdown failed to open port {port} after 90s: {err_log.read_text()[-1000:]}")


def make_opponent(kind: str, tb, server_cfg, concurrency: int):
    if kind == "random":
        return RandomPlayer(battle_format="gen1ou", team=tb, server_configuration=server_cfg, max_concurrent_battles=concurrency)
    if kind == "maxpower":
        return MaxBasePowerPlayer(battle_format="gen1ou", team=tb, server_configuration=server_cfg, max_concurrent_battles=concurrency)
    if kind == "simple":
        return SimpleHeuristicsPlayer(battle_format="gen1ou", team=tb, server_configuration=server_cfg, max_concurrent_battles=concurrency)
    if kind == "gen1_heuristic":
        return Gen1HeuristicsPlayer(battle_format="gen1ou", team=tb, server_configuration=server_cfg, max_concurrent_battles=concurrency)
    raise ValueError(f"Unknown opponent kind: {kind}")


async def run_matchup(args) -> Dict[str, Any]:
    tb1 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed)
    tb2 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed + 1000)

    if args.agent == "llm":
        api_key = os.environ.get(args.api_key_env, "EMPTY")
        p1 = OpenAILLMPlayer(
            model=args.model,
            base_url=args.base_url,
            api_key=api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            battle_format="gen1ou",
            team=tb1,
            server_configuration=LocalhostServerConfiguration,
            max_concurrent_battles=args.concurrency,
            save_replays=args.replay_dir if args.replay_dir else False,
        )
    else:
        p1 = make_opponent(args.agent, tb1, LocalhostServerConfiguration, args.concurrency)

    if args.opponent == "llm":
        opp_key = os.environ.get(args.opp_api_key_env, "EMPTY")
        p2 = OpenAILLMPlayer(
            model=args.opp_model,
            base_url=args.opp_base_url,
            api_key=opp_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            battle_format="gen1ou",
            team=tb2,
            server_configuration=LocalhostServerConfiguration,
            max_concurrent_battles=args.concurrency,
        )
    else:
        p2 = make_opponent(args.opponent, tb2, LocalhostServerConfiguration, args.concurrency)

    t0 = time.time()
    await p1.battle_against(p2, n_battles=args.n_battles)
    dt = time.time() - t0

    turns = [b.turn for b in p1.battles.values()]
    res: Dict[str, Any] = {
        "agent": args.model if args.agent == "llm" else args.agent,
        "opponent": args.opp_model if args.opponent == "llm" else args.opponent,
        "n_battles": args.n_battles,
        "wins": p1.n_won_battles,
        "losses": p1.n_lost_battles,
        "ties": p1.n_tied_battles,
        "win_rate": round(p1.win_rate, 4),
        "win_rate_ci95": wilson_ci(p1.n_won_battles, args.n_battles),
        "avg_turns": round(sum(turns) / max(1, len(turns)), 2),
        "wall_seconds": round(dt, 2),
        "seed": args.seed,
    }
    if isinstance(p1, OpenAILLMPlayer):
        res["agent_llm_metrics"] = p1.summary_metrics()
    if isinstance(p2, OpenAILLMPlayer):
        res["opponent_llm_metrics"] = p2.summary_metrics()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="gen1_heuristic", choices=["llm", "random", "maxpower", "simple", "gen1_heuristic"])
    parser.add_argument("--model", default="")
    parser.add_argument("--base_url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--api_key_env", default="OPENROUTER_API_KEY")
    parser.add_argument("--opponent", default="simple", choices=["llm", "random", "maxpower", "simple", "gen1_heuristic"])
    parser.add_argument("--opp_model", default="")
    parser.add_argument("--opp_base_url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--opp_api_key_env", default="OPENROUTER_API_KEY")
    parser.add_argument("--n_battles", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--team_dir", default="data/teams/gen1ou")
    parser.add_argument("--replay_dir", default="")
    parser.add_argument("--out_json", default="")
    args = parser.parse_args()

    if args.replay_dir:
        Path(args.replay_dir).mkdir(parents=True, exist_ok=True)

    proc = start_local_showdown(8000)
    try:
        res = asyncio.run(run_matchup(args))
        print(json.dumps(res, indent=2))
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(res, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
