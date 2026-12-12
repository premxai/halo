"""Play ranked Gen 1 OU ladder matches on the official PokéAgent Challenge live Showdown server.

Connects our Halo-trained Ministral-3-8B (running locally on GPU via DynamicBatchHFEngine)
to `wss://battling.pokeagentchallenge.com/showdown/websocket` and logs official Elo/GXE +
saved battle replays for third-party verification.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

from poke_env import AccountConfiguration, ServerConfiguration

from poke_gen1.batched_hf_arena import AsyncHFPlayer, DynamicBatchHFEngine
from poke_gen1.eval_arena import DeterministicFolderTeambuilder

POKEAGENT_SERVER = ServerConfiguration(
    "wss://battling.pokeagentchallenge.com/showdown/websocket",
    "https://battling.pokeagentchallenge.com/action.php?",
)


async def run_ladder(args):
    engine = DynamicBatchHFEngine(
        args.checkpoint,
        device="cuda:0",
        max_new_tokens=160,
        max_batch_size=8,
    )
    tb = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed)

    player = AsyncHFPlayer(
        engine=engine,
        temperature=0.0,
        account_configuration=AccountConfiguration(args.username, args.password or None),
        battle_format="gen1ou",
        team=tb,
        server_configuration=POKEAGENT_SERVER,
        max_concurrent_battles=args.concurrency,
        save_replays=args.replay_dir,
    )
    try:
        print(f"Connecting {args.username} to PokéAgent Challenge Gen 1 OU ladder for {args.n_battles} games...")
        await player.ladder(args.n_battles)
        wins = player.n_won_battles
        losses = player.n_lost_battles
        ties = player.n_tied_battles
        total = max(1, player.n_finished_battles)
        summary = {
            "username": args.username,
            "server": "wss://battling.pokeagentchallenge.com/showdown/websocket",
            "format": "gen1ou",
            "n_finished": player.n_finished_battles,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "win_rate": round(wins / total, 4),
            "total_turns": player.total_turns,
            "strict_legal_rate": round(player.strict_legal_turns / max(1, player.total_turns), 4),
            "parsed_legal_rate": round(player.parsed_legal_turns / max(1, player.total_turns), 4),
            "fallback_rate": round(player.fallback_turns / max(1, player.total_turns), 4),
        }
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(summary, indent=2))
        print("LIVE_POKEAGENT_LADDER:", json.dumps(summary, indent=2))
    finally:
        engine.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--username", default="HaloMinistral8B")
    p.add_argument("--password", default="")
    p.add_argument("--team_dir", default="/vol/data/teams/gen1ou")
    p.add_argument("--n_battles", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--replay_dir", default="/vol/results/replays_pokeagent_live")
    p.add_argument("--out_json", default="/vol/results/pokeagent_live_ladder.json")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    asyncio.run(run_ladder(args))


if __name__ == "__main__":
    main()
