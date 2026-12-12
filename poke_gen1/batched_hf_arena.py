"""High-throughput async micro-batched H100 Showdown arena & Stage 3 Battle Self-Play GRPO builder.

Uses poke-env's native `async def choose_move` + a dedicated dynamic GPU micro-batcher thread
(up to 16 concurrent battles packed into one H100 forward pass -> ~10x faster live battles and
zero websocket keepalive timeouts, even against OpenRouter frontier models!).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import random
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from openai import AsyncOpenAI
from poke_env.battle import AbstractBattle
from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.ps_client import AccountConfiguration
from poke_env.ps_client.server_configuration import ServerConfiguration
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoTokenizer

from poke_gen1.eval_arena import wilson_ci
from poke_gen1.llm_player import DeterministicFolderTeambuilder, Gen1HeuristicsPlayer
from poke_gen1.state_serializer import (
    SYSTEM_PROMPT,
    battle_to_universal_dict,
    clean_id,
    parse_action,
    render_state_from_universal_dict,
)


class DynamicBatchHFEngine:
    """Packs concurrent async battle turns into batched H100 model.generate() calls."""

    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda:0",
        max_batch_size: int = 16,
        max_wait_s: float = 0.03,
        max_new_tokens: int = 140,
        temperature: float = 0.0,
    ):
        self.tok = AutoTokenizer.from_pretrained(checkpoint)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device).eval()
        self.model.generation_config.max_length = None
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_s
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._q: "queue.Queue[Optional[Tuple[List[Dict[str, str]], float, asyncio.AbstractEventLoop, asyncio.Future]]]" = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @torch.inference_mode()
    def generate_sync_batch(
        self,
        msg_lists: List[List[Dict[str, str]]],
        temperature: float = 0.0,
        max_new_tokens: Optional[int] = None,
        num_return_sequences: int = 1,
    ) -> List[List[str]]:
        texts = [
            self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in msg_lists
        ]
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(self.model.device)
        in_len = enc["input_ids"].shape[1]
        kw: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens or self.max_new_tokens,
            "pad_token_id": self.tok.pad_token_id,
            "eos_token_id": self.tok.eos_token_id,
            "num_return_sequences": num_return_sequences,
        }
        if temperature > 0.0:
            kw.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
        else:
            kw["do_sample"] = False
        out_ids = self.model.generate(**enc, **kw)
        dec = self.tok.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
        return [
            [s.strip() for s in dec[i * num_return_sequences : (i + 1) * num_return_sequences]]
            for i in range(len(msg_lists))
        ]

    def _worker(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            batch = [item]
            t_dead = time.monotonic() + self.max_wait_s
            while len(batch) < self.max_batch_size:
                rem = t_dead - time.monotonic()
                if rem <= 0:
                    break
                try:
                    nxt = self._q.get(timeout=rem)
                    if nxt is None:
                        break
                    batch.append(nxt)
                except queue.Empty:
                    break
            # Group by temperature (usually identical)
            temp = batch[0][1]
            try:
                outs = self.generate_sync_batch([b[0] for b in batch], temperature=temp)
                for (_, _, loop, fut), gen in zip(batch, outs):
                    if not fut.done():
                        loop.call_soon_threadsafe(fut.set_result, gen[0])
            except Exception as e:
                for (_, _, loop, fut) in batch:
                    if not fut.done():
                        loop.call_soon_threadsafe(fut.set_exception, e)

    async def generate(self, msgs: List[Dict[str, str]], temperature: Optional[float] = None) -> str:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._q.put((msgs, self.temperature if temperature is None else temperature, loop, fut))
        return await fut

    def close(self):
        self._q.put(None)
        self._thread.join(timeout=5)


class AsyncHFPlayer(Player):
    """Async poke-env player backed by DynamicBatchHFEngine, optionally recording trajectories."""

    def __init__(
        self,
        engine: DynamicBatchHFEngine,
        temperature: float = 0.0,
        record_trajectories: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.engine = engine
        self.temperature = temperature
        self.record_trajectories = record_trajectories
        self.turn_history: Dict[str, List[str]] = {}
        self.trajectories: Dict[str, List[Dict[str, Any]]] = {}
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

    async def choose_move(self, battle: AbstractBattle):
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
        consec_sw = 0
        for h in reversed(hist[-6:]):
            if "->switch:" in h:
                consec_sw += 1
            else:
                break
        prompt_text = rendered.prompt
        if consec_sw >= 4 and battle.available_moves:
            prompt_text += "\nNote: Avoid repeated switching; prefer attacking or applying status now."
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text},
        ]
        reply = await self.engine.generate(msgs, temperature=self.temperature)
        matched, is_strict = parse_action(reply, rendered.legal_actions)
        if matched is not None and consec_sw >= 6 and matched.startswith("switch:") and battle.available_moves:
            move_opts = [a for a in rendered.legal_actions if a.startswith("move:")]
            if move_opts:
                matched = move_opts[0]
        if matched is not None:
            order = self._action_str_to_order(battle, matched)
            if order is not None:
                self.parsed_legal_turns += 1
                if is_strict:
                    self.strict_legal_turns += 1
                hist.append(f"T{battle.turn}: {clean_id(battle.active_pokemon.species)}->{matched}")
                if self.record_trajectories:
                    self.trajectories.setdefault(battle.battle_tag, []).append({
                        "prompt": msgs,
                        "completion": reply,
                        "action": matched,
                        "is_strict": is_strict,
                        "legal_actions": rendered.legal_actions,
                        "turn": battle.turn,
                    })
                return order

        self.fallback_turns += 1
        return self.choose_random_move(battle)


class AsyncOpenAIPlayer(Player):
    """Non-blocking AsyncOpenAI poke-env player (zero websocket keepalive stalls vs frontier LLMs!)."""

    def __init__(self, model: str, base_url: str, api_key: str, temperature: float = 0.0, max_tokens: int = 200, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.turn_history: Dict[str, List[str]] = {}
        self.api_errors = 0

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

    async def choose_move(self, battle: AbstractBattle):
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
        reply = ""
        for attempt in range(5):
            try:
                resp = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": rendered.prompt},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                reply = (resp.choices[0].message.content or "").strip()
                break
            except Exception:
                self.api_errors += 1
                await asyncio.sleep(min(15.0, 1.5 * (2 ** attempt)))

        matched, _ = parse_action(reply, rendered.legal_actions)
        if matched is not None:
            order = self._action_str_to_order(battle, matched)
            if order is not None:
                hist.append(f"T{battle.turn}: {clean_id(battle.active_pokemon.species)}->{matched}")
                return order
        return self.choose_random_move(battle)


def _hp_margin(battle: AbstractBattle) -> float:
    my_hp = sum(max(0.0, float(p.current_hp_fraction or 0.0)) for p in battle.team.values()) / 6.0
    opp_alive = sum(max(0.0, float(p.current_hp_fraction or 0.0)) for p in battle.opponent_team.values() if not p.fainted)
    opp_unseen = max(0, 6 - len(battle.opponent_team))
    return my_hp - (opp_alive + opp_unseen) / 6.0


async def run_live_eval(engine: DynamicBatchHFEngine, args) -> Dict[str, Any]:
    uid = random.randint(1000, 9999)
    srv = ServerConfiguration(f"ws://127.0.0.1:{args.port}/showdown/websocket", "https://play.pokemonshowdown.com/action.php?")
    tb1 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed)
    tb2 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed + 1000)
    conc = args.concurrency if args.opponent != "llm" else min(args.concurrency, 4)

    p1 = AsyncHFPlayer(
        engine=engine,
        temperature=args.temperature,
        account_configuration=AccountConfiguration(f"ahf{uid}r{args.rank}", None),
        battle_format="gen1ou",
        team=tb1,
        server_configuration=srv,
        max_concurrent_battles=conc,
        save_replays=args.replay_dir if args.replay_dir else False,
    )
    opp_acct = AccountConfiguration(f"aop{uid}r{args.rank}", None)
    if args.opponent == "simple":
        p2 = SimpleHeuristicsPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=conc)
    elif args.opponent == "gen1_heuristic":
        p2 = Gen1HeuristicsPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=conc)
    elif args.opponent == "max_power":
        p2 = MaxBasePowerPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=conc)
    elif args.opponent == "random":
        p2 = RandomPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=conc)
    elif args.opponent == "llm":
        p2 = AsyncOpenAIPlayer(
            model=args.opp_model,
            base_url=args.opp_base_url,
            api_key=os.environ.get(args.opp_api_key_env, "EMPTY").strip(),
            temperature=0.0,
            max_tokens=args.opp_max_tokens,
            account_configuration=opp_acct,
            battle_format="gen1ou",
            team=tb2,
            server_configuration=srv,
            max_concurrent_battles=conc,
        )
    else:
        raise ValueError(args.opponent)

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
    print("BATCHED_LIVE_EVAL:", json.dumps(res, indent=2), flush=True)
    return res


async def collect_battle_rollouts(engine: DynamicBatchHFEngine, args):
    """Play live Gen 1 OU battles vs mixed league (Simple, Gen1Heur, Self-Play) and emit contrastive DAPO groups."""
    srv = ServerConfiguration(f"ws://127.0.0.1:{args.port}/showdown/websocket", "https://play.pokemonshowdown.com/action.php?")
    opponents = ["simple", "gen1_heuristic", "self_play"]
    per_opp = max(2, args.n_live // len(opponents))
    all_turns: List[Dict[str, Any]] = []

    for idx, opp_kind in enumerate(opponents):
        uid = random.randint(1000, 9999)
        tb1 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed + args.rank * 300 + idx * 97)
        tb2 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed + args.rank * 300 + idx * 97 + 500)
        p1 = AsyncHFPlayer(
            engine=engine,
            temperature=0.80,
            record_trajectories=True,
            account_configuration=AccountConfiguration(f"bp1{uid}r{args.rank}", None),
            battle_format="gen1ou",
            team=tb1,
            server_configuration=srv,
            max_concurrent_battles=args.concurrency,
        )
        if opp_kind == "simple":
            p2 = SimpleHeuristicsPlayer(account_configuration=AccountConfiguration(f"bo1{uid}r{args.rank}", None), battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=args.concurrency)
        elif opp_kind == "gen1_heuristic":
            p2 = Gen1HeuristicsPlayer(account_configuration=AccountConfiguration(f"bo2{uid}r{args.rank}", None), battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=args.concurrency)
        else:
            p2 = AsyncHFPlayer(
                engine=engine,
                temperature=0.80,
                record_trajectories=True,
                account_configuration=AccountConfiguration(f"bp2{uid}r{args.rank}", None),
                battle_format="gen1ou",
                team=tb2,
                server_configuration=srv,
                max_concurrent_battles=args.concurrency,
            )

        t0 = time.time()
        await p1.battle_against(p2, n_battles=per_opp)
        print(f"[r{args.rank}] {per_opp} battles vs {opp_kind} in {time.time()-t0:.1f}s | wr={p1.win_rate:.3f}", flush=True)

        players = [p1, p2] if isinstance(p2, AsyncHFPlayer) else [p1]
        for pl in players:
            for tag, b in pl.battles.items():
                won = 1.0 if b.won else 0.0
                margin = _hp_margin(b)
                for tr in pl.trajectories.get(tag, []):
                    all_turns.append({**tr, "won": won, "margin": margin, "opponent": opp_kind})

    rng = random.Random(args.seed + args.rank)
    wins = [t for t in all_turns if t["won"] > 0.5]
    losses = [t for t in all_turns if t["won"] < 0.5]
    rng.shuffle(wins)
    rng.shuffle(losses)
    # 75% from winning battles (reinforce battle-winning decisions), 25% from losing battles (suppress losing blunders)
    n_win = min(len(wins), int(args.max_groups * 0.75))
    n_loss = min(len(losses), args.max_groups - n_win)
    pool = wins[:n_win] + losses[:n_loss]
    rng.shuffle(pool)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    bs = 8
    with open(out_path, "w") as fout:
        for i in tqdm(range(0, len(pool), bs), desc=f"BattleGroups r{args.rank}"):
            batch = pool[i : i + bs]
            alt_batches = engine.generate_sync_batch(
                [x["prompt"] for x in batch],
                temperature=0.95,
                max_new_tokens=140,
                num_return_sequences=args.group_size - 1,
            )
            for t, alts in zip(batch, alt_batches):
                comps = [t["completion"]] + alts
                rewards: List[float] = []
                win_r = 0.85 + 0.15 * max(0.0, min(1.0, 0.5 + 0.5 * t["margin"])) if t["won"] > 0.5 else 0.08
                for idx, txt in enumerate(comps):
                    matched, is_strict = parse_action(txt, t["legal_actions"])
                    has_think = ("<think>" in txt) and ("</think>" in txt)
                    if matched is None:
                        rewards.append(0.0)
                    elif idx == 0 or matched == t["action"]:
                        r = win_r if (is_strict and has_think) else win_r * 0.75
                        rewards.append(round(r, 4))
                    else:
                        alt_r = 0.30 if t["won"] > 0.5 else 0.55
                        if not (is_strict and has_think):
                            alt_r *= 0.7
                        rewards.append(round(alt_r, 4))
                if max(rewards) - min(rewards) < 0.05:
                    continue
                fout.write(json.dumps({
                    "prompt": t["prompt"],
                    "completions": [[{"role": "assistant", "content": c}] for c in comps],
                    "rewards": rewards,
                }) + "\n")
                kept += 1
            fout.flush()
    print(f"[r{args.rank}] Built {kept} battle-outcome GRPO groups from {len(all_turns)} live turns -> {out_path}", flush=True)


async def harvest_restem_winning_turns(engine: DynamicBatchHFEngine, args):
    """Positive-Only ReST-EM: play live Gen 1 OU battles and harvest ONLY clean, strictly formatted turns from decisive WINS."""
    srv = ServerConfiguration(f"ws://127.0.0.1:{args.port}/showdown/websocket", "https://play.pokemonshowdown.com/action.php?")
    # Heavy focus on Gen1Heuristics + SimpleHeuristics + Self-Play so winning trajectories master hard matchups!
    schedule = [("gen1_heuristic", int(args.n_live * 0.45)), ("simple", int(args.n_live * 0.35)), ("self_play", args.n_live - int(args.n_live * 0.80))]
    kept_rows: List[Dict[str, Any]] = []
    wins_total = 0
    battles_total = 0

    for idx, (opp_kind, n_b) in enumerate(schedule):
        if n_b <= 0:
            continue
        uid = random.randint(1000, 9999)
        tb1 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed + args.rank * 300 + idx * 97)
        tb2 = DeterministicFolderTeambuilder(args.team_dir, seed=args.seed + args.rank * 300 + idx * 97 + 500)
        p1 = AsyncHFPlayer(
            engine=engine,
            temperature=0.65,
            record_trajectories=True,
            account_configuration=AccountConfiguration(f"rs1{uid}r{args.rank}", None),
            battle_format="gen1ou",
            team=tb1,
            server_configuration=srv,
            max_concurrent_battles=args.concurrency,
        )
        if opp_kind == "simple":
            p2 = SimpleHeuristicsPlayer(account_configuration=AccountConfiguration(f"ro1{uid}r{args.rank}", None), battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=args.concurrency)
        elif opp_kind == "gen1_heuristic":
            p2 = Gen1HeuristicsPlayer(account_configuration=AccountConfiguration(f"ro2{uid}r{args.rank}", None), battle_format="gen1ou", team=tb2, server_configuration=srv, max_concurrent_battles=args.concurrency)
        else:
            p2 = AsyncHFPlayer(
                engine=engine,
                temperature=0.65,
                record_trajectories=True,
                account_configuration=AccountConfiguration(f"rs2{uid}r{args.rank}", None),
                battle_format="gen1ou",
                team=tb2,
                server_configuration=srv,
                max_concurrent_battles=args.concurrency,
            )

        t0 = time.time()
        await p1.battle_against(p2, n_battles=n_b)
        print(f"[ReST-EM r{args.rank}] {n_b} battles vs {opp_kind} in {time.time()-t0:.1f}s | p1 wr={p1.win_rate:.3f}", flush=True)

        players = [p1, p2] if isinstance(p2, AsyncHFPlayer) else [p1]
        for pl in players:
            for tag, b in pl.battles.items():
                battles_total += 1
                if not b.won:
                    continue
                wins_total += 1
                margin = _hp_margin(b)
                # Keep decisive wins (HP margin >= 0.15) and skip ultra-long stall loops (>120 turns)
                if margin < 0.15 or b.turn > 120:
                    continue
                for tr in pl.trajectories.get(tag, []):
                    txt = tr["completion"]
                    if not tr["is_strict"] or "<think>" not in txt or "</think>" not in txt:
                        continue
                    kept_rows.append({
                        "messages": tr["prompt"] + [{"role": "assistant", "content": txt}],
                        "target_action": tr["action"],
                        "legal_actions": tr["legal_actions"],
                        "source": f"restem_{opp_kind}",
                        "hp_margin": round(margin, 4),
                    })

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fout:
        for r in kept_rows:
            fout.write(json.dumps(r) + "\n")
    print(f"[ReST-EM r{args.rank}] Harvested {len(kept_rows)} decisive winning turns ({wins_total}/{battles_total} wins) -> {out_path}", flush=True)


def run_offline_eval(engine: DynamicBatchHFEngine, args) -> Dict[str, Any]:
    rows = []
    with open(args.val_jsonl) as f:
        for line in f:
            rows.append(json.loads(line))
            if len(rows) >= args.n_offline:
                break
    results = []
    t0 = time.time()
    for i in tqdm(range(0, len(rows), 32), desc=f"OfflineVal {args.label}"):
        batch = rows[i : i + 32]
        outs = engine.generate_sync_batch([r["messages"][:2] for r in batch], temperature=0.0, max_new_tokens=160)
        for r, gen in zip(batch, outs):
            matched, is_strict = parse_action(gen[0], r["legal_actions"])
            results.append({
                "correct": matched == r["target_action"],
                "strict_legal": (matched is not None) and is_strict,
                "parsed_legal": matched is not None,
                "is_switch": r["target_action"].startswith("switch:"),
            })
    n = max(1, len(results))
    sw = [r for r in results if r["is_switch"]]
    mv = [r for r in results if not r["is_switch"]]
    summary = {
        "label": args.label,
        "n_samples": len(results),
        "top1_gm_acc": round(sum(r["correct"] for r in results) / n, 4),
        "move_acc": round(sum(r["correct"] for r in mv) / max(1, len(mv)), 4),
        "switch_acc": round(sum(r["correct"] for r in sw) / max(1, len(sw)), 4),
        "strict_format_rate": round(sum(r["strict_legal"] for r in results) / n, 4),
        "parsed_legal_rate": round(sum(r["parsed_legal"] for r in results) / n, 4),
        "wall_seconds": round(time.time() - t0, 2),
    }
    if args.offline_out_json:
        Path(args.offline_out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.offline_out_json).write_text(json.dumps(summary, indent=2))
    print("BATCHED_OFFLINE_EVAL:", json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["eval", "battle_rollouts", "restem_harvest"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--label", default="model")
    p.add_argument("--val_jsonl", default="/vol/data/processed/gen1ou_sft_val.jsonl")
    p.add_argument("--team_dir", default="/vol/data/teams/gen1ou")
    p.add_argument("--n_offline", type=int, default=0)
    p.add_argument("--n_live", type=int, default=40)
    p.add_argument("--opponent", default="simple")
    p.add_argument("--opp_model", default="")
    p.add_argument("--opp_base_url", default="https://openrouter.ai/api/v1")
    p.add_argument("--opp_api_key_env", default="OPENROUTER_API_KEY")
    p.add_argument("--opp_max_tokens", type=int, default=1024)
    p.add_argument("--replay_dir", default="")
    p.add_argument("--offline_out_json", default="")
    p.add_argument("--live_out_json", default="")
    p.add_argument("--out_jsonl", default="")
    p.add_argument("--max_groups", type=int, default=1200)
    p.add_argument("--group_size", type=int, default=6)
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = f"cuda:{args.rank % torch.cuda.device_count()}"
    engine = DynamicBatchHFEngine(args.checkpoint, device=device, max_batch_size=16, max_new_tokens=140, temperature=args.temperature)
    try:
        if args.mode == "eval":
            if args.n_offline > 0:
                run_offline_eval(engine, args)
            if args.n_live > 0:
                if args.replay_dir:
                    Path(args.replay_dir).mkdir(parents=True, exist_ok=True)
                asyncio.run(run_live_eval(engine, args))
        elif args.mode == "battle_rollouts":
            asyncio.run(collect_battle_rollouts(engine, args))
        elif args.mode == "restem_harvest":
            asyncio.run(harvest_restem_winning_turns(engine, args))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
