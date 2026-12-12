"""OpenAI-compatible LLM player and Gen 1 OU heuristic baselines for poke-env."""
from __future__ import annotations

import glob
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI
from poke_env.battle import AbstractBattle
from poke_env.player import Player, SimpleHeuristicsPlayer
from poke_env.teambuilder import Teambuilder

from poke_gen1.state_serializer import (
    SYSTEM_PROMPT,
    battle_to_universal_dict,
    clean_id,
    parse_action,
    render_state_from_universal_dict,
    type_effectiveness,
)


class DeterministicFolderTeambuilder(Teambuilder):
    """Loads competitive Gen 1 OU teams deterministically by seed."""

    def __init__(self, team_dir: str = "data/teams/gen1ou", seed: int = 42):
        paths = sorted(glob.glob(os.path.join(team_dir, "*.gen1ou_team")))
        assert paths, f"No .gen1ou_team files in {team_dir}"
        self.teams = [self.join_team(self.parse_showdown_team(Path(p).read_text())) for p in paths]
        self.rng = random.Random(seed)

    def yield_team(self) -> str:
        return self.rng.choice(self.teams)


class OpenAILLMPlayer(Player):
    """poke-env player backed by any OpenAI-compatible chat endpoint (OpenRouter, Nebius, vLLM)."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        temperature: float = 0.0,
        max_tokens: int = 220,
        timeout: float = 45.0,
        extra_headers: Optional[Dict[str, str]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, default_headers=extra_headers or {})
        self.turn_history: Dict[str, List[str]] = {}
        self.total_turns = 0
        self.strict_legal_turns = 0
        self.parsed_legal_turns = 0
        self.fallback_turns = 0
        self.api_errors = 0
        self.latencies: List[float] = []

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
        # Handle single forced option immediately without burning tokens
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
        t0 = time.time()
        reply = ""
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": rendered.prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            reply = (resp.choices[0].message.content or "").strip()
        except Exception:
            self.api_errors += 1
        self.latencies.append(time.time() - t0)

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

    def summary_metrics(self) -> Dict[str, Any]:
        n = max(1, self.total_turns)
        return {
            "model": self.model,
            "total_turns": self.total_turns,
            "strict_legal_rate": round(self.strict_legal_turns / n, 4),
            "parsed_legal_rate": round(self.parsed_legal_turns / n, 4),
            "fallback_rate": round(self.fallback_turns / n, 4),
            "api_errors": self.api_errors,
            "avg_turn_latency_s": round(sum(self.latencies) / max(1, len(self.latencies)), 3),
        }


class Gen1HeuristicsPlayer(SimpleHeuristicsPlayer):
    """Slightly upgraded Gen 1 heuristic opponent respecting Sleep Clause & Gen 1 chart."""

    def choose_move(self, battle: AbstractBattle):
        opp = battle.opponent_active_pokemon
        me = battle.active_pokemon
        if opp is None or me is None or battle.force_switch:
            return super().choose_move(battle)

        opp_asleep = any(p.status and p.status.name == "SLP" for p in battle.opponent_team.values())
        opp_types = [t.name.lower() for t in (opp.types or []) if t is not None]

        # Score available moves using Gen 1 effectiveness + STAB + sleep/recovery awareness
        best_move = None
        best_score = -1e9
        my_types = {t.name.lower() for t in (me.types or []) if t is not None}
        for m in battle.available_moves:
            mid = clean_id(m.id)
            if mid in ("sleeppowder", "hypnosis", "sing", "lovelykiss", "spore"):
                score = -50.0 if (opp_asleep or opp.status is not None) else 130.0
            elif mid in ("recover", "softboiled", "rest"):
                score = 125.0 if me.current_hp_fraction < 0.45 else -20.0
            elif mid == "thunderwave":
                score = -40.0 if (opp.status is not None or "ground" in opp_types) else 95.0
            elif m.base_power and m.base_power > 0:
                mtype = m.type.name.lower() if m.type else "normal"
                eff = type_effectiveness(mtype, opp_types)
                stab = 1.5 if mtype in my_types else 1.0
                score = m.base_power * eff * stab * (m.accuracy or 1.0)
                if mid in ("explosion", "selfdestruct") and me.current_hp_fraction > 0.35:
                    score *= 0.25
            else:
                score = 20.0
            if score > best_score:
                best_score = score
                best_move = m

        if best_move is not None and best_score >= 45.0:
            return self.create_order(best_move)
        return super().choose_move(battle)
