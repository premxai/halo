"""Custom Halo AsyncEnvironmentBase for multi-turn Gen 1 OU Pokemon Showdown RL.

Registers `pokemon_gen1ou` with Halo's environment registry so
`scripts/training/grpo/environmental.py` can run Async GRPO with Ray actors
against a local Pokemon Showdown server (localhost:8000) and progressive
opponents (random -> maxpower -> simple -> gen1_heuristic).
"""
from __future__ import annotations

import asyncio
import queue
import random
import threading
from typing import Any, Dict, List, Optional

from poke_env.battle import AbstractBattle
from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.ps_client import AccountConfiguration, LocalhostServerConfiguration

from poke_gen1.llm_player import DeterministicFolderTeambuilder, Gen1HeuristicsPlayer
from poke_gen1.state_serializer import (
    SYSTEM_PROMPT,
    battle_to_universal_dict,
    clean_id,
    parse_action,
    render_state_from_universal_dict,
)

try:
    from halo.environments.environment_base import AsyncEnvironmentBase
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import StepOutcome
    from halo.environments.registry import register_environment
    HAS_HALO = True
except ImportError:  # Allows standalone CPU unit testing without Halo's full torch stack
    HAS_HALO = False
    AsyncEnvironmentBase = object  # type: ignore


class HaloBridgePlayer(Player):
    """Bridges poke-env's async choose_move callback with step()-driven RL episodes."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.obs_queue: queue.Queue = queue.Queue()
        self.act_queue: queue.Queue = queue.Queue()
        self.turn_history: List[str] = []
        self.last_battle: Optional[AbstractBattle] = None
        self.legal_turns = 0
        self.strict_turns = 0
        self.total_turns = 0
        self._closed = False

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
        self.last_battle = battle
        if self._closed:
            return self.choose_random_move(battle)
        if len(battle.available_moves) + len(battle.available_switches) <= 1:
            if battle.available_moves:
                return self.create_order(battle.available_moves[0])
            if battle.available_switches:
                return self.create_order(battle.available_switches[0])
            return self.choose_random_move(battle)

        state_dict, seen_opp = battle_to_universal_dict(battle)
        rendered = render_state_from_universal_dict(
            state_dict,
            turn_idx=battle.turn,
            seen_opp_history=seen_opp,
            last_turns_summary=self.turn_history,
        )
        self.obs_queue.put(("turn", rendered, state_dict))

        try:
            raw_reply = self.act_queue.get(timeout=180.0)
        except queue.Empty:
            return self.choose_random_move(battle)

        if raw_reply is None:
            return self.choose_random_move(battle)

        self.total_turns += 1
        matched, is_strict = parse_action(raw_reply, rendered.legal_actions)
        if matched is not None:
            order = self._action_str_to_order(battle, matched)
            if order is not None:
                self.legal_turns += 1
                if is_strict:
                    self.strict_turns += 1
                self.turn_history.append(f"T{battle.turn}: {clean_id(battle.active_pokemon.species)}->{matched}")
                return order

        return self.choose_random_move(battle)


class _BattleSession:
    """Runs one poke-env Gen 1 OU battle in a background asyncio thread."""

    def __init__(self, opponent_kind: str, team_dir: str, seed: int):
        self.opponent_kind = opponent_kind
        self.team_dir = team_dir
        self.seed = seed
        self.player: Optional[HaloBridgePlayer] = None
        self.done_event = threading.Event()
        self.error: Optional[BaseException] = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        async def _main():
            uid = f"{random.randint(100000, 999999)}"
            tb1 = DeterministicFolderTeambuilder(self.team_dir, seed=self.seed)
            tb2 = DeterministicFolderTeambuilder(self.team_dir, seed=self.seed + 777)
            self.player = HaloBridgePlayer(
                account_configuration=AccountConfiguration(f"ag{uid}", None),
                battle_format="gen1ou",
                team=tb1,
                server_configuration=LocalhostServerConfiguration,
                max_concurrent_battles=1,
            )
            opp_acct = AccountConfiguration(f"op{uid}", None)
            if self.opponent_kind == "random":
                opp = RandomPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=LocalhostServerConfiguration, max_concurrent_battles=1)
            elif self.opponent_kind == "maxpower":
                opp = MaxBasePowerPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=LocalhostServerConfiguration, max_concurrent_battles=1)
            elif self.opponent_kind == "gen1_heuristic":
                opp = Gen1HeuristicsPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=LocalhostServerConfiguration, max_concurrent_battles=1)
            else:
                opp = SimpleHeuristicsPlayer(account_configuration=opp_acct, battle_format="gen1ou", team=tb2, server_configuration=LocalhostServerConfiguration, max_concurrent_battles=1)

            await self.player.battle_against(opp, n_battles=1)
            self.player.obs_queue.put(("done", None, None))

        try:
            asyncio.run(_main())
        except BaseException as exc:
            self.error = exc
            if self.player is not None:
                self.player.obs_queue.put(("error", str(exc), None))
        finally:
            self.done_event.set()

    def next_event(self, timeout: float = 60.0):
        # Wait until player object is constructed
        import time
        t0 = time.time()
        while self.player is None and not self.done_event.is_set():
            if time.time() - t0 > timeout:
                return ("error", "Timed out waiting for battle init", None)
            time.sleep(0.02)
        if self.player is None:
            return ("error", str(self.error or "Battle failed before init"), None)
        try:
            return self.player.obs_queue.get(timeout=timeout)
        except queue.Empty:
            return ("error", "Timed out waiting for Showdown turn", None)

    def send_action(self, action_text: str):
        if self.player is not None:
            self.player.act_queue.put(action_text)

    def close(self):
        if self.player is not None:
            self.player._closed = True
            self.player.act_queue.put(None)
        self.thread.join(timeout=3.0)


def compute_shaped_outcome(battle: Optional[AbstractBattle], legal_rate: float) -> Dict[str, float]:
    """Metamon-inspired shaped outcome in [0, 1] plus win objective."""
    if battle is None:
        return {"objective": 0.0, "hp_shaping": 0.0, "legal_shaping": 0.0}
    won = 1.0 if battle.won else 0.0
    my_hp = sum(max(0.0, float(p.current_hp_fraction or 0.0)) for p in battle.team.values()) / 6.0
    opp_fainted = sum(1 for p in battle.opponent_team.values() if p.fainted)
    opp_alive_hp = sum(max(0.0, float(p.current_hp_fraction or 0.0)) for p in battle.opponent_team.values() if not p.fainted)
    opp_unseen = max(0, 6 - len(battle.opponent_team))
    opp_hp = (opp_alive_hp + opp_unseen) / 6.0
    # Margin in [-1, 1] -> scaled to small shaping bonus [0, 0.2]
    hp_shaping = 0.2 * max(0.0, min(1.0, 0.5 + 0.5 * (my_hp - opp_hp)))
    legal_shaping = 0.1 * max(0.0, min(1.0, legal_rate))
    return {"objective": won, "hp_shaping": round(hp_shaping, 4), "legal_shaping": round(legal_shaping, 4)}


if HAS_HALO:
    class PokemonGen1OUEnvironment(AsyncEnvironmentBase):
        """Halo multi-turn Async GRPO environment for Gen 1 OU Pokemon Showdown."""

        DEFAULT_MAX_TURNS = 60
        requires_answer = False
        SHAPING_COMPONENTS = ("hp_shaping", "legal_shaping")
        LENGTH_CUTOFF_NUDGE = "Keep reasoning to 1 sentence and output \\boxed{move: ...} or \\boxed{switch: ...}."
        EMPTY_TURN_NUDGE = "Output one legal action inside \\boxed{...} from LEGAL ACTIONS."

        def __init__(
            self,
            opponent_pool: Optional[List[str]] = None,
            team_dir: str = "data/teams/gen1ou",
            **kwargs,
        ):
            super().__init__(**kwargs)
            self.opponent_pool = opponent_pool or ["simple", "gen1_heuristic"]
            self.team_dir = team_dir
            self._sessions: Dict[str, _BattleSession] = {}

        async def _reset_single_async(self, prompt: Any, context: Optional[Dict[str, Any]] = None):
            ctx = context or {}
            opp_kind = ctx.get("opponent") or random.choice(self.opponent_pool)
            seed = int(ctx.get("seed", random.randint(1, 10_000_000)))
            sess = _BattleSession(opponent_kind=opp_kind, team_dir=self.team_dir, seed=seed)
            kind, payload, _ = await asyncio.to_thread(sess.next_event, 60.0)
            if kind != "turn":
                sess.close()
                raise RuntimeError(f"Pokemon Showdown reset failed: {kind} {payload}")
            traj = self._init_trajectory(
                payload.prompt,
                context,
                system_prompt=SYSTEM_PROMPT,
                extra_info={"opponent": opp_kind, "slices": {"opponent": opp_kind}},
            )
            self._sessions[traj.episode_id] = sess
            return traj

        async def _step_single_async(self, trajectory, action: str, context: Optional[Dict[str, Any]] = None):
            sess = self._sessions[trajectory.episode_id]
            sess.send_action(action)
            kind, payload, _ = await asyncio.to_thread(sess.next_event, 60.0)
            if kind == "turn":
                trajectory.add_user_message(payload.prompt)
                return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})
            done = True
            trajectory.info["completed"] = (kind == "done")
            return StepOutcome(trajectory=trajectory, reward=0.0, done=done, truncated=(kind != "done"), info={})

        def _grade_episode(self, trajectory, context: Optional[Dict[str, Any]] = None):
            sess = self._sessions.get(trajectory.episode_id)
            battle = sess.player.last_battle if (sess and sess.player) else None
            total = max(1, sess.player.total_turns) if (sess and sess.player) else 1
            legal_rate = (sess.player.legal_turns / total) if (sess and sess.player) else 0.0
            scores = compute_shaped_outcome(battle, legal_rate)
            return EpisodeGrade(
                objective=scores["objective"],
                shaping={"hp_shaping": scores["hp_shaping"], "legal_shaping": scores["legal_shaping"]},
            )

        def _release_episode(self, episode_id: str):
            sess = self._sessions.pop(episode_id, None)
            if sess is not None:
                sess.close()

    def register_pokemon_env():
        register_environment("pokemon_gen1ou", lambda env_cfg: PokemonGen1OUEnvironment(**env_cfg))
