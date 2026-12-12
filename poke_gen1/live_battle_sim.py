"""Synchronous, authentic Gen 1 OU Pokemon Showdown battle engine wrapping
`node external/pokemon-showdown/pokemon-showdown simulate-battle`.

Provides a zero-WebSocket, turn-by-turn API for the live Modal + Lovable pixel-art
Pokemon Arena, producing exact `render_state_from_universal_dict` prompts for our
Halo-trained Ministral-3-8B champion.
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from poke_gen1.state_serializer import (
    FIXED_DAMAGE_MOVES,
    SYSTEM_PROMPT,
    clean_id,
    parse_action,
    render_state_from_universal_dict,
    type_effectiveness,
)

# Gen 1 OU canonical species types & move metadata for clean UI display + serializer enrichment
GEN1_SPECIES_TYPES: Dict[str, List[str]] = {
    "tauros": ["Normal"],
    "snorlax": ["Normal"],
    "chansey": ["Normal"],
    "exeggutor": ["Grass", "Psychic"],
    "starmie": ["Water", "Psychic"],
    "alakazam": ["Psychic"],
    "zapdos": ["Electric", "Flying"],
    "rhydon": ["Ground", "Rock"],
    "gengar": ["Ghost", "Poison"],
    "cloyster": ["Water", "Ice"],
    "jynx": ["Ice", "Psychic"],
    "lapras": ["Water", "Ice"],
    "slowbro": ["Water", "Psychic"],
    "jolteon": ["Electric"],
    "golem": ["Rock", "Ground"],
    "dragonite": ["Dragon", "Flying"],
    "victreebel": ["Grass", "Poison"],
    "persian": ["Normal"],
    "articuno": ["Ice", "Flying"],
    "moltres": ["Fire", "Flying"],
    "hypno": ["Psychic"],
    "raichu": ["Electric"],
    "dodrio": ["Normal", "Flying"],
    "kangaskhan": ["Normal"],
    "kingler": ["Water"],
    "poliwrath": ["Water", "Fighting"],
    "venusaur": ["Grass", "Poison"],
    "charizard": ["Fire", "Flying"],
    "blastoise": ["Water"],
    "sandslash": ["Ground"],
    "clefable": ["Normal"],
    "porygon": ["Normal"],
    "tentacruel": ["Water", "Poison"],
    "electabuzz": ["Electric"],
    "aerodactyl": ["Rock", "Flying"],
    "kabutops": ["Rock", "Water"],
    "omastar": ["Rock", "Water"],
    "haunter": ["Ghost", "Poison"],
    "kadabra": ["Psychic"],
    "dugtrio": ["Ground"],
    "nidoqueen": ["Poison", "Ground"],
    "nidoking": ["Poison", "Ground"],
    "gyarados": ["Water", "Flying"],
}

GEN1_MOVE_META: Dict[str, Tuple[str, int, str]] = {
    "bodyslam": ("Normal", 85, "Physical"),
    "hyperbeam": ("Normal", 150, "Physical"),
    "blizzard": ("Ice", 120, "Special"),
    "icebeam": ("Ice", 95, "Special"),
    "earthquake": ("Ground", 100, "Physical"),
    "psychic": ("Psychic", 90, "Special"),
    "thunderbolt": ("Electric", 95, "Special"),
    "thunder": ("Electric", 120, "Special"),
    "thunderwave": ("Electric", 0, "Status"),
    "sleeppowder": ("Grass", 0, "Status"),
    "stunspore": ("Grass", 0, "Status"),
    "lovelykiss": ("Normal", 0, "Status"),
    "hypnosis": ("Psychic", 0, "Status"),
    "sing": ("Normal", 0, "Status"),
    "softboiled": ("Normal", 0, "Status"),
    "recover": ("Normal", 0, "Status"),
    "rest": ("Psychic", 0, "Status"),
    "explosion": ("Normal", 170, "Physical"),
    "selfdestruct": ("Normal", 130, "Physical"),
    "surf": ("Water", 95, "Special"),
    "hydropump": ("Water", 120, "Special"),
    "clamp": ("Water", 35, "Special"),
    "drillpeck": ("Flying", 80, "Physical"),
    "rockslide": ("Rock", 75, "Physical"),
    "doubleedge": ("Normal", 100, "Physical"),
    "seismic-toss": ("Fighting", 0, "Physical"),
    "seismictoss": ("Fighting", 0, "Physical"),
    "nightshade": ("Ghost", 0, "Special"),
    "megadrain": ("Grass", 40, "Special"),
    "razorleaf": ("Grass", 55, "Special"),
    "amnesia": ("Psychic", 0, "Status"),
    "agility": ("Psychic", 0, "Status"),
    "swordsdance": ("Normal", 0, "Status"),
    "reflect": ("Psychic", 0, "Status"),
    "counter": ("Fighting", 0, "Physical"),
    "fireblast": ("Fire", 120, "Special"),
    "flamethrower": ("Fire", 95, "Special"),
    "firespin": ("Fire", 15, "Special"),
    "wrap": ("Normal", 15, "Physical"),
    "slash": ("Normal", 70, "Physical"),
    "bubblebeam": ("Water", 65, "Special"),
    "substitute": ("Normal", 0, "Status"),
    "toxic": ("Poison", 0, "Status"),
    "confuseray": ("Ghost", 0, "Status"),
    "pinmissile": ("Bug", 14, "Physical"),
    "doublekick": ("Fighting", 30, "Physical"),
    "submission": ("Fighting", 80, "Physical"),
    "stomp": ("Normal", 65, "Physical"),
    "megakick": ("Normal", 120, "Physical"),
    "mimic": ("Normal", 0, "Status"),
    "barrier": ("Psychic", 0, "Status"),
    "bind": ("Normal", 15, "Physical"),
    "crabhammer": ("Water", 90, "Special"),
    "acidarmor": ("Poison", 0, "Status"),
    "skyattack": ("Flying", 140, "Physical"),
    "triattack": ("Normal", 80, "Physical"),
}


def pack_showdown_team(raw_txt: str) -> str:
    """Convert standard Pokepaste .txt team file into Pokemon Showdown's single-line packed format."""
    mons = []
    cur_species = ""
    cur_moves: List[str] = []
    for line in raw_txt.splitlines():
        s = line.strip()
        if not s:
            if cur_species:
                mons.append(f"{cur_species}|||None|{','.join(cur_moves)}||||||100|")
                cur_species, cur_moves = "", []
            continue
        if s.startswith("- "):
            cur_moves.append(clean_id(s[2:].strip()))
        elif ":" not in s and not s.startswith("Ability") and not s.startswith("EVs") and not s.startswith("IVs"):
            if not cur_species:
                # Strip optional gender / nickname / item
                sp = s.split("@")[0].strip()
                if "(" in sp and ")" in sp:
                    sp = sp.split("(")[1].split(")")[0].strip()
                cur_species = sp
    if cur_species:
        mons.append(f"{cur_species}|||None|{','.join(cur_moves)}||||||100|")
    return "]".join(mons)


def _parse_condition(cond: str) -> Tuple[float, str, int, int]:
    """Parse Showdown condition string like '245/353 par' or '0 fnt'."""
    if not cond or "fnt" in cond:
        return 0.0, "fnt", 0, 100
    parts = cond.strip().split()
    hp_part = parts[0]
    status = parts[1] if len(parts) > 1 else "none"
    if "/" in hp_part:
        cur, mx = hp_part.split("/", 1)
        cur_i, mx_i = int(cur), max(1, int(mx))
        return round(cur_i / mx_i, 4), status, cur_i, mx_i
    return 1.0, status, 100, 100


def _parse_think(reply: str) -> str:
    m = re.search(r"<think>(.*?)</think>", reply, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    # Strip trailing \boxed{...} if tags were omitted
    cleaned = re.sub(r"\\boxed\{.*?\}", "", reply, flags=re.S).strip()
    return cleaned[:280]


def _extract_choice_for_action(req: Dict[str, Any], action: str) -> Optional[str]:
    """Map canonical 'move: bodyslam' or 'switch: chansey' into Showdown choice 'move 1' / 'switch 3'."""
    if action.startswith("move:") and req.get("active"):
        target = clean_id(action.split(":", 1)[1])
        moves = req["active"][0].get("moves", [])
        for idx, m in enumerate(moves, start=1):
            if not m.get("disabled") and clean_id(m.get("id") or m.get("move", "")) == target:
                return f"move {idx}"
    elif action.startswith("switch:"):
        target = clean_id(action.split(":", 1)[1])
        side_mons = req.get("side", {}).get("pokemon", [])
        for idx, p in enumerate(side_mons, start=1):
            if p.get("active"):
                continue
            if "fnt" in p.get("condition", ""):
                continue
            sp = clean_id(p.get("details", "").split(",")[0])
            if sp == target:
                return f"switch {idx}"
    return None


def _heuristic_choice(req: Dict[str, Any], opp_species: str) -> Tuple[str, str, str]:
    """Fast Gen 1 OU heuristic bot for live AI-vs-AI spectator mode."""
    side_mons = req.get("side", {}).get("pokemon", [])
    if req.get("forceSwitch"):
        for idx, p in enumerate(side_mons, start=1):
            if not p.get("active") and "fnt" not in p.get("condition", ""):
                sp = p.get("details", "").split(",")[0]
                return f"switch {idx}", f"switch: {clean_id(sp)}", f"Switching in healthy {sp}."
        return "default", "move: struggle", "Forced fallback."

    if req.get("active"):
        moves = req["active"][0].get("moves", [])
        best_idx, best_score, best_id = 1, -1, "struggle"
        for idx, m in enumerate(moves, start=1):
            if m.get("disabled"):
                continue
            mid = clean_id(m.get("id") or m.get("move", ""))
            mtype, bp, cat = GEN1_MOVE_META.get(mid, ("Normal", 60, "Physical"))
            score = bp if bp > 0 else (75 if mid in ("sleeppowder", "lovelykiss", "hypnosis", "thunderwave") else 25)
            if mid in ("explosion", "selfdestruct"):
                # Only boom at low HP
                hp_frac = _parse_condition(side_mons[0].get("condition", "100/100"))[0] if side_mons else 1.0
                score = 200 if hp_frac < 0.35 else 10
            if score > best_score:
                best_score, best_idx, best_id = score, idx, mid
        return f"move {best_idx}", f"move: {best_id}", f"Heuristic picked highest-value move {best_id} vs {opp_species}."
    return "default", "move: struggle", "Default."


class ShowdownLiveSession:
    """One live interactive Gen 1 OU Pokemon Showdown battle."""

    def __init__(
        self,
        battle_id: str,
        mode: str,
        team1_packed: str,
        team2_packed: str,
        showdown_bin: str = "external/pokemon-showdown/pokemon-showdown",
        player_name: str = "You",
    ):
        self.battle_id = battle_id
        self.mode = mode  # human_vs_halo | halo_vs_heuristic | halo_vs_halo
        self.created_at = time.time()
        self.last_used = time.time()
        self.turn = 0
        self.winner: Optional[str] = None
        self.ended = False
        self.recorded = False

        clean_name = re.sub(r"[^A-Za-z0-9 _\-@.]", "", (player_name or "").strip())[:24].strip()
        self.player_name = clean_name or "Challenger"

        self.requests: Dict[str, Optional[Dict[str, Any]]] = {"p1": None, "p2": None}
        self._got_side_update: Dict[str, bool] = {"p1": False, "p2": False}
        self.revealed: Dict[str, Dict[str, Dict[str, Any]]] = {"p1": {}, "p2": {}}
        self.active_species: Dict[str, str] = {"p1": "", "p2": ""}
        self.active_hp: Dict[str, str] = {"p1": "100/100", "p2": "100/100"}
        self.turn_history: Dict[str, List[str]] = {"p1": [], "p2": []}
        self.recent_events: List[str] = []
        self.last_think: Dict[str, str] = {"p1": "", "p2": ""}
        self.last_action: Dict[str, str] = {"p1": "", "p2": ""}

        self._lock = threading.Lock()
        node_exe = "/vol/node22/bin/node" if Path("/vol/node22/bin/node").exists() else "node"
        sd_path = Path(showdown_bin).resolve()
        self._proc = subprocess.Popen(
            [node_exe, str(sd_path), "simulate-battle"],
            cwd=str(sd_path.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._cond = threading.Condition()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

        p1_name = self.player_name if mode == "human_vs_halo" else "Halo-8B (P1)"
        p2_name = "Halo-8B" if mode == "human_vs_halo" else ("Gen1Heuristics" if mode == "halo_vs_heuristic" else "Halo-8B (P2)")
        self.p1_name = p1_name
        self.p2_name = p2_name

        self._send(f'>start {{"formatid":"gen1ou"}}')
        self._send(f'>player p1 {{"name":"{p1_name}","team":"{team1_packed}"}}')
        self._send(f'>player p2 {{"name":"{p2_name}","team":"{team2_packed}"}}')
        self._drain_until_ready(min_turn=1, timeout=20.0)

    def _send(self, cmd: str):
        assert self._proc.stdin is not None
        self._proc.stdin.write(cmd + "\n")
        self._proc.stdin.flush()

    def _read_loop(self):
        assert self._proc.stdout is not None
        block_type = ""
        cur_side = ""
        skip_split_public = False
        for raw in self._proc.stdout:
            line = raw.rstrip("\n")
            with self._cond:
                if line in ("update", "sideupdate", "end"):
                    block_type = line
                    cur_side = ""
                    skip_split_public = False
                    if line == "end":
                        self.ended = True
                        self._cond.notify_all()
                    continue
                if block_type == "sideupdate":
                    if cur_side == "" and line in ("p1", "p2"):
                        cur_side = line
                        continue
                    if line.startswith("|request|") and cur_side in ("p1", "p2"):
                        payload = line[len("|request|"):].strip()
                        if payload:
                            try:
                                req = json.loads(payload)
                                self.requests[cur_side] = None if req.get("wait") else req
                                self._got_side_update[cur_side] = True
                            except Exception:
                                pass
                        cur_side = ""
                        self._cond.notify_all()
                elif block_type == "update":
                    if line.startswith("|split|"):
                        # Keep first line (exact HP), skip second public duplicate line
                        skip_split_public = False
                        self._split_armed = True
                        continue
                    if getattr(self, "_split_armed", False):
                        self._split_armed = False
                        skip_split_public = True
                        self._process_protocol_line(line)
                        continue
                    if skip_split_public:
                        skip_split_public = False
                        continue
                    self._process_protocol_line(line)
                    if line.startswith("|turn|") or line.startswith("|win|") or line == "|tie" or line.startswith("|tie|"):
                        if line.startswith("|win|") or line == "|tie" or line.startswith("|tie|"):
                            self.ended = True
                        self._cond.notify_all()

    def _process_protocol_line(self, line: str):
        if not line.startswith("|"):
            return
        parts = line.split("|")
        if len(parts) < 2:
            return
        tag = parts[1]
        if tag == "turn" and len(parts) >= 3:
            self.turn = int(parts[2])
        elif tag == "switch" and len(parts) >= 5:
            side = "p1" if parts[2].startswith("p1") else "p2"
            sp = parts[3].split(",")[0].strip()
            hp_str = parts[4].strip()
            hp_f, st, _, _ = _parse_condition(hp_str)
            self.active_species[side] = sp
            self.active_hp[side] = hp_str
            self.revealed[side][clean_id(sp)] = {"species": sp, "hp_fraction": hp_f, "status": st}
            who = self.p1_name if side == "p1" else self.p2_name
            self.recent_events.append(f"{who} sent out {sp}!")
        elif tag == "move" and len(parts) >= 4:
            side = "p1" if parts[2].startswith("p1") else "p2"
            mon = parts[2].split(": ", 1)[-1]
            mv = parts[3]
            poss = "Your" if (side == "p1" and self.p1_name == "You") else f"{self.p1_name if side == 'p1' else self.p2_name}'s"
            self.recent_events.append(f"{poss} {mon} used {mv}!")
        elif tag == "-damage" and len(parts) >= 4:
            side = "p1" if parts[2].startswith("p1") else "p2"
            mon = parts[2].split(": ", 1)[-1]
            hp_str = parts[3].strip()
            prev_f = self.revealed[side].get(clean_id(mon), {}).get("hp_fraction", 1.0)
            hp_f, st, _, _ = _parse_condition(hp_str)
            dmg_pct = max(0, round((prev_f - hp_f) * 100))
            self.active_hp[side] = hp_str
            self.revealed[side][clean_id(mon)] = {"species": mon, "hp_fraction": hp_f, "status": st}
            poss = "Your" if (side == "p1" and self.p1_name == "You") else f"{self.p1_name if side == 'p1' else self.p2_name}'s"
            if dmg_pct > 0 and "fnt" not in hp_str:
                self.recent_events.append(f"{poss} {mon} took {dmg_pct}% damage ({round(hp_f*100)}% HP left).")
            if "fnt" in hp_str:
                self.recent_events.append(f"{poss} {mon} fainted!")
        elif tag == "-miss" and len(parts) >= 3:
            mon = parts[2].split(": ", 1)[-1]
            self.recent_events.append(f"{mon}'s attack missed!")
        elif tag == "-fail":
            self.recent_events.append("But it failed!")
        elif tag == "-boost" and len(parts) >= 5:
            mon = parts[2].split(": ", 1)[-1]
            self.recent_events.append(f"{mon}'s {parts[3].upper()} rose!")
        elif tag == "-unboost" and len(parts) >= 5:
            mon = parts[2].split(": ", 1)[-1]
            self.recent_events.append(f"{mon}'s {parts[3].upper()} fell!")
        elif tag == "-curestatus" and len(parts) >= 4:
            side = "p1" if parts[2].startswith("p1") else "p2"
            mon = parts[2].split(": ", 1)[-1]
            if clean_id(mon) in self.revealed[side]:
                self.revealed[side][clean_id(mon)]["status"] = "none"
            self.recent_events.append(f"{mon} recovered from {parts[3].upper()}!")
        elif tag == "-heal" and len(parts) >= 4:
            side = "p1" if parts[2].startswith("p1") else "p2"
            mon = parts[2].split(": ", 1)[-1]
            hp_str = parts[3].strip()
            hp_f, st, _, _ = _parse_condition(hp_str)
            self.active_hp[side] = hp_str
            self.revealed[side][clean_id(mon)] = {"species": mon, "hp_fraction": hp_f, "status": st}
            self.recent_events.append(f"{mon} restored HP ({hp_str.split()[0]})")
        elif tag == "-status" and len(parts) >= 4:
            side = "p1" if parts[2].startswith("p1") else "p2"
            mon = parts[2].split(": ", 1)[-1]
            st = parts[3].strip()
            if clean_id(mon) in self.revealed[side]:
                self.revealed[side][clean_id(mon)]["status"] = st
            self.recent_events.append(f"{mon} was afflicted with {st.upper()}!")
        elif tag == "-crit":
            self.recent_events.append("A critical hit!")
        elif tag == "-supereffective":
            self.recent_events.append("It's super effective!")
        elif tag == "-resisted":
            self.recent_events.append("It's not very effective...")
        elif tag == "-immune":
            self.recent_events.append("It doesn't affect the target!")
        elif tag == "cant" and len(parts) >= 4:
            mon = parts[2].split(": ", 1)[-1]
            reason = parts[3]
            self.recent_events.append(f"{mon} couldn't move ({reason})!")
        elif tag == "win" and len(parts) >= 3:
            self.winner = parts[2]
            self.ended = True
            self.recent_events.append(f"{self.winner} won the battle!")
        elif tag == "tie":
            self.winner = "Tie"
            self.ended = True
            self.recent_events.append("The battle ended in a tie!")

    def _drain_until_ready(self, min_turn: int = 0, timeout: float = 15.0):
        deadline = time.time() + timeout
        with self._cond:
            while time.time() < deadline:
                if self.ended:
                    return
                if (
                    self._got_side_update["p1"]
                    and self._got_side_update["p2"]
                    and self.turn >= min_turn
                    and self.active_species["p1"]
                    and self.active_species["p2"]
                ):
                    return
                self._cond.wait(timeout=0.05)

    def build_universal_state(self, side: str) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """Build exact Metamon UniversalState dict expected by `render_state_from_universal_dict`."""
        req = self.requests[side]
        opp = "p2" if side == "p1" else "p1"
        assert req is not None
        side_mons = req.get("side", {}).get("pokemon", [])

        active_mon = None
        avail_switches = []
        trapped = bool(req.get("active") and req["active"][0].get("trapped"))
        forced = bool(req.get("forceSwitch"))

        for p in side_mons:
            sp = p.get("details", "").split(",")[0].strip()
            hp_f, st, _, _ = _parse_condition(p.get("condition", "0 fnt"))
            types_str = " ".join(GEN1_SPECIES_TYPES.get(clean_id(sp), ["Normal"]))
            p_moves = []
            for mid_raw in p.get("moves", []):
                mid = clean_id(mid_raw)
                mtype, bp, cat = GEN1_MOVE_META.get(mid, ("Normal", 60, "Physical"))
                p_moves.append({"name": mid, "move_type": mtype, "category": cat, "base_power": bp, "current_pp": 16})
            if p.get("active"):
                if req.get("active") and not forced:
                    p_moves = []
                    for m in req["active"][0].get("moves", []):
                        if m.get("disabled"):
                            continue
                        mid = clean_id(m.get("id") or m.get("move", ""))
                        mtype, bp, cat = GEN1_MOVE_META.get(mid, ("Normal", 60, "Physical"))
                        p_moves.append({
                            "name": mid,
                            "move_type": mtype,
                            "category": cat,
                            "base_power": bp,
                            "current_pp": int(m.get("pp", 16)),
                        })
                active_mon = {
                    "name": clean_id(sp),
                    "types": types_str,
                    "hp_pct": hp_f,
                    "status": "" if st == "none" else st,
                    "moves": p_moves,
                }
            else:
                if (not trapped or forced) and st != "fnt" and hp_f > 0:
                    avail_switches.append({
                        "name": clean_id(sp),
                        "types": types_str,
                        "hp_pct": hp_f,
                        "status": "" if st == "none" else st,
                        "moves": p_moves,
                    })

        if active_mon is None and side_mons:
            sp = side_mons[0].get("details", "").split(",")[0].strip()
            active_mon = {"name": clean_id(sp), "types": "Normal", "hp_pct": 0.0, "status": "fnt", "moves": []}

        opp_sp = self.active_species[opp] or "Tauros"
        opp_rev = self.revealed[opp].get(clean_id(opp_sp), {"species": opp_sp, "hp_fraction": 1.0, "status": "none"})
        opp_active = {
            "name": clean_id(opp_sp),
            "types": " ".join(GEN1_SPECIES_TYPES.get(clean_id(opp_sp), ["Normal"])),
            "hp_pct": opp_rev["hp_fraction"],
            "status": "" if opp_rev["status"] == "none" else opp_rev["status"],
            "moves": [],
        }

        opp_fainted = sum(1 for v in self.revealed[opp].values() if v["status"] == "fnt" or v["hp_fraction"] <= 0)
        opp_remaining = max(1, 6 - opp_fainted)
        seen_opp_history = {
            k: {"hp_pct": v["hp_fraction"], "status": "" if v["status"] == "none" else v["status"]}
            for k, v in self.revealed[opp].items()
        }

        state_dict = {
            "player_active_pokemon": active_mon,
            "opponent_active_pokemon": opp_active,
            "available_switches": avail_switches,
            "forced_switch": forced,
            "opponents_remaining": opp_remaining,
        }
        return state_dict, seen_opp_history

    def choose_halo_action(self, side: str, generate_fn: Callable[[List[Dict[str, str]]], str]) -> Tuple[str, str, str]:
        req = self.requests[side]
        if req is None:
            return "", "", ""
        state_dict, seen_opp = self.build_universal_state(side)
        hist = self.turn_history[side]
        rendered = render_state_from_universal_dict(
            state_dict,
            turn_idx=self.turn,
            seen_opp_history=seen_opp,
            last_turns_summary=hist,
        )
        if not rendered.legal_actions:
            return "default", "move: struggle", "Only Struggle available."
        if len(rendered.legal_actions) == 1:
            act = rendered.legal_actions[0]
            ch = _extract_choice_for_action(req, act) or "default"
            return ch, act, f"Forced single legal action: {act}."

        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rendered.prompt},
        ]
        reply = generate_fn(msgs)
        matched, _ = parse_action(reply, rendered.legal_actions)
        think = _parse_think(reply)
        if matched is None:
            matched = rendered.legal_actions[0]
        choice = _extract_choice_for_action(req, matched) or _extract_choice_for_action(req, rendered.legal_actions[0]) or "default"
        hist.append(f"T{self.turn}: {clean_id(self.active_species[side])}->{matched}")
        return choice, matched, think

    def step(self, human_choice: Optional[str], generate_fn: Callable[[List[Dict[str, str]]], str]) -> Dict[str, Any]:
        with self._lock:
            self.last_used = time.time()
            if self.ended:
                return self.to_ui_state()
            self.recent_events = []

            need_p1 = self.requests["p1"] is not None
            need_p2 = self.requests["p2"] is not None

            c1 = c2 = ""
            if need_p1:
                if self.mode == "human_vs_halo":
                    c1 = (human_choice or "move 1").strip()
                    self.last_action["p1"] = c1
                    self.last_think["p1"] = ""
                else:
                    c1, act1, th1 = self.choose_halo_action("p1", generate_fn)
                    self.last_action["p1"] = act1
                    self.last_think["p1"] = th1

            if need_p2:
                if self.mode == "halo_vs_heuristic":
                    c2, act2, th2 = _heuristic_choice(self.requests["p2"], self.active_species["p1"])
                    self.last_action["p2"] = act2
                    self.last_think["p2"] = th2
                else:
                    c2, act2, th2 = self.choose_halo_action("p2", generate_fn)
                    self.last_action["p2"] = act2
                    self.last_think["p2"] = th2

            self.requests["p1"] = None
            self.requests["p2"] = None
            self._got_side_update["p1"] = False
            self._got_side_update["p2"] = False
            if c1:
                self._send(f">p1 {c1}")
            if c2:
                self._send(f">p2 {c2}")

            self._drain_until_ready(timeout=10.0)

            # In human_vs_halo mode, if ONLY p2 (Halo) needs a forced switch after fainting, auto-resolve p2 immediately!
            if self.mode == "human_vs_halo" and not self.ended and self.requests["p1"] is None and self.requests["p2"] is not None:
                c2_sw, act2_sw, th2_sw = self.choose_halo_action("p2", generate_fn)
                self.last_action["p2"] = act2_sw
                self.last_think["p2"] = th2_sw
                self.requests["p2"] = None
                self._got_side_update["p1"] = False
                self._got_side_update["p2"] = False
                self._send(f">p2 {c2_sw}")
                self._drain_until_ready(timeout=10.0)

            return self.to_ui_state()

    def _side_party_ui(self, side: str) -> List[Dict[str, Any]]:
        req = self.requests[side]
        if req and req.get("side", {}).get("pokemon"):
            out = []
            for idx, p in enumerate(req["side"]["pokemon"], start=1):
                sp = p.get("details", "").split(",")[0].strip()
                hp_f, st, cur, mx = _parse_condition(p.get("condition", "0 fnt"))
                out.append({
                    "slot": idx,
                    "species": sp,
                    "sprite_id": clean_id(sp),
                    "types": GEN1_SPECIES_TYPES.get(clean_id(sp), ["Normal"]),
                    "hp_pct": round(hp_f * 100, 1),
                    "hp_text": f"{cur}/{mx}" if st != "fnt" else "0/100",
                    "status": st,
                    "active": bool(p.get("active")),
                    "fainted": st == "fnt" or hp_f <= 0,
                })
            return out
        # Fallback to revealed roster for opponent
        return [
            {
                "slot": i + 1,
                "species": v["species"],
                "sprite_id": clean_id(v["species"]),
                "types": GEN1_SPECIES_TYPES.get(clean_id(v["species"]), ["Normal"]),
                "hp_pct": round(v["hp_fraction"] * 100, 1),
                "hp_text": f"{int(v['hp_fraction']*100)}%" if v["status"] != "fnt" else "FNT",
                "status": v["status"],
                "active": clean_id(v["species"]) == clean_id(self.active_species[side]),
                "fainted": v["status"] == "fnt" or v["hp_fraction"] <= 0,
            }
            for i, v in enumerate(self.revealed[side].values())
        ]

    def to_ui_state(self) -> Dict[str, Any]:
        req1 = self.requests["p1"]
        moves_ui = []
        switches_ui = []
        force_switch = False
        if req1:
            force_switch = bool(req1.get("forceSwitch"))
            opp_types = [t.lower() for t in GEN1_SPECIES_TYPES.get(clean_id(self.active_species["p2"]), ["Normal"])]
            if not force_switch and req1.get("active"):
                for idx, m in enumerate(req1["active"][0].get("moves", []), start=1):
                    mid = clean_id(m.get("id") or m.get("move", ""))
                    mtype, bp, cat = GEN1_MOVE_META.get(mid, ("Normal", 60, "Physical"))
                    if cat == "Status" or bp == 0:
                        eff_mult, eff_label = 1.0, "Status"
                    elif mid in FIXED_DAMAGE_MOVES:
                        eff_mult, eff_label = 1.0, "Fixed 100 DMG"
                    else:
                        eff_mult = float(type_effectiveness(mtype.lower(), opp_types))
                        if eff_mult == 0.0:
                            eff_label = "0× Immune"
                        elif eff_mult >= 2.0:
                            eff_label = f"{int(eff_mult)}× Super Effective"
                        elif eff_mult < 1.0:
                            eff_label = f"{eff_mult:g}× Resisted"
                        else:
                            eff_label = "1× Neutral"
                    moves_ui.append({
                        "choice": f"move {idx}",
                        "name": m.get("move", mid),
                        "id": mid,
                        "type": mtype,
                        "base_power": bp,
                        "category": cat,
                        "pp": m.get("pp", 16),
                        "max_pp": m.get("maxpp", 16),
                        "disabled": bool(m.get("disabled", False)),
                        "eff_mult": eff_mult,
                        "eff_label": eff_label,
                    })
            if not req1.get("active") or not req1["active"][0].get("trapped"):
                for idx, p in enumerate(req1.get("side", {}).get("pokemon", []), start=1):
                    if not p.get("active") and "fnt" not in p.get("condition", ""):
                        sp = p.get("details", "").split(",")[0].strip()
                        hp_f, st, _, _ = _parse_condition(p.get("condition", "100/100"))
                        switches_ui.append({
                            "choice": f"switch {idx}",
                            "species": sp,
                            "sprite_id": clean_id(sp),
                            "hp_pct": round(hp_f * 100, 1),
                            "status": st,
                        })

        p1_hp_f, p1_st, _, _ = _parse_condition(self.active_hp["p1"])
        p2_hp_f, p2_st, _, _ = _parse_condition(self.active_hp["p2"])
        p1_sid = clean_id(self.active_species["p1"])
        p2_sid = clean_id(self.active_species["p2"])
        api_base = "https://prem-99518--halo-gen1ou-live-arena-livegen1ouarena-web.us-east.modal.run"
        return {
            "battle_id": self.battle_id,
            "mode": self.mode,
            "turn": self.turn,
            "ended": self.ended,
            "winner": self.winner,
            "force_switch": force_switch,
            "p1": {
                "name": self.p1_name,
                "active": {
                    "species": self.active_species["p1"],
                    "sprite_id": p1_sid,
                    "front_sprite_url": f"{api_base}/api/sprite/front/{p1_sid}",
                    "back_sprite_url": f"{api_base}/api/sprite/back/{p1_sid}",
                    "types": GEN1_SPECIES_TYPES.get(p1_sid, ["Normal"]),
                    "hp_pct": round(p1_hp_f * 100, 1),
                    "status": p1_st,
                },
                "party": self._side_party_ui("p1"),
                "last_action": self.last_action["p1"],
                "last_think": self.last_think["p1"],
            },
            "p2": {
                "name": self.p2_name,
                "active": {
                    "species": self.active_species["p2"],
                    "sprite_id": p2_sid,
                    "front_sprite_url": f"{api_base}/api/sprite/front/{p2_sid}",
                    "back_sprite_url": f"{api_base}/api/sprite/back/{p2_sid}",
                    "types": GEN1_SPECIES_TYPES.get(p2_sid, ["Normal"]),
                    "hp_pct": round(p2_hp_f * 100, 1),
                    "status": p2_st,
                },
                "party": self._side_party_ui("p2"),
                "last_action": self.last_action["p2"],
                "last_think": self.last_think["p2"],
            },
            "moves": moves_ui,
            "switches": switches_ui,
            "events": self.recent_events,
        }

    def close(self):
        try:
            self._proc.terminate()
            self._proc.wait(timeout=2)
        except Exception:
            pass
