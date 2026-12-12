"""Shared Gen 1 OU state serializer, Gen 1 type chart, and action parser.

Single source of truth used identically across:
- Offline Metamon replay SFT dataset construction (UniversalState dicts)
- Offline RLVR prompt generation
- Live poke-env battles (Halo Async GRPO, local eval, OpenRouter baselines, PokéAgent server)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Authentic Gen 1 type effectiveness chart (no Dark, Steel, Fairy; Ghost 0x vs Psychic; Bug 2x vs Poison; Poison 2x vs Bug; Ice 1x vs Fire)
GEN1_CHART: Dict[str, Dict[str, float]] = {
    "normal": {"rock": 0.5, "ghost": 0.0},
    "fire": {"fire": 0.5, "water": 0.5, "grass": 2.0, "ice": 2.0, "bug": 2.0, "rock": 0.5, "dragon": 0.5},
    "water": {"fire": 2.0, "water": 0.5, "grass": 0.5, "ground": 2.0, "rock": 2.0, "dragon": 0.5},
    "electric": {"water": 2.0, "electric": 0.5, "grass": 0.5, "ground": 0.0, "flying": 2.0, "dragon": 0.5},
    "grass": {"fire": 0.5, "water": 2.0, "grass": 0.5, "poison": 0.5, "ground": 2.0, "flying": 0.5, "bug": 0.5, "rock": 2.0, "dragon": 0.5},
    "ice": {"water": 0.5, "grass": 2.0, "ice": 0.5, "ground": 2.0, "flying": 2.0, "dragon": 2.0},
    "fighting": {"normal": 2.0, "ice": 2.0, "poison": 0.5, "flying": 0.5, "psychic": 0.5, "bug": 0.5, "rock": 2.0, "ghost": 0.0},
    "poison": {"grass": 2.0, "poison": 0.5, "ground": 0.5, "bug": 2.0, "rock": 0.5, "ghost": 0.5},
    "ground": {"fire": 2.0, "electric": 2.0, "grass": 0.5, "poison": 2.0, "flying": 0.0, "bug": 0.5, "rock": 2.0},
    "flying": {"electric": 0.5, "grass": 2.0, "fighting": 2.0, "bug": 2.0, "rock": 0.5},
    "psychic": {"fighting": 2.0, "poison": 2.0, "psychic": 0.5},
    "bug": {"fire": 0.5, "grass": 2.0, "fighting": 0.5, "poison": 2.0, "flying": 0.5, "psychic": 2.0, "ghost": 0.5},
    "rock": {"fire": 2.0, "ice": 2.0, "fighting": 0.5, "ground": 0.5, "flying": 2.0, "bug": 2.0},
    "ghost": {"normal": 0.0, "psychic": 0.0, "ghost": 2.0},
    "dragon": {"dragon": 2.0},
}

SYSTEM_PROMPT = (
    "You are a grandmaster Gen 1 OU (Red/Blue) competitive Pokemon Showdown player. "
    "Key Gen 1 rules: no abilities, no held items, Special is one stat, Sleep Clause allows only one asleep opponent, "
    "Freeze is permanent, Seismic Toss and Night Shade deal fixed 100 damage, and Hyper Beam skips recharge on KO. "
    "Analyze the battle state concisely in <think>...</think> (1-3 short sentences), then output ONLY one legal action "
    "from the Legal Actions list inside \\boxed{...}, e.g. \\boxed{move: psychic} or \\boxed{switch: chansey}."
)

FIXED_DAMAGE_MOVES = {"seismictoss", "nightshade", "sonicboom", "dragonrage", "superfang", "psywave"}


def clean_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def parse_types(types_val: Any) -> List[str]:
    if isinstance(types_val, str):
        return [t for t in types_val.lower().split() if t and t != "notype"]
    out = []
    for t in types_val or []:
        if t is None:
            continue
        name = getattr(t, "name", str(t)).lower()
        if name and name != "notype":
            out.append(name)
    return out


def type_effectiveness(move_type: str, defender_types: Sequence[str]) -> float:
    mt = clean_id(move_type)
    mult = 1.0
    row = GEN1_CHART.get(mt, {})
    for dt in defender_types:
        mult *= row.get(clean_id(dt), 1.0)
    return mult


def _fmt_boosts(boosts: Dict[str, int]) -> str:
    nz = [f"{k}{v:+d}" for k, v in boosts.items() if v]
    return " boosts[" + ",".join(nz) + "]" if nz else ""


def _fmt_status(status: str) -> str:
    s = clean_id(status)
    return "" if s in ("", "nostatus", "none") else f" [{s.upper()}]"


def _fmt_mult(m: float) -> str:
    if m == 0.0:
        return "0x"
    if m == 0.25:
        return "0.25x"
    if m == 0.5:
        return "0.5x"
    if m == 2.0:
        return "2x"
    if m == 4.0:
        return "4x"
    return "1x"


@dataclass
class RenderedTurn:
    prompt: str
    legal_actions: List[str]            # e.g. ["move: psychic", "move: recover", "switch: chansey"]
    action_to_universal_idx: Dict[str, int]  # maps legal action string -> Metamon UniversalAction idx (0..8)


def render_state_from_universal_dict(
    state: Dict[str, Any],
    turn_idx: int,
    seen_opp_history: Optional[Dict[str, Dict[str, Any]]] = None,
    last_turns_summary: Optional[List[str]] = None,
) -> RenderedTurn:
    """Render a Metamon UniversalState dict into a compact Gen 1 OU prompt + legal actions."""
    me = state["player_active_pokemon"]
    opp = state["opponent_active_pokemon"]
    switches = state.get("available_switches", [])
    forced = bool(state.get("forced_switch", False))

    my_types = parse_types(me.get("types", ""))
    opp_types = parse_types(opp.get("types", ""))

    # Sort moves and switches alphabetically to match Metamon's UniversalAction indices exactly
    moves_sorted = sorted(me.get("moves", []), key=lambda m: clean_id(m["name"]))
    switches_sorted = sorted(switches, key=lambda p: clean_id(p["name"]))

    my_alive = (0 if me.get("hp_pct", 0) <= 0 or clean_id(me.get("status", "")) == "fnt" else 1) + len(switches_sorted)
    opp_alive = int(state.get("opponents_remaining", 6))

    opp_asleep = any(
        clean_id(info.get("status", "")) == "slp"
        for info in (seen_opp_history or {}).values()
    ) or clean_id(opp.get("status", "")) == "slp"

    lines: List[str] = [
        f"Turn {turn_idx} | Gen 1 OU | Alive: Me {my_alive}/6 vs Opp {opp_alive}/6 | Opp SleepClause: {'ACTIVE' if opp_asleep else 'open'}",
    ]
    if forced:
        lines.append("FORCED SWITCH: Your active Pokemon fainted; you must choose a switch.")

    my_boosts = {k: int(me.get(f"{k}_boost", 0)) for k in ("atk", "def", "spa", "spd", "spe")}
    opp_boosts = {k: int(opp.get(f"{k}_boost", 0)) for k in ("atk", "def", "spa", "spd", "spe")}

    lines.append(
        f"MY ACTIVE: {me['name']} ({'/'.join(my_types) or 'unknown'}) "
        f"HP={int(round(me['hp_pct']*100))}%{_fmt_status(me.get('status', ''))}{_fmt_boosts(my_boosts)}"
    )
    if not forced:
        move_strs = []
        for m in moves_sorted:
            mname = clean_id(m["name"])
            mtype = clean_id(m.get("move_type", "normal"))
            cat = clean_id(m.get("category", "status"))
            bp = int(m.get("base_power", 0))
            pp = int(m.get("current_pp", 0))
            if mname in FIXED_DAMAGE_MOVES:
                eff = " fixed-dmg"
            elif cat == "status" or bp == 0:
                eff = ""
            else:
                eff = f" {_fmt_mult(type_effectiveness(mtype, opp_types))}"
            move_strs.append(f"{mname}({mtype}/{cat},bp={bp},pp={pp}{eff})")
        lines.append("MY MOVES: " + ", ".join(move_strs))

    opp_moves = [clean_id(m["name"]) for m in opp.get("moves", []) if clean_id(m.get("name", "")) not in ("", "nomove")]
    opp_prev = clean_id((state.get("opponent_prev_move") or {}).get("name", ""))
    if opp_prev and opp_prev != "nomove" and opp_prev not in opp_moves:
        opp_moves.append(opp_prev)
    lines.append(
        f"OPP ACTIVE: {opp['name']} ({'/'.join(opp_types) or 'unknown'}) "
        f"HP={int(round(opp['hp_pct']*100))}%{_fmt_status(opp.get('status', ''))}{_fmt_boosts(opp_boosts)}"
        + (f" | known_moves: {','.join(sorted(set(opp_moves)))}" if opp_moves else "")
    )

    if switches_sorted:
        bench_parts = []
        for p in switches_sorted:
            ptypes = "/".join(parse_types(p.get("types", "")))
            pmoves = ",".join(clean_id(m["name"]) for m in sorted(p.get("moves", []), key=lambda x: clean_id(x["name"]))[:4])
            bench_parts.append(
                f"{clean_id(p['name'])}({ptypes} {int(round(p['hp_pct']*100))}%{_fmt_status(p.get('status', ''))}; {pmoves})"
            )
        lines.append("MY BENCH: " + " | ".join(bench_parts))
    else:
        lines.append("MY BENCH: none")

    if seen_opp_history:
        other_opp = []
        for name, info in sorted(seen_opp_history.items()):
            if clean_id(name) == clean_id(opp["name"]):
                continue
            hp_i = int(round(info.get("hp_pct", 1.0) * 100))
            st_i = _fmt_status(info.get("status", ""))
            mv_i = ",".join(sorted(info.get("moves", [])))
            other_opp.append(f"{name}({hp_i}%{st_i}{'; ' + mv_i if mv_i else ''})")
        if other_opp:
            lines.append("OPP SEEN BENCH: " + " | ".join(other_opp))

    if last_turns_summary:
        lines.append("RECENT: " + " ; ".join(last_turns_summary[-3:]))

    legal_actions: List[str] = []
    action_to_idx: Dict[str, int] = {}
    if not forced:
        for i, m in enumerate(moves_sorted[:4]):
            act = f"move: {clean_id(m['name'])}"
            if act not in action_to_idx:
                legal_actions.append(act)
                action_to_idx[act] = i
    for j, p in enumerate(switches_sorted[:5]):
        act = f"switch: {clean_id(p['name'])}"
        if act not in action_to_idx:
            legal_actions.append(act)
            action_to_idx[act] = 4 + j

    lines.append("LEGAL ACTIONS: " + ", ".join(legal_actions))
    return RenderedTurn(
        prompt="\n".join(lines),
        legal_actions=legal_actions,
        action_to_universal_idx=action_to_idx,
    )


def battle_to_universal_dict(battle: Any) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Convert a live poke-env Battle into the exact UniversalState dict schema + seen opponent dict."""
    def _conv_move(m: Any) -> Dict[str, Any]:
        if m is None:
            return {"name": "nomove", "move_type": "nomove", "category": "nomove", "base_power": 0, "accuracy": 1.0, "priority": 0, "current_pp": 0, "max_pp": 0}
        mid = clean_id(getattr(m, "id", "nomove"))
        # Synthetic Gen 1 Showdown buttons ("fight", "recharge", "struggle") may lack dex entries
        if mid in ("fight", "recharge", "struggle"):
            return {"name": mid, "move_type": "normal", "category": "physical" if mid == "struggle" else "status", "base_power": 50 if mid == "struggle" else 0, "accuracy": 1.0, "priority": 0, "current_pp": 1, "max_pp": 1}
        try:
            mtype = clean_id(m.type.name) if m.type else "normal"
        except Exception:
            mtype = "normal"
        try:
            cat = clean_id(m.category.name) if m.category else "status"
        except Exception:
            cat = "status"
        try:
            bp = int(m.base_power or 0)
        except Exception:
            bp = 0
        try:
            acc = float(m.accuracy or 1.0)
        except Exception:
            acc = 1.0
        try:
            prio = int(m.priority or 0)
        except Exception:
            prio = 0
        return {
            "name": mid,
            "move_type": mtype,
            "category": cat,
            "base_power": bp,
            "accuracy": acc,
            "priority": prio,
            "current_pp": int(m.current_pp if getattr(m, "current_pp", None) is not None else 16),
            "max_pp": int(m.max_pp if getattr(m, "max_pp", None) is not None else 16),
        }

    def _conv_poke(p: Any, avail_moves_only: Optional[List[Any]] = None) -> Dict[str, Any]:
        if p is None:
            return {"name": "unknown", "hp_pct": 0.0, "types": "notype", "status": "fnt", "moves": []}
        types_list = [t.name.lower() for t in (p.types or []) if t is not None]
        status_str = p.status.name.lower() if p.status is not None else "nostatus"
        moves_src = avail_moves_only if avail_moves_only is not None else list((p.moves or {}).values())
        boosts = p.boosts or {}
        return {
            "name": clean_id(p.species),
            "hp_pct": float(p.current_hp_fraction or 0.0),
            "types": " ".join(types_list) if types_list else "notype",
            "status": status_str,
            "moves": [_conv_move(m) for m in moves_src],
            "atk_boost": int(boosts.get("atk", 0)),
            "def_boost": int(boosts.get("def", 0)),
            "spa_boost": int(boosts.get("spa", 0)),
            "spd_boost": int(boosts.get("spd", 0)),
            "spe_boost": int(boosts.get("spe", 0)),
        }

    forced = bool(battle.force_switch[0] if isinstance(battle.force_switch, list) else battle.force_switch)
    avail_moves = list(battle.available_moves or [])
    avail_switches = list(battle.available_switches or [])

    me_dict = _conv_poke(battle.active_pokemon, avail_moves_only=avail_moves if not forced else None)
    opp_dict = _conv_poke(battle.opponent_active_pokemon)
    switches_list = [_conv_poke(p) for p in avail_switches]

    opp_fainted = sum(1 for p in battle.opponent_team.values() if p.fainted)
    opp_alive = max(0, 6 - opp_fainted)

    opp_prev = _conv_move(getattr(battle.opponent_active_pokemon, "previous_move", None))
    seen_opp: Dict[str, Dict[str, Any]] = {}
    for p in battle.opponent_team.values():
        sp = clean_id(p.species)
        st = "fnt" if p.fainted else (p.status.name.lower() if p.status else "nostatus")
        seen_opp[sp] = {
            "hp_pct": 0.0 if p.fainted else float(p.current_hp_fraction or 0.0),
            "status": st,
            "moves": [clean_id(m.id) for m in (p.moves or {}).values()],
        }

    state = {
        "format": "gen1ou",
        "player_active_pokemon": me_dict,
        "opponent_active_pokemon": opp_dict,
        "available_switches": switches_list,
        "opponent_prev_move": opp_prev,
        "opponents_remaining": opp_alive,
        "forced_switch": forced,
        "battle_won": bool(battle.won),
        "battle_lost": bool(battle.lost),
    }
    return state, seen_opp


BOXED_RE = re.compile(r"\\boxed\{\s*([^{}]+?)\s*\}", re.IGNORECASE)
ACTION_TAG_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)


def parse_action(response_text: str, legal_actions: Sequence[str]) -> Tuple[Optional[str], bool]:
    """Parse model output into a legal action string.

    Primary format: \\boxed{move: psychic} (native Halo RLVR accuracy grader).
    Fallback: <action>...</action> or trailing action text.
    Returns (matched_action, is_strict_format).
    """
    legal_map = {a.lower(): a for a in legal_actions}
    bare_map = {a.split(":", 1)[1].strip().lower(): a for a in legal_actions if ":" in a}

    # Check last \boxed{...} first (matches Halo's built-in accuracy reward)
    boxed_matches = BOXED_RE.findall(response_text or "")
    if boxed_matches:
        raw = boxed_matches[-1].strip().lower()
        if ":" in raw:
            kind, target = raw.split(":", 1)
            norm = f"{kind.strip()}: {clean_id(target)}"
            if norm in legal_map:
                return legal_map[norm], True
        cid = clean_id(raw)
        if cid in bare_map:
            return bare_map[cid], False

    m = ACTION_TAG_RE.search(response_text or "")
    if m:
        raw = m.group(1).strip().lower()
        if ":" in raw:
            kind, target = raw.split(":", 1)
            norm = f"{kind.strip()}: {clean_id(target)}"
            if norm in legal_map:
                return legal_map[norm], False
        cid = clean_id(raw)
        if cid in bare_map:
            return bare_map[cid], False

    # Fallback: scan last 200 chars for any exact legal action string
    tail = (response_text or "")[-200:].lower()
    for a_low, a_orig in legal_map.items():
        if a_low in tail:
            return a_orig, False
    for b_low, a_orig in bare_map.items():
        if re.search(rf"\b{re.escape(b_low)}\b", tail):
            return a_orig, False
    return None, False
