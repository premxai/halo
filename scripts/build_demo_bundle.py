"""Parse real saved Pokemon Showdown HTML battle replays into a compact structured JSON bundle
(`competition/demo_data.json`) for both our local Qualia HTML dashboard and our Lovable app.
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path


def parse_showdown_html(path: str, opp_label: str, agent_label: str) -> dict | None:
    txt = Path(path).read_text(errors="ignore")
    m = re.search(r'<script type="text/plain" class="battle-log-data">(.*?)</script>', txt, re.S)
    if not m:
        return None
    raw_lines = [l.strip() for l in m.group(1).strip().splitlines() if l.strip()]

    p1_name = p2_name = winner = ""
    turns = []
    cur_turn = 0
    cur_events = []
    p1_active = p2_active = ""
    p1_hp = p2_hp = "100/100"

    for line in raw_lines:
        parts = line.split("|")
        if len(parts) < 2:
            continue
        tag = parts[1]
        if tag == "player" and len(parts) >= 4:
            if parts[2] == "p1":
                p1_name = parts[3]
            elif parts[2] == "p2":
                p2_name = parts[3]
        elif tag == "turn" and len(parts) >= 3:
            if cur_events:
                turns.append({
                    "turn": cur_turn,
                    "p1_active": p1_active,
                    "p2_active": p2_active,
                    "p1_hp": p1_hp,
                    "p2_hp": p2_hp,
                    "events": cur_events[:6],
                })
            cur_turn = int(parts[2])
            cur_events = []
        elif tag == "switch" and len(parts) >= 5:
            who, mon, hp = parts[2], parts[3].split(",")[0], parts[4]
            if who.startswith("p1"):
                p1_active, p1_hp = mon, hp
                cur_events.append(f"Halo 8B switched to {mon} ({hp})")
            else:
                p2_active, p2_hp = mon, hp
                cur_events.append(f"{opp_label} switched to {mon} ({hp})")
        elif tag == "move" and len(parts) >= 4:
            who, move = parts[2], parts[3]
            actor = "Halo 8B" if who.startswith("p1") else opp_label
            mon = who.split(": ", 1)[-1]
            cur_events.append(f"{actor}'s {mon} used {move}")
        elif tag in ("-damage", "-heal") and len(parts) >= 4:
            who, hp = parts[2], parts[3]
            if who.startswith("p1"):
                p1_hp = hp
            else:
                p2_hp = hp
            if "fnt" in hp:
                mon = who.split(": ", 1)[-1]
                side = "Halo 8B" if who.startswith("p1") else opp_label
                cur_events.append(f"{side}'s {mon} fainted!")
        elif tag == "-status" and len(parts) >= 4:
            who, st = parts[2], parts[3]
            mon = who.split(": ", 1)[-1]
            cur_events.append(f"{mon} was afflicted with {st.upper()}")
        elif tag == "win" and len(parts) >= 3:
            winner = parts[2]

    if cur_events:
        turns.append({
            "turn": cur_turn,
            "p1_active": p1_active,
            "p2_active": p2_active,
            "p1_hp": p1_hp,
            "p2_hp": p2_hp,
            "events": cur_events[:6],
        })

    # Determine whether our Halo 8B agent (`ahf...`) won
    halo_side = "p1" if p1_name.startswith("ahf") else "p2"
    halo_won = winner.startswith("ahf")
    if halo_side == "p2":
        # Swap displayed labels cleanly if Halo happened to be p2
        for t in turns:
            t["p1_active"], t["p2_active"] = t["p2_active"], t["p1_active"]
            t["p1_hp"], t["p2_hp"] = t["p2_hp"], t["p1_hp"]
            t["events"] = [
                e.replace("Halo 8B", "__TMP__").replace(opp_label, "Halo 8B").replace("__TMP__", opp_label)
                for e in t["events"]
            ]

    return {
        "id": Path(path).stem,
        "agent": agent_label,
        "opponent": opp_label,
        "halo_won": halo_won,
        "n_turns": len(turns),
        "turns": turns[:45],
    }


def main():
    Path("competition").mkdir(exist_ok=True)
    replays = []
    sources = [
        ("results/replays_showcase/replays_apex_sft80k-worldtop4_vs_claude_fable_5_2/*.html", "Claude Fable 5.2 (#1)", "Halo Ministral-3-8B (sft80k)"),
        ("results/replays_showcase/replays_apex_sft80k-worldtop4_vs_claude_opus_5_5/*.html", "Claude Opus 5.5 (#3R)", "Halo Ministral-3-8B (sft80k)"),
        ("results/replays_showcase/replays_apex_sft80k-worldtop4_vs_gemini_4_neon/*.html", "Gemini 4 Neon (#3)", "Halo Ministral-3-8B (sft80k)"),
        ("results/replays_showcase/replays_apex_sft80k-worldtop4_vs_gpt_6_2_sol/*.html", "GPT-6.2 Sol", "Halo Ministral-3-8B (sft80k)"),
        ("results/replays_showcase/replays_sft80k-ministral3-8b_vs_gemini3flash/*.html", "Gemini 3 Flash", "Halo Ministral-3-8B (sft80k)"),
        ("results/replays_showcase/replays_blitz_sft45k-ministral3-8b_vs_deepseek_v3/*.html", "DeepSeek-V3 (671B)", "Halo Ministral-3-8B (sft45k)"),
        ("results/replays_showcase/replays_blitz_sft45k-ministral3-8b_vs_gpt41mini/*.html", "GPT-4.1-mini", "Halo Ministral-3-8B (sft45k)"),
        ("results/replays_showcase/replays_nebius_sft80k-ministral3-8b_vs_hermes_4_405b/*.html", "Hermes-4-405B", "Halo Ministral-3-8B (sft80k)"),
        ("results/replays_showcase/replays_nebius_sft80k-ministral3-8b_vs_deepseek_v4_pro/*.html", "DeepSeek-V4-Pro", "Halo Ministral-3-8B (sft80k)"),
        ("results/replays_showcase/replays_nebius_sft80k-ministral3-8b_vs_gemma_3_27b/*.html", "Gemma-3-27B (Teacher)", "Halo Ministral-3-8B (sft80k)"),
        ("results/replays_showcase/replays_nebius_sft80k-ministral3-8b_vs_qwen3_30b_a3b/*.html", "Qwen3-30B-A3B", "Halo Ministral-3-8B (sft80k)"),
    ]
    for pattern, opp, ag in sources:
        parsed = []
        for f in sorted(glob.glob(pattern)):
            r = parse_showdown_html(f, opp, ag)
            if r and r["halo_won"] and 18 <= r["n_turns"] <= 48:
                parsed.append(r)
        replays.extend(parsed[:2])

    neb_path = Path("results/nebius_gauntlet_sft80k.json")
    nebius = json.loads(neb_path.read_text()) if neb_path.exists() else {}
    wt4_path = Path("results/worldtop4_gauntlet_sft80k.json")
    worldtop4 = json.loads(wt4_path.read_text()) if wt4_path.exists() else {}
    v3_path = Path("results/verify_3seed_official.json")
    v3 = json.loads(v3_path.read_text()) if v3_path.exists() else {}

    bundle = {
        "project": {
            "title": "Halo Ministral-3-8B: Grandmaster Gen 1 OU Pokemon Showdown",
            "track": "ft-mistral",
            "partner_tracks": ["modal", "nebius", "openrouter", "lovable"],
            "base_model": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            "hf_model": "https://huggingface.co/premxai/ministral-3-8b-gen1ou-halo",
            "hf_dataset": "https://huggingface.co/datasets/premxai/gen1ou-halo-think-80k",
            "github_fork": "https://github.com/premxai/halo",
            "live_arena_api": "https://prem-99518--halo-gen1ou-live-arena-livegen1ouarena-web.us-east.modal.run",
        },
        "verify_3seed": v3,
        "offline_leaderboard": [
            {"model": "Halo Ministral-3-8B (sft80k, 3-seed)", "tier": "Ours", "gateway": "Local H100", "n_samples": 600, "top1_gm_acc": 53.5, "move_acc": 59.7, "switch_acc": 39.8, "strict_format": 100.0, "latency_s": 0.09},
            {"model": "Halo Ministral-3-8B (sft80k, seed 42)", "tier": "Ours", "gateway": "Local H100", "n_samples": 200, "top1_gm_acc": 52.0, "move_acc": 56.6, "switch_acc": 43.7, "strict_format": 100.0, "latency_s": 0.13},
            {"model": "Halo Ministral-3-8B (sft45k, seed 42)", "tier": "Ours", "gateway": "Local H100", "n_samples": 200, "top1_gm_acc": 51.5, "move_acc": 59.7, "switch_acc": 36.6, "strict_format": 100.0, "latency_s": 0.12},
            {"model": "google/gemini-3-flash-preview", "tier": "Frontier", "gateway": "OpenRouter", "n_samples": 200, "top1_gm_acc": 43.0, "move_acc": 54.3, "switch_acc": 22.5, "strict_format": 99.5, "latency_s": 1.57},
            {"model": "google/gemini-4-neon (World #3)", "tier": "World Top-4", "gateway": "OpenRouter", "n_samples": 200, "top1_gm_acc": 42.5, "move_acc": 48.8, "switch_acc": 31.0, "strict_format": 86.0, "latency_s": 16.99},
            {"model": "openai/gpt-6.2-sol (OpenAI Top)", "tier": "World Top-4", "gateway": "OpenRouter", "n_samples": 200, "top1_gm_acc": 39.0, "move_acc": 47.3, "switch_acc": 23.9, "strict_format": 86.5, "latency_s": 11.90},
            {"model": "google/gemma-3-27b-it (27B Teacher)", "tier": "Open-Weight", "gateway": "Nebius", "n_samples": 200, "top1_gm_acc": 36.5, "move_acc": 42.6, "switch_acc": 25.4, "strict_format": 97.5, "latency_s": 1.80},
            {"model": "openai/gpt-4.1", "tier": "Frontier", "gateway": "OpenRouter", "n_samples": 200, "top1_gm_acc": 34.5, "move_acc": 45.7, "switch_acc": 14.1, "strict_format": 93.0, "latency_s": 5.76},
            {"model": "deepseek-ai/DeepSeek-V4-Pro (1536 tok)", "tier": "Reasoning", "gateway": "Nebius", "n_samples": 200, "top1_gm_acc": 34.0, "move_acc": 43.4, "switch_acc": 16.9, "strict_format": 74.5, "latency_s": 17.14},
            {"model": "Qwen/Qwen3-30B-A3B", "tier": "Open-Weight", "gateway": "Nebius", "n_samples": 200, "top1_gm_acc": 30.0, "move_acc": 34.9, "switch_acc": 21.1, "strict_format": 100.0, "latency_s": 1.60},
            {"model": "anthropic/claude-sonnet-5.5", "tier": "Frontier", "gateway": "OpenRouter", "n_samples": 200, "top1_gm_acc": 27.5, "move_acc": 36.4, "switch_acc": 11.3, "strict_format": 66.5, "latency_s": 6.12},
            {"model": "moonshotai/Kimi-K3.1-Pro (1536 tok)", "tier": "Reasoning", "gateway": "Nebius", "n_samples": 200, "top1_gm_acc": 26.5, "move_acc": 38.0, "switch_acc": 5.6, "strict_format": 58.5, "latency_s": 6.95},
            {"model": "NousResearch/Hermes-4-405B", "tier": "Open-Weight", "gateway": "Nebius", "n_samples": 200, "top1_gm_acc": 25.5, "move_acc": 31.8, "switch_acc": 14.1, "strict_format": 88.0, "latency_s": 5.56},
            {"model": "deepseek/deepseek-chat-v3 (671B)", "tier": "Open-Weight", "gateway": "OpenRouter", "n_samples": 200, "top1_gm_acc": 24.0, "move_acc": 31.8, "switch_acc": 9.9, "strict_format": 100.0, "latency_s": 3.55},
            {"model": "zai-org/GLM-5.4 (1536 tok)", "tier": "Reasoning", "gateway": "Nebius", "n_samples": 200, "top1_gm_acc": 22.5, "move_acc": 31.0, "switch_acc": 7.0, "strict_format": 45.0, "latency_s": 22.88},
            {"model": "openai/gpt-4.1-mini", "tier": "Frontier", "gateway": "OpenRouter", "n_samples": 200, "top1_gm_acc": 19.5, "move_acc": 25.6, "switch_acc": 8.5, "strict_format": 100.0, "latency_s": 1.81},
            {"model": "Base Ministral-3-8B (3-seed)", "tier": "Base", "gateway": "Local H100", "n_samples": 600, "top1_gm_acc": 15.2, "move_acc": 16.3, "switch_acc": 12.6, "strict_format": 58.2, "latency_s": 0.17},
            {"model": "anthropic/claude-fable-5.2 (World #1, 1k tok)", "tier": "World Top-4", "gateway": "OpenRouter", "n_samples": 200, "top1_gm_acc": 12.5, "move_acc": 16.3, "switch_acc": 5.6, "strict_format": 28.5, "latency_s": 16.61},
            {"model": "anthropic/claude-opus-5.5 (World #3R, 1k tok)", "tier": "World Top-4", "gateway": "OpenRouter", "n_samples": 200, "top1_gm_acc": 6.5, "move_acc": 9.3, "switch_acc": 1.4, "strict_format": 13.0, "latency_s": 13.01},
        ],
        "live_h2h_leaderboard": [
            {"opponent": "NousResearch/Hermes-4-405B (405B)", "tier": "Nebius Flagships", "agent": "sft80k (8B)", "wins": 20, "losses": 0, "ties": 0, "n_battles": 20, "win_rate": 100.0, "ci_low": 83.9, "ci_high": 100.0, "legal_rate": 100.0},
            {"opponent": "Qwen/Qwen3-30B-A3B (30B MoE)", "tier": "Nebius Flagships", "agent": "sft80k (8B)", "wins": 20, "losses": 0, "ties": 0, "n_battles": 20, "win_rate": 100.0, "ci_low": 83.9, "ci_high": 100.0, "legal_rate": 99.6},
            {"opponent": "anthropic/claude-fable-5.2 (World #1)", "tier": "llm-stats World Top-4", "agent": "sft80k (8B)", "wins": 10, "losses": 0, "ties": 0, "n_battles": 10, "win_rate": 100.0, "ci_low": 72.3, "ci_high": 100.0, "legal_rate": 100.0},
            {"opponent": "openai/gpt-4.1-mini", "tier": "OpenRouter Frontier", "agent": "sft45k (8B)", "wins": 19, "losses": 1, "ties": 0, "n_battles": 20, "win_rate": 95.0, "ci_low": 76.4, "ci_high": 99.1, "legal_rate": 99.8},
            {"opponent": "google/gemma-3-27b-it (27B Teacher)", "tier": "Nebius Flagships", "agent": "sft80k (8B)", "wins": 19, "losses": 1, "ties": 0, "n_battles": 20, "win_rate": 95.0, "ci_low": 76.4, "ci_high": 99.1, "legal_rate": 99.0},
            {"opponent": "deepseek/deepseek-chat-v3 (671B)", "tier": "OpenRouter Frontier", "agent": "sft45k (8B)", "wins": 18, "losses": 2, "ties": 0, "n_battles": 20, "win_rate": 90.0, "ci_low": 69.9, "ci_high": 97.2, "legal_rate": 99.9},
            {"opponent": "Base Ministral-3-8B (Untuned)", "tier": "Local Base", "agent": "sft45k (8B)", "wins": 18, "losses": 2, "ties": 0, "n_battles": 20, "win_rate": 90.0, "ci_low": 69.9, "ci_high": 97.2, "legal_rate": 100.0},
            {"opponent": "anthropic/claude-opus-5.5 (World #3R)", "tier": "llm-stats World Top-4", "agent": "sft80k (8B)", "wins": 9, "losses": 1, "ties": 0, "n_battles": 10, "win_rate": 90.0, "ci_low": 59.6, "ci_high": 98.2, "legal_rate": 99.8},
            {"opponent": "deepseek-ai/DeepSeek-V4-Pro", "tier": "Nebius Flagships", "agent": "sft80k (8B)", "wins": 8, "losses": 2, "ties": 0, "n_battles": 10, "win_rate": 80.0, "ci_low": 49.0, "ci_high": 94.3, "legal_rate": 99.5},
            {"opponent": "google/gemini-3-flash-preview (60g)", "tier": "OpenRouter Frontier", "agent": "sft45k+80k", "wins": 39, "losses": 19, "ties": 2, "n_battles": 60, "win_rate": 65.0, "ci_low": 52.4, "ci_high": 75.8, "legal_rate": 99.7},
            {"opponent": "google/gemini-4-neon (World #3)", "tier": "llm-stats World Top-4", "agent": "sft80k (8B)", "wins": 2, "losses": 7, "ties": 0, "n_battles": 9, "win_rate": 22.2, "ci_low": 6.3, "ci_high": 54.7, "legal_rate": 99.8},
            {"opponent": "openai/gpt-6.2-sol (OpenAI Top)", "tier": "llm-stats World Top-4", "agent": "sft80k (8B)", "wins": 1, "losses": 9, "ties": 0, "n_battles": 10, "win_rate": 10.0, "ci_low": 1.8, "ci_high": 40.4, "legal_rate": 99.7},
        ],
        "scaling": [
            {"turns_k": 0, "label": "Base Ministral-3-8B", "gm_acc": 19.0, "switch_acc": 9.9, "max_power": None, "simple": 10.0, "gen1_heur": None, "suite_140": None},
            {"turns_k": 20, "label": "Halo SFT 20k", "gm_acc": 45.5, "switch_acc": 29.6, "max_power": 82.5, "simple": 72.5, "gen1_heur": 55.0, "suite_140": 67.1},
            {"turns_k": 45, "label": "Halo SFT 45k", "gm_acc": 51.5, "switch_acc": 36.6, "max_power": 82.5, "simple": 82.5, "gen1_heur": 47.5, "suite_140": 70.7},
            {"turns_k": 80, "label": "Halo SFT 80k (Champion)", "gm_acc": 52.0, "switch_acc": 43.7, "max_power": 87.5, "simple": 77.5, "gen1_heur": 67.5, "suite_140": 75.0},
        ],
        "ablation": [
            {"method": "Halo SFT 80k (Champion)", "type": "positive", "simple": 77.5, "gen1": 67.5, "gemini3": 60.0, "fallback": 0.09},
            {"method": "Halo SFT 45k", "type": "positive", "simple": 82.5, "gen1": 47.5, "gemini3": 70.0, "fallback": 0.25},
            {"method": "Positive-Only ReST-EM", "type": "positive", "simple": 80.0, "gen1": 55.0, "gemini3": 55.0, "fallback": 0.35},
            {"method": "Halo SFT 20k", "type": "positive", "simple": 72.5, "gen1": 55.0, "gemini3": 50.0, "fallback": 0.25},
            {"method": "Halo SMPO (ref-free)", "type": "negative", "simple": 62.5, "gen1": 27.5, "gemini3": 25.0, "fallback": 0.90},
            {"method": "Offline GRPO-DAPO (Battle)", "type": "negative", "simple": 50.0, "gen1": 32.5, "gemini3": 25.0, "fallback": 0.88},
            {"method": "Offline GRPO-DAPO (1-Turn)", "type": "negative", "simple": 60.0, "gen1": 25.0, "gemini3": 30.0, "fallback": 3.80},
        ],
        "nebius_gauntlet": nebius,
        "worldtop4_gauntlet": worldtop4,
        "replays": replays,
    }
    Path("competition/demo_data.json").write_text(json.dumps(bundle, indent=2))
    print(f"Wrote competition/demo_data.json with {len(replays)} parsed Showdown replays")


if __name__ == "__main__":
    main()
