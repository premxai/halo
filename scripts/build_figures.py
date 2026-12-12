"""Generate publication-grade SVG + PNG figures for the White Circle Halo competition writeup.

Follows Qualia plotting conventions: consistent semantic theme colors via `qualia.colors`,
`qualia.style(fig)` + `qualia.save_figure(fig, ...)` for sidecar value capture, full `[0, 100%]`
percentage axes, Wilson 95% confidence intervals, and non-overlapping horizontal labels.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import qualia
from qualia import colors

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def wilson_ci(wins: float, n: int, z: float = 1.96):
    if n <= 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0


def save_both(fig, stem: str):
    qualia.style(fig)
    qualia.save_figure(fig, str(FIG_DIR / f"{stem}.svg"))
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.svg and .png")


def build_fig1_scaling():
    """Figure 1: Data scaling of factually verified <think> Halo SFT (0k -> 20k -> 45k -> 80k)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)

    # Panel A: Offline 1450+ Elo Grandmaster Decision Accuracy (200-turn fixed shard; 0k = Base)
    x_k = np.array([0, 20, 45, 80])
    gm_top1 = np.array([19.0, 45.5, 51.5, 52.0])
    gm_move = np.array([24.0, 54.3, 59.7, 56.6])
    gm_switch = np.array([9.9, 29.6, 36.6, 43.7])

    ax1.plot(x_k, gm_top1, "-o", color=colors.theme_blue, linewidth=2.4, markersize=7, label="Top-1 GM Action Acc")
    ax1.plot(x_k, gm_move, "--s", color=colors.theme_teal if hasattr(colors, "theme_teal") else colors.theme_cyan, linewidth=1.8, markersize=6, label="Move Accuracy")
    ax1.plot(x_k, gm_switch, "-.^", color=colors.theme_orange, linewidth=2.2, markersize=7, label="Switch Accuracy")

    # Frontier reference line (Gemini 3 Flash = 43.0% on identical 200-turn split)
    ax1.axhline(43.0, color=colors.theme_purple, linestyle=":", linewidth=1.6, label="Gemini 3 Flash (43.0%)")

    offsets_top1 = [(14, -10), (0, -14), (0, -14), (0, -14)]
    for xi, yi, (ox, oy) in zip(x_k, gm_top1, offsets_top1):
        ax1.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(ox, oy),
                     ha="center", fontsize=8.3, fontweight="bold", color=colors.theme_blue)
    offsets_sw = [(12, -11), (0, -14), (0, -14), (0, -14)]
    for xi, yi, (ox, oy) in zip(x_k, gm_switch, offsets_sw):
        ax1.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(ox, oy),
                     ha="center", fontsize=8.0, color=colors.theme_orange)

    ax1.set_title("A. Held-Out 1450+ Elo GM Accuracy (n=200)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Verified <think> Halo SFT Training Turns (thousands)")
    ax1.set_ylabel("Exact Match Accuracy (%)")
    ax1.set_xlim(-5, 88)
    ax1.set_ylim(0, 100)
    ax1.set_xticks([0, 20, 45, 80])
    ax1.set_xticklabels(["0k\n(Base)", "20k", "45k", "80k"])
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel B: Live 140-Battle Showdown Win Rates (20k -> 45k -> 80k)
    x_live = np.array([20, 45, 80])
    max_p = np.array([82.5, 82.5, 87.5])
    simp = np.array([72.5, 82.5, 77.5])
    gen1 = np.array([55.0, 47.5, 67.5])
    agg140 = np.array([94 / 140 * 100, 99 / 140 * 100, 105 / 140 * 100])

    # Include Base vs SimpleHeuristics (10.0%, n=20) as distinct open marker at x=0
    ax2.scatter([0], [10.0], marker="o", s=65, facecolors="none", edgecolors=colors.theme_gray,
                linewidths=2.0, zorder=5, label="Base vs SimpleHeur (10.0%, n=20)")
    ax2.annotate("10.0%", (0, 10.0), textcoords="offset points", xytext=(8, 4), fontsize=8.0, color=colors.theme_gray)

    ax2.plot(x_live, agg140, "-D", color=colors.theme_blue, linewidth=2.6, markersize=7, label="140-Battle Suite Total")
    ax2.plot(x_live, max_p, "--s", color=colors.theme_green, linewidth=1.8, markersize=6, label="vs MaxBasePower (n=40)")
    ax2.plot(x_live, simp, ":o", color=colors.theme_purple, linewidth=1.8, markersize=6, label="vs SimpleHeuristics (n=40)")
    ax2.plot(x_live, gen1, "-.^", color=colors.theme_orange, linewidth=2.2, markersize=7, label="vs Gen1Heuristics (n=40)")

    offsets_agg = [(-2, -14), (0, -14), (-16, 8)]
    for xi, yi, (ox, oy) in zip(x_live, agg140, offsets_agg):
        ax2.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(ox, oy),
                     ha="center", fontsize=8.3, fontweight="bold", color=colors.theme_blue)
    ax2.annotate("67.5%", (80, 67.5), textcoords="offset points", xytext=(0, -14),
                 ha="center", fontsize=8.3, fontweight="bold", color=colors.theme_orange)
    ax2.annotate("87.5%", (80, 87.5), textcoords="offset points", xytext=(-4, 7),
                 ha="center", fontsize=8.0, color=colors.theme_green)

    ax2.set_title("B. Live Gen 1 OU Showdown Win Rates", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Verified <think> Halo SFT Training Turns (thousands)")
    ax2.set_ylabel("Live Win Rate (%)")
    ax2.set_xlim(-5, 88)
    ax2.set_ylim(0, 100)
    ax2.set_xticks([0, 20, 45, 80])
    ax2.set_xticklabels(["0k\n(Base)", "20k", "45k", "80k"])
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True)

    fig.suptitle("Scaling Verified <think> Halo SFT on Ministral-3-8B in Gen 1 OU", fontsize=11.5, fontweight="bold")
    save_both(fig, "fig1_scaling_curve")


def build_fig2_ablation():
    """Figure 2: Six-way post-training method ablation showing why negative-gradient RL hurts mixed-strategy Gen 1 OU."""
    methods = [
        "Halo SFT 80k (Champion)",
        "Halo SFT 45k",
        "Positive-Only ReST-EM (from 45k)",
        "Halo SFT 20k",
        "Halo SMPO (ref-free, from 20k)",
        "Offline GRPO-DAPO (Battle RL)",
        "Offline GRPO-DAPO (1-Turn RL)",
    ]
    # Live win rates (%): Gen1Heuristics (n=40), SimpleHeuristics (n=40), Gemini 3 Flash (n=20)
    gen1_wr = [67.5, 47.5, 55.0, 55.0, 27.5, 32.5, 25.0]
    simp_wr = [77.5, 82.5, 80.0, 72.5, 62.5, 50.0, 60.0]
    gem_wr = [60.0, 70.0, 55.0, 50.0, 25.0, 25.0, 30.0]
    # Average fallback rate (%) across the live heuristic suite
    fb_rate = [0.09, 0.25, 0.35, 0.25, 0.90, 0.88, 3.80]

    bar_colors = [
        colors.theme_blue,
        colors.theme_blue,
        colors.theme_green,
        colors.theme_blue,
        colors.theme_orange,
        colors.theme_red,
        colors.theme_red,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True)

    y = np.arange(len(methods))[::-1]
    h = 0.25

    ax1.barh(y + h, simp_wr, height=h, color=colors.theme_purple, alpha=0.88, label="vs SimpleHeuristics (n=40)")
    ax1.barh(y, gen1_wr, height=h, color=colors.theme_blue, alpha=0.92, label="vs Gen1Heuristics (n=40)")
    ax1.barh(y - h, gem_wr, height=h, color=colors.theme_orange, alpha=0.90, label="vs Gemini 3 Flash (n=20)")

    for yi, sv, gv, mv in zip(y, simp_wr, gen1_wr, gem_wr):
        ax1.text(sv + 1.2, yi + h, f"{sv:.1f}%", va="center", fontsize=7.5)
        ax1.text(gv + 1.2, yi, f"{gv:.1f}%", va="center", fontsize=7.5, fontweight="bold")
        ax1.text(mv + 1.2, yi - h, f"{mv:.1f}%", va="center", fontsize=7.5)

    ax1.axvline(50.0, color=colors.theme_gray, linestyle="--", linewidth=1.0, alpha=0.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(methods, fontsize=8.8)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Live Gen 1 OU Win Rate (%)")
    ax1.set_title("A. Live Win Rate Across 6 Post-Training Paradigms", fontsize=10.2, fontweight="bold", pad=22)
    ax1.grid(True, axis="x", alpha=0.25)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.6, frameon=False)

    # Panel B: Illegal Fallback Rate (%)
    ax2.barh(y, fb_rate, height=0.55, color=bar_colors, alpha=0.9)
    for yi, fv in zip(y, fb_rate):
        ax2.text(fv + 0.08, yi, f"{fv:.2f}%", va="center", fontsize=8.2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(methods))
    ax2.set_xlim(0, 4.6)
    ax2.set_xlabel("Illegal Action Fallback Rate (%) — Lower is Better")
    ax2.set_title("B. Format & Action Legality Cost", fontsize=10.2, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.25)

    fig.suptitle("Positive-Only Objectives vs. Negative-Gradient RL/SMPO on Ministral-3-8B", fontsize=11.3, fontweight="bold")
    save_both(fig, "fig2_method_ablation")


def build_fig3_frontier(nebius_results: dict | None = None, worldtop4_results: dict | None = None):
    """Figure 3: 8B Halo Champion vs Frontier & Large Open-Weight LLMs (18 Offline + 12 Live LLMs, n=229)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.8), constrained_layout=True)

    # Panel A: Held-out 1450+ Elo Grandmaster Decision Accuracy across all 18 models tested
    off_rows = [
        ("Halo Ministral-3-8B (sft80k, 3-seed)", 53.5, colors.theme_blue),
        ("Halo Ministral-3-8B (sft45k)", 51.5, colors.theme_blue),
        ("Gemini 3 Flash", 43.0, colors.theme_purple),
        ("Gemini 4 Neon (World #3)", 42.5, colors.theme_orange),
        ("GPT-6.2 Sol (OpenAI Top)", 39.0, colors.theme_orange),
        ("Gemma-3-27B (Teacher)", 36.5, colors.theme_purple),
        ("GPT-4.1", 34.5, colors.theme_purple),
        ("DeepSeek-V4-Pro (1536 tok)", 34.0, colors.theme_purple),
        ("Qwen3-30B-A3B", 30.0, colors.theme_purple),
        ("Claude Sonnet 5.5", 27.5, colors.theme_purple),
        ("Kimi-K3.1-Pro (1536 tok)", 26.5, colors.theme_purple),
        ("Hermes-4-405B", 25.5, colors.theme_purple),
        ("DeepSeek-V3 (671B)", 24.0, colors.theme_purple),
        ("GLM-5.4 (1536 tok)", 22.5, colors.theme_purple),
        ("GPT-4.1-mini", 19.5, colors.theme_purple),
        ("Base Ministral-3-8B (3-seed)", 15.2, colors.theme_gray),
        ("Claude Fable 5.2 (World #1, 1k tok)", 12.5, colors.theme_orange),
        ("Claude Opus 5.5 (World #3R, 1k tok)", 6.5, colors.theme_orange),
    ]
    labels_a = [r[0] for r in off_rows][::-1]
    vals_a = [r[1] for r in off_rows][::-1]
    cols_a = [r[2] for r in off_rows][::-1]

    ya = np.arange(len(labels_a))
    ax1.barh(ya, vals_a, height=0.68, color=cols_a, alpha=0.92)
    for yi, v in zip(ya, vals_a):
        ax1.text(v + 0.9, yi, f"{v:.1f}%", va="center", fontsize=7.8,
                 fontweight="bold" if v >= 50 else "normal")
    ax1.set_yticks(ya)
    ax1.set_yticklabels(labels_a, fontsize=7.9)
    ax1.set_xlim(0, 68)
    ax1.set_xlabel("Top-1 Grandmaster Action Agreement (%)")
    ax1.set_title("A. Held-Out 1450+ Elo GM Benchmark (18 Models)", fontsize=10.0, fontweight="bold")
    ax1.grid(True, axis="x", alpha=0.25)

    # Panel B: Live Head-to-Head Showdown Win Rates across ALL 12 live LLMs (n=229)
    h2h = [
        ("vs GPT-4.1-mini (19W–1L, sft45k)", 19, 20, "OpenRouter"),
        ("vs DeepSeek-V3 671B (18W–2L, sft45k)", 18, 20, "OpenRouter"),
        ("vs Base Ministral-3-8B (18W–2L, sft45k)", 18, 20, "Local Base"),
        ("vs Gemini 3 Flash (39W–19L–2T, 60g)", 39, 60, "OpenRouter"),
    ]
    if nebius_results:
        pretty = {
            "deepseek_v4_pro": "DeepSeek-V4-Pro",
            "hermes_4_405b": "Hermes-4-405B",
            "gemma_3_27b": "Gemma-3-27B (Teacher)",
            "qwen3_30b_a3b": "Qwen3-30B-A3B",
        }
        for key, name in pretty.items():
            if key in nebius_results:
                d = nebius_results[key]
                w, l, t, n = d["wins"], d["losses"], d.get("ties", 0), d["n_battles"]
                rec = f"{w}W–{l}L" + (f"–{t}T" if t else "")
                h2h.append((f"vs {name} ({rec}, sft80k)", w, n, "Nebius"))
    if worldtop4_results:
        pretty_wt = {
            "claude_fable_5_2": "Claude Fable 5.2 (#1)",
            "claude_opus_5_5": "Claude Opus 5.5 (#3R)",
            "gemini_4_neon": "Gemini 4 Neon (#3)",
            "gpt_6_2_sol": "GPT-6.2 Sol",
        }
        for key, name in pretty_wt.items():
            if key in worldtop4_results:
                d = worldtop4_results[key]
                w, l, t, n = d["wins"], d["losses"], d.get("ties", 0), d["n_battles"]
                rec = f"{w}W–{l}L" + (f"–{t}T" if t else "")
                h2h.append((f"vs {name} ({rec}, sft80k)", w, n, "WorldTop4"))

    h2h.sort(key=lambda r: (r[1] / max(1, r[2]), r[2]), reverse=True)
    labels_b = [r[0] for r in h2h][::-1]
    rates_b = [r[1] / r[2] * 100.0 for r in h2h][::-1]
    lows, highs = [], []
    for _, w, n, _ in h2h[::-1]:
        lo, hi = wilson_ci(w, n)
        lows.append(max(0.0, w / n * 100.0 - lo))
        highs.append(max(0.0, hi - w / n * 100.0))
    col_map = {
        "WorldTop4": colors.theme_orange,
        "Nebius": colors.theme_blue,
        "OpenRouter": colors.theme_green,
        "Local Base": colors.theme_gray,
    }
    cols_b = [col_map[r[3]] for r in h2h[::-1]]

    from matplotlib.patches import Patch
    yb = np.arange(len(labels_b))
    ax2.barh(yb, rates_b, height=0.64, color=cols_b, alpha=0.90)
    ax2.errorbar(rates_b, yb, xerr=[lows, highs], fmt="none", ecolor="black", elinewidth=1.0, capsize=2.8, alpha=0.75)
    ax2.axvline(50.0, color=colors.theme_gray, linestyle="--", linewidth=1.1, alpha=0.7)
    for yi, r in zip(yb, rates_b):
        ax2.text(r + highs[yi] + 2.0, yi, f"{r:.1f}%", va="center", fontsize=8.0, fontweight="bold")
    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels_b, fontsize=8.0)
    ax2.set_xlim(0, 122)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Halo 8B Head-to-Head Win Rate (% ± 95% Wilson CI)")
    ax2.set_title("B. Live Head-to-Head Showdown Arena (12 LLMs, n=229)", fontsize=10.0, fontweight="bold", pad=36)
    ax2.legend(
        handles=[
            Patch(facecolor=colors.theme_orange, label="llm-stats World Top-4"),
            Patch(facecolor=colors.theme_blue, label="Nebius Flagships"),
            Patch(facecolor=colors.theme_green, label="OpenRouter Frontier"),
            Patch(facecolor=colors.theme_gray, label="Local Base"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.6, frameon=False,
    )
    ax2.grid(True, axis="x", alpha=0.25)

    fig.suptitle("8B Halo-Trained Ministral-3-8B vs. 18 Offline & 12 Live Frontier / Open-Weight LLMs", fontsize=11.3, fontweight="bold")
    save_both(fig, "fig3_frontier_showdown")


if __name__ == "__main__":
    build_fig1_scaling()
    build_fig2_ablation()
    neb_path = Path("results/nebius_gauntlet_sft80k.json")
    neb = json.loads(neb_path.read_text()) if neb_path.exists() else None
    wt4_path = Path("results/worldtop4_gauntlet_sft80k.json")
    wt4 = json.loads(wt4_path.read_text()) if wt4_path.exists() else None
    build_fig3_frontier(neb, wt4)
