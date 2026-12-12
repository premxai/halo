"""Generate 4 crisp 1600x900 (16:9 X-native) high-contrast visual hook cards for the 4-post X launch thread."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

OUT_DIR = Path("competition/x_cards")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPRITE_DIR = Path("competition/gen1ou_sprites")

BG = "#0B1120"
PANEL = "#111A2E"
BORDER = "#233252"
TXT = "#F8FAFC"
MUTED = "#94A3B8"
EMERALD = "#10B981"
EMERALD_SOFT = "#064E3B"
BLUE = "#38BDF8"
AMBER = "#F59E0B"
CORAL = "#F43F5E"
VIOLET = "#A78BFA"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TXT,
})


def _load_sprite(name: str, scale: int = 3) -> np.ndarray:
    im = Image.open(SPRITE_DIR / f"{name}.png").convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    return np.array(im)


def _rounded_box(ax, x, y, w, h, fc=PANEL, ec=BORDER, lw=1.5, r=0.02, zorder=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes, zorder=zorder)
    ax.add_patch(p)
    return p


def build_post1():
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top pill badge
    _rounded_box(ax, 0.05, 0.86, 0.44, 0.065, fc="#13223D", ec="#2A4370", r=0.015)
    ax.text(0.068, 0.892, "WHITE CIRCLE HALO  ·  FT-MISTRAL  ·  MINISTRAL-3-8B",
            fontsize=12.5, fontweight="bold", color=BLUE, va="center")

    # Headline
    ax.text(0.05, 0.76, "An 8B Open-Weight Model That", fontsize=34, fontweight="bold", color=TXT, va="center")
    ax.text(0.05, 0.675, "Beats Frontier LLMs at Pokémon", fontsize=34, fontweight="bold", color=EMERALD, va="center")
    ax.text(0.05, 0.595, "Post-trained with Halo on 80k verified Gen 1 OU <think> turns.\nCurrently 2–0 undefeated vs. humans — think you can beat it?",
            fontsize=15.5, color=MUTED, va="center", linespacing=1.45)

    # Pixel battle showcase box on right
    _rounded_box(ax, 0.59, 0.45, 0.36, 0.47, fc="#0F1B33", ec=EMERALD, lw=2.0, r=0.025)
    ax.text(0.77, 0.885, "LIVE PIXEL-ART ARENA  ·  GEN 1 OU", fontsize=11.5, fontweight="bold",
            color=EMERALD, ha="center", va="center")

    # Sprites inside showcase
    gengar = _load_sprite("gengar_back", scale=3)
    tauros = _load_sprite("tauros_front", scale=3)
    ax.add_artist(AnnotationBbox(OffsetImage(tauros, zoom=0.58), (0.855, 0.745), frameon=False, zorder=5))
    ax.add_artist(AnnotationBbox(OffsetImage(gengar, zoom=0.58), (0.685, 0.585), frameon=False, zorder=5))

    # Mini HUD boxes inside arena preview
    _rounded_box(ax, 0.615, 0.755, 0.165, 0.095, fc="#172544", ec="#334E80", lw=1.2, r=0.012, zorder=4)
    ax.text(0.628, 0.822, "Halo-8B · Tauros", fontsize=10.5, fontweight="bold", color=TXT, va="center", zorder=5)
    _rounded_box(ax, 0.628, 0.775, 0.138, 0.018, fc="#1E293B", ec="none", r=0.005, zorder=5)
    _rounded_box(ax, 0.628, 0.775, 0.105, 0.018, fc=EMERALD, ec="none", r=0.005, zorder=6)

    _rounded_box(ax, 0.76, 0.53, 0.165, 0.095, fc="#172544", ec="#334E80", lw=1.2, r=0.012, zorder=4)
    ax.text(0.773, 0.597, "You · Gengar", fontsize=10.5, fontweight="bold", color=TXT, va="center", zorder=5)
    _rounded_box(ax, 0.773, 0.55, 0.138, 0.018, fc="#1E293B", ec="none", r=0.005, zorder=5)
    _rounded_box(ax, 0.773, 0.55, 0.072, 0.018, fc=AMBER, ec="none", r=0.005, zorder=6)

    # Live <think> strip
    _rounded_box(ax, 0.61, 0.468, 0.32, 0.048, fc="#091325", ec="#1E3A5F", lw=1.0, r=0.01, zorder=5)
    ax.text(0.622, 0.492, "<think> Sleep Clause open — pressure with Body Slam...",
            fontsize=9.5, family="monospace", color=EMERALD, va="center", zorder=6)

    # 4 KPI Cards across bottom
    kpis = [
        ("53.5% ± 1.3%", "3-Seed GM Accuracy", "+38.3 pts (3.53× vs. Base 15.2%)", EMERALD),
        ("79.9%", "Live Win Rate vs. 12 LLMs", "183W – 44L – 2T across 229 battles", BLUE),
        ("0.09s / turn", "Local 8B Inference", "17×–190× faster than frontier APIs", VIOLET),
        ("2 – 0", "Humans vs. Halo-8B", "Undefeated so far · Public leaderboard", AMBER),
    ]
    w = 0.212
    gap = 0.0173
    for i, (val, title, sub, col) in enumerate(kpis):
        x = 0.05 + i * (w + gap)
        _rounded_box(ax, x, 0.165, w, 0.225, fc=PANEL, ec=BORDER, lw=1.6, r=0.02)
        _rounded_box(ax, x, 0.376, w, 0.014, fc=col, ec="none", r=0.005, zorder=3)
        ax.text(x + 0.016, 0.322, val, fontsize=25, fontweight="bold", color=col, va="center")
        ax.text(x + 0.016, 0.252, title, fontsize=13.5, fontweight="bold", color=TXT, va="center")
        ax.text(x + 0.016, 0.20, sub, fontsize=10.5, color=MUTED, va="center")

    # Footer CTA bar
    _rounded_box(ax, 0.05, 0.05, 0.90, 0.075, fc="#093829", ec=EMERALD, lw=1.8, r=0.018)
    ax.text(0.50, 0.0875, "PLAY LIVE & CLAIM #1 ON THE PUBLIC LEADERBOARD  →   halo-ministral.lovable.app",
            fontsize=15.5, fontweight="bold", color="#ECFDF5", ha="center", va="center")

    fig.savefig(OUT_DIR / "post1_hook_arena.png", dpi=100, facecolor=BG)
    plt.close(fig)


def build_post2():
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)
    # Header
    fig.text(0.045, 0.935, "229 LIVE GEN 1 OU SHOWDOWN BATTLES  ·  8B HALO MINISTRAL vs. 12 LLMs",
             fontsize=21, fontweight="bold", color=TXT)
    fig.text(0.045, 0.892, "Left: Live head-to-head win rate (with exact W–L–T).   Right: Why positive-only verified <think> SFT beat negative-gradient RL/SMPO.",
             fontsize=12.5, color=MUTED)

    # Left subplot: 12-LLM live H2H
    ax1 = fig.add_axes([0.195, 0.09, 0.33, 0.75], facecolor=PANEL)
    opps = [
        ("Hermes-4-405B (405B)", 100.0, "20–0", EMERALD),
        ("Qwen3-30B-A3B (30B)", 100.0, "20–0", EMERALD),
        ("Claude Fable 5.2 (#1*)", 100.0, "10–0", EMERALD),
        ("Gemma-3-27B (Teacher)", 95.0, "19–1", EMERALD),
        ("GPT-4.1-mini", 95.0, "19–1", EMERALD),
        ("DeepSeek-V3 (671B)", 90.0, "18–2", EMERALD),
        ("Base Ministral-3-8B", 90.0, "18–2", EMERALD),
        ("Claude Opus 5.5 (#3R*)", 90.0, "9–1", EMERALD),
        ("DeepSeek-V4-Pro", 80.0, "8–2", EMERALD),
        ("Gemini 3 Flash (60g)", 65.0, "39–19–2", BLUE),
        ("Gemini 4 Neon (17s/t)", 22.2, "2–7", CORAL),
        ("GPT-6.2 Sol (12s/t)", 10.0, "1–9", CORAL),
    ][::-1]
    y = np.arange(len(opps))
    vals = [o[1] for o in opps]
    cols = [o[3] for o in opps]
    ax1.barh(y, vals, color=cols, height=0.66, edgecolor="none", zorder=3)
    ax1.axvline(50, color=MUTED, ls="--", lw=1.2, zorder=2)
    ax1.set_yticks(y)
    ax1.set_yticklabels([o[0] for o in opps], fontsize=11, fontweight="bold", color=TXT)
    ax1.set_xlim(0, 134)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Halo-8B Live Win Rate (%)", fontsize=11.5, fontweight="bold", color=TXT)
    ax1.grid(axis="x", color=BORDER, lw=0.7, alpha=0.6, zorder=0)
    ax1.set_title("Head-to-Head vs. 12 LLMs (183W–44L–2T · 79.9%)", fontsize=13, fontweight="bold", color=TXT, pad=10)
    for yi, (name, v, rec, c) in enumerate(opps):
        ax1.text(v + 2.2, yi, f"{v:.0f}% ({rec})", va="center", fontsize=10, fontweight="bold", color=TXT)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # Right top subplot: Positive-Only vs Negative-Gradient Win Rate vs Gemini 3 Flash
    ax2 = fig.add_axes([0.695, 0.49, 0.27, 0.35], facecolor=PANEL)
    methods = [
        ("Halo SFT 80k", 60.0, 0.09, EMERALD),
        ("Halo SFT 45k", 70.0, 0.25, EMERALD),
        ("Pos-Only ReST-EM", 55.0, 0.35, EMERALD),
        ("Halo SFT 20k", 50.0, 0.25, BLUE),
        ("Halo SMPO", 25.0, 0.90, CORAL),
        ("GRPO-DAPO Battle", 25.0, 0.88, CORAL),
        ("GRPO-DAPO 1-Turn", 30.0, 3.80, CORAL),
    ][::-1]
    ym = np.arange(len(methods))
    ax2.barh(ym, [m[1] for m in methods], color=[m[3] for m in methods], height=0.65, zorder=3)
    ax2.axvline(50, color=MUTED, ls="--", lw=1.1, zorder=2)
    ax2.set_yticks(ym)
    ax2.set_yticklabels([m[0] for m in methods], fontsize=10.5, fontweight="bold", color=TXT)
    ax2.set_xlim(0, 88)
    ax2.set_title("Ablation: Live Win % vs. Gemini 3 Flash", fontsize=12, fontweight="bold", color=TXT, pad=8)
    ax2.grid(axis="x", color=BORDER, lw=0.7, alpha=0.6, zorder=0)
    for yi, (nm, wr, fb, c) in enumerate(methods):
        ax2.text(wr + 2.0, yi, f"{wr:.0f}%", va="center", fontsize=10, fontweight="bold", color=TXT)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    # Right bottom subplot: Illegal Fallback Rate (42x cleaner)
    ax3 = fig.add_axes([0.695, 0.09, 0.27, 0.30], facecolor=PANEL)
    ax3.barh(ym, [m[2] for m in methods], color=[m[3] for m in methods], height=0.65, zorder=3)
    ax3.set_yticks(ym)
    ax3.set_yticklabels([m[0] for m in methods], fontsize=10.5, fontweight="bold", color=TXT)
    ax3.set_xlim(0, 4.7)
    ax3.set_xlabel("Illegal Action Fallback Rate (%) — lower is better", fontsize=11, fontweight="bold", color=TXT)
    ax3.set_title("Legality Collapse Under Negative Gradients (42× Worse)", fontsize=12.5, fontweight="bold", color=AMBER, pad=8)
    ax3.grid(axis="x", color=BORDER, lw=0.7, alpha=0.6, zorder=0)
    for yi, (nm, wr, fb, c) in enumerate(methods):
        ax3.text(fb + 0.08, yi, f"{fb:.2f}%", va="center", fontsize=10, fontweight="bold", color=TXT)
    for s in ("top", "right"):
        ax3.spines[s].set_visible(False)

    fig.text(0.045, 0.02, "*Claude Fable 5.2 & Opus 5.5 evaluated under uniform 1,024-token turn budget.   Full interactive data: halo-ministral.lovable.app",
             fontsize=10.5, color=MUTED)
    fig.savefig(OUT_DIR / "post2_frontier_wins.png", dpi=100, facecolor=BG)
    plt.close(fig)


def build_post3():
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)
    ax_bg = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    ax_bg.text(0.05, 0.925, "HOW WE BUILT IT  ·  NEBIUS TOKEN FACTORY + MODAL 4× H100",
               fontsize=23, fontweight="bold", color=TXT, va="center")
    ax_bg.text(0.05, 0.875, "Scaling factually verified Gen 1 OU <think> data monotonically lifted accuracy, strategic switching, and live wins.",
               fontsize=13.5, color=MUTED, va="center")

    # 3 pipeline boxes across top
    stages = [
        ("1 · NEBIUS TOKEN FACTORY", "80,000 Verified <think> Traces",
         "Gemma-3-27B rationale enrichment\nover 1450+ Elo Smogon turns\n+ 70-battle flagship LLM gauntlet", VIOLET),
        ("2 · MODAL 4× H100 + HALO", "90-Min Full-Weight FSDP2 SFT",
         "White Circle Halo v1.3.0 YAML\n6-way SFT / GRPO / SMPO / ReST-EM\n1,000+ automated Showdown evals", EMERALD),
        ("3 · MODAL SCALE-TO-ZERO A100", "Live Playable Gen 1 OU Arena",
         "Authentic pokemon-showdown engine\nReal-time <think> reasoning console\n$0/hr idle · Public leaderboard", BLUE),
    ]
    bw = 0.275
    for i, (kicker, head, body, col) in enumerate(stages):
        x = 0.05 + i * 0.312
        _rounded_box(ax_bg, x, 0.59, bw, 0.23, fc=PANEL, ec=col, lw=2.0, r=0.02)
        ax_bg.text(x + 0.018, 0.785, kicker, fontsize=11.5, fontweight="bold", color=col, va="center")
        ax_bg.text(x + 0.018, 0.735, head, fontsize=16, fontweight="bold", color=TXT, va="center")
        ax_bg.text(x + 0.018, 0.655, body, fontsize=11.5, color=MUTED, va="center", linespacing=1.45)
        if i < 2:
            ax_bg.text(x + bw + 0.0185, 0.705, "→", fontsize=28, fontweight="bold", color=MUTED, ha="center", va="center")

    # Bottom plot: Verified <think> Scaling Curve
    ax = fig.add_axes([0.08, 0.11, 0.86, 0.41], facecolor=PANEL)
    xs = [0, 20, 45, 80]
    gm = [19.0, 45.5, 51.5, 52.0]
    sw = [9.9, 29.6, 36.6, 43.7]
    live_x = [20, 45, 80]
    live_y = [67.1, 70.7, 75.0]

    ax.plot(xs, gm, "-o", color=EMERALD, lw=3.2, ms=9, label="Top-1 GM Accuracy (held-out seed 42)")
    ax.plot(xs, sw, "-s", color=VIOLET, lw=3.0, ms=8.5, label="Strategic Switch Accuracy (+33.8 pts vs. Base)")
    ax.plot(live_x, live_y, "-^", color=BLUE, lw=3.2, ms=9.5, label="140-Battle Live Showdown Win Rate (67.1% → 75.0%)")
    ax.axhline(43.0, color=AMBER, ls="--", lw=2.0, label="Gemini 3 Flash Frontier Baseline (43.0% GM Acc)")

    for x, yv in zip(xs, gm):
        ax.annotate(f"{yv:.1f}%", (x, yv), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=11, fontweight="bold", color=EMERALD)
    for x, yv in zip(xs, sw):
        ax.annotate(f"{yv:.1f}%", (x, yv), xytext=(0, -18), textcoords="offset points", ha="center", fontsize=11, fontweight="bold", color=VIOLET)
    for x, yv in zip(live_x, live_y):
        ax.annotate(f"{yv:.1f}%", (x, yv), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=11, fontweight="bold", color=BLUE)

    ax.set_xticks(xs)
    ax.set_xticklabels(["0k (Base 8B)", "20k Traces", "45k Traces", "80k Traces (Champion)"], fontsize=12, fontweight="bold", color=TXT)
    ax.set_ylim(0, 86)
    ax.set_xlim(-5, 86)
    ax.set_ylabel("Accuracy / Win Rate (%)", fontsize=12.5, fontweight="bold", color=TXT)
    ax.grid(True, color=BORDER, lw=0.8, alpha=0.6)
    ax.legend(loc="lower right", frameon=True, facecolor="#0B1324", edgecolor=BORDER, fontsize=11, ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.savefig(OUT_DIR / "post3_modal_nebius_scaling.png", dpi=100, facecolor=BG)
    plt.close(fig)


def build_post4():
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BG)
    fig.text(0.05, 0.935, "SPEED vs. GRANDMASTER ACCURACY PARETO FRONTIER  (18 MODELS)",
             fontsize=22, fontweight="bold", color=TXT)
    fig.text(0.05, 0.892, "Halo Ministral-3-8B sits alone in the top-left corner: #1 GM Accuracy (53.5% ± 1.3%) at 0.09s/turn (17×–190× faster than frontier APIs).",
             fontsize=13, color=MUTED)

    ax = fig.add_axes([0.08, 0.21, 0.87, 0.64], facecolor=PANEL)

    # Shaded "Faster & More Accurate" top-left Pareto box relative to Gemini 3 Flash
    ax.axvspan(0.05, 1.57, ymin=43.0/62.0, ymax=1.0, color=EMERALD, alpha=0.10, zorder=1)
    ax.axvline(1.57, color=BLUE, ls=":", lw=1.2, alpha=0.6)
    ax.axhline(43.0, color=BLUE, ls=":", lw=1.2, alpha=0.6)
    ax.text(0.06, 58.2, "FASTER & MORE ACCURATE THAN EVERY FRONTIER MODEL",
            fontsize=11.5, fontweight="bold", color=EMERALD)

    pts = [
        ("Halo 8B (3-seed)", 0.09, 53.5, EMERALD, "*", 440, (12, 2), "left"),
        ("Halo 8B (sft45k)", 0.12, 51.5, EMERALD, "o", 120, (12, -10), "left"),
        ("Gemini 3 Flash", 1.57, 43.0, BLUE, "o", 170, (10, 6), "left"),
        ("Gemini 4 Neon", 16.99, 42.5, CORAL, "D", 150, (0, 12), "center"),
        ("GPT-6.2 Sol", 11.90, 39.0, CORAL, "D", 150, (-10, 8), "right"),
        ("Gemma-3-27B Teacher", 1.80, 36.5, AMBER, "o", 140, (10, 2), "left"),
        ("GPT-4.1", 5.76, 34.5, BLUE, "o", 130, (10, -2), "left"),
        ("DeepSeek-V4-Pro", 17.14, 34.0, VIOLET, "s", 130, (10, -3), "left"),
        ("Qwen3-30B-A3B", 1.60, 30.0, AMBER, "o", 120, (10, -3), "left"),
        ("Claude Sonnet 5.5", 6.12, 27.5, BLUE, "o", 120, (10, 5), "left"),
        ("Kimi-K3.1-Pro", 6.95, 26.5, VIOLET, "s", 110, (10, -10), "left"),
        ("Hermes-4-405B", 5.56, 25.5, AMBER, "o", 120, (0, -20), "center"),
        ("DeepSeek-V3 (671B)", 3.55, 24.0, AMBER, "o", 120, (-12, 2), "right"),
        ("GLM-5.4", 22.88, 22.5, VIOLET, "s", 110, (10, -3), "left"),
        ("GPT-4.1-mini", 1.81, 19.5, BLUE, "o", 110, (10, -4), "left"),
        ("Base Ministral-3-8B", 0.17, 15.2, MUTED, "X", 170, (12, -3), "left"),
        ("Claude Fable 5.2*", 16.61, 12.5, CORAL, "D", 120, (-12, -3), "right"),
        ("Claude Opus 5.5*", 13.01, 6.5, CORAL, "D", 120, (-12, -3), "right"),
    ]

    for name, lat, acc, col, mk, sz, (dx, dy), ha in pts:
        ax.scatter(lat, acc, c=col, marker=mk, s=sz, edgecolors="#0B1120", linewidths=1.2, zorder=5)
        ax.annotate(f"{name} ({acc:.1f}%)", (lat, acc), xytext=(dx, dy),
                    textcoords="offset points", ha=ha,
                    fontsize=10.0 if "Halo" not in name else 12.5,
                    fontweight="bold" if ("Halo" in name or "Gemini" in name or "Base" in name or "GPT-6" in name) else "normal",
                    color=col if "Halo" in name else TXT, zorder=6)

    ax.set_xscale("log")
    ax.set_xlim(0.05, 52)
    ax.set_ylim(0, 62)
    ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50])
    ax.set_xticklabels(["0.05s", "0.1s", "0.25s", "0.5s", "1s", "2s", "5s", "10s", "25s", "50s"], fontsize=11.5, fontweight="bold", color=TXT)
    ax.set_xlabel("Average Turn Latency (seconds, log scale — farther left is faster)", fontsize=12.5, fontweight="bold", color=TXT)
    ax.set_ylabel("Held-Out 1450+ Elo GM Accuracy (%)", fontsize=12.5, fontweight="bold", color=TXT)
    ax.grid(True, which="major", color=BORDER, lw=0.8, alpha=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # Bottom open-source stack strip
    ax_ft = fig.add_axes([0, 0, 1, 0.15], facecolor=BG)
    ax_ft.set_xlim(0, 1)
    ax_ft.set_ylim(0, 1)
    ax_ft.axis("off")
    _rounded_box(ax_ft, 0.05, 0.18, 0.90, 0.65, fc=PANEL, ec=BORDER, lw=1.5, r=0.05)
    ax_ft.text(0.08, 0.62, "OPEN WEIGHTS · OPEN DATA · REPRODUCIBLE IN 2 MIN", fontsize=12, fontweight="bold", color=EMERALD, va="center")
    ax_ft.text(0.08, 0.35, "HF Model: premxai/ministral-3-8b-gen1ou-halo    ·    Dataset: premxai/gen1ou-halo-think-80k    ·    Demo: halo-ministral.lovable.app",
               fontsize=12.5, fontweight="bold", color=TXT, va="center")

    fig.savefig(OUT_DIR / "post4_pareto_open_stack.png", dpi=100, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    build_post1()
    build_post2()
    build_post3()
    build_post4()
    print("BUILT_4_X_CARDS_OK")
