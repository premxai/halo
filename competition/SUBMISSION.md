# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`
- Best-use tracks: `modal`, `nebius`, `openrouter`, `lovable`
- Team lead: `@premxai`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` with Halo v1.3.0 FSDP2 full-parameter SFT to play competitive Generation 1 OverUsed (Gen 1 OU) Pokémon Showdown—a 6v6 imperfect-information strategy game with 40–60 turn horizons, Sleep/Freeze Clauses, and simultaneous switching. Untuned `Ministral-3-8B` starts at 15.17% ± 3.40% Top-1 grandmaster agreement (58.17% strict format) and wins only 10.0% (2W–18L) against `SimpleHeuristics`. We curated 80,000 elite 1450+ Elo human ladder turns from UT Austin's Metamon Smogon archive, enriched every turn with concise, factually verified Gen 1 OU `<think>` rationales generated on Nebius Token Factory (`google/gemma-3-27b-it`), and ran a 6-way post-training ablation across Halo SFT (20k, 45k, 80k), single-turn Offline GRPO-DAPO, multi-turn battle Offline GRPO-DAPO, reference-free Halo SMPO, and Positive-Only ReST-EM. Negative-gradient RL/preference methods degraded live win rates to 25.0%–32.5% and raised illegal action fallbacks 2×–11× by penalizing valid Nash mixed-strategy alternatives, whereas scaling factually verified positive-only `<think>` Halo SFT improved monotonically across every live and offline metric.

## Result

- Headline metric: **Top-1 Grandmaster Action Agreement** on held-out 1450+ Elo Gen 1 OU turns (`scripts/eval_submission.py`, 1× H100 80GB, bf16 SDPA, greedy decoding, `max_new_tokens=160`, `batch_size=32`, 3 repeats across seeds `42, 142, 242`, `n=200` turns per seed = 600 total):
  - **Baseline (`mistralai/Ministral-3-8B-Instruct-2512-BF16`):** `0.1517` (`15.17% ± 3.40%`)
  - **Ours (`premxai/ministral-3-8b-gen1ou-halo`, Halo SFT 80k):** **`0.5350` (`53.50% ± 1.32%`, +38.33 pts / 3.53×)**
- Per-point breakdown:
  - Seed 42 Top-1 GM accuracy (`n=200`): `0.1900` → **`0.5500`**
  - Seed 142 Top-1 GM accuracy (`n=200`): `0.1400` → **`0.5300`**
  - Seed 242 Top-1 GM accuracy (`n=200`): `0.1250` → **`0.5250`**
  - 3-seed Move accuracy: `0.1631` → **`0.5973`** | Switch accuracy: `0.1261` → **`0.3983`** | Strict format: `0.5817` → **`1.0000`**
  - Live Showdown 140-battle suite (`sft80k`, seed 42): **`87.5%` (35–5)** vs. `MaxBasePower`, **`77.5%` (31–9)** vs. `SimpleHeuristics` (base: `10.0%`), **`67.5%` (27–13)** vs. `Gen1Heuristics`, **`60.0%` (12–7–1)** vs. `Gemini 3 Flash` (**`75.0%` / 105W–34L–1T** aggregate).
  - Live Head-to-Head vs. 12 Frontier & Open-Weight LLMs (**183W–44L–2T / 79.9%** across 229 live battles): **`10–0` (100%, 0% fallback)** vs. `Claude Fable 5.2` (#1 on `llm-stats.com`), **`9–1` (90%)** vs. `Claude Opus 5.5` (#3 Reasoning), **`20–0` (100%, 0% fallback)** vs. `Hermes-4-405B` (405B), **`20–0` (100%)** vs. `Qwen3-30B-A3B`, **`19–1` (95%)** vs. `GPT-4.1-mini`, **`19–1` (95%)** vs. `Gemma-3-27B` (27B teacher), **`18–2` (90%)** vs. `DeepSeek-V3 (671B)`, **`18–2` (90%)** vs. Base `Ministral-3-8B`, **`8–2` (80%)** vs. `DeepSeek-V4-Pro`, **`39–19–2` (65%)** across 60 battles vs. `Gemini 3 Flash`, **`2–7` (22.2%)** vs. `Gemini 4 Neon` (`17.0s/turn`), and **`1–9` (10.0%)** vs. `GPT-6.2 Sol` (`11.9s/turn`).
  - Negative ablations (slowdowns/regressions): Single-turn Offline GRPO-DAPO (`25.0%` vs. `Gen1Heuristics`, `3.80%` fallback), Battle Offline GRPO-DAPO (`32.5%` vs. `Gen1Heuristics`, `0.88%` fallback), Halo SMPO (`27.5%` vs. `Gen1Heuristics`, `0.90%` fallback).

## How to reproduce

```bash
python3 scripts/eval_submission.py \
  --model premxai/ministral-3-8b-gen1ou-halo \
  --hf_dataset premxai/gen1ou-halo-think-80k \
  --seeds 42 142 242 \
  --n_offline_per_seed 200 \
  --batch_size 32
```

Requires `1× H100 80GB` GPU (no API keys required once the HuggingFace model and dataset repos are public) and completes in **~2 minutes** (`52.8s` inference for Champion, `102.6s` for Base). Full 80k Halo SFT training runs on `4× H100 80GB` in ~90 minutes via `torchrun --nproc_per_node=4 -m halo.entrypoints.script configs/sft_ministral3_8b_gen1ou.yaml --report_to=none`.

## What it builds on

- White Circle Halo (`v1.3.0`, competition branch): https://github.com/whitecircle/halo
- Mistral AI `Ministral-3-8B-Instruct-2512-BF16`: https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16
- UT Austin Metamon Gen 1 OU replay archive: https://github.com/UT-Austin-RPL/metamon
- Pokémon Showdown simulator: https://github.com/smogon/pokemon-showdown
- `poke-env` async Showdown interface: https://github.com/hsahovic/poke-env

## Limits

- Evaluated exclusively on Gen 1 OU competitive singles without external minimax tree search; does not test Gen 9 OU team-preview or Terastallization mechanics.
- Negative-gradient RL/preference methods (Offline GRPO-DAPO, Halo SMPO) degraded live play in our ablations; online multi-turn self-play RL with critic-stabilized advantages remains untested due to compute budget.
- Under our 1,024-token turn budget, `Claude Fable 5.2` (0–10) and `Claude Opus 5.5` (1–9) frequently exhausted tokens mid-thought, whereas 130×–190× slower frontier reasoning models that fit cleanly inside 1,024 tokens (`GPT-6.2 Sol` 9–1 at `11.9s/turn`, `Gemini 4 Neon` 7–2 at `17.0s/turn`) outperformed our single-pass `0.09s/turn` 8B policy in 60-turn endgames despite lower held-out GM accuracy (`39.0%` and `42.5%` vs. our `53.5%`).

## Acknowledgment

- Interactive Writeup & Live Arena: https://halo-ministral.lovable.app
- X Announcement: https://x.com/premxai/status/2131823395558039832
- Rules read and accepted by: `@premxai, 2026-12-12`
