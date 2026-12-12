---
qualia: writeup
---

# Post-Training Ministral-3-8B with Halo for Competitive Gen 1 OU Pokémon Showdown

**Track:** `ft-mistral` (`mistralai/Ministral-3-8B-Instruct-2512-BF16`) · **Partner Tracks:** Modal, Nebius Token Factory, OpenRouter, Lovable · **Model:** `premxai/ministral-3-8b-gen1ou-halo` · **Dataset:** `premxai/gen1ou-halo-think-80k`

## Summary

Competitive Generation 1 OverUsed (Gen 1 OU) Pokémon Showdown is a 6-versus-6, simultaneous-move, imperfect-information strategy game whose matches routinely last 40 to 60 turns. Untuned `mistralai/Ministral-3-8B-Instruct-2512-BF16` produces legal moves reliably during live play, yet wins only 10.0% (2 wins, 18 losses) against a standard rule-based baseline (`SimpleHeuristics`) and matches only 15.17% ± 3.40% of actions taken by 1450+ Elo human grandmasters across three random validation shards. [[claim:C-40f0bf84af65]] [[claim:C-323c42408c17]]

Using Halo v1.3.0 full-parameter FSDP2 supervised fine-tuning on 80,000 elite 1450+ Elo Gen 1 OU turns enriched with concise, factually verified `<think>` tactical rationales, we lift `Ministral-3-8B` to **53.50% ± 1.32%** Top-1 grandmaster agreement across three held-out seeds—a **+38.33 percentage-point (3.53×)** improvement with **100.0%** strict output formatting in 52.8 seconds on a single H100 GPU. [[claim:C-323c42408c17]] In live Pokémon Showdown battles, the 8B checkpoint wins **75.0% (105W–34L–1T)** across a 140-battle benchmark suite, including **87.5% (35–5)** against `MaxBasePower`, **77.5% (31–9)** against `SimpleHeuristics`, **67.5% (27–13)** against a domain-specific Gen 1 heuristic opponent (`Gen1Heuristics`), and **60.0% (12–7–1)** head-to-head against `Gemini 3 Flash`. [[claim:C-5f0a5427e131]] Across 229 direct head-to-head live battles spanning OpenRouter and Nebius Token Factory against twelve distinct LLMs (8B to 671B plus the `llm-stats.com` World Top-4), our Halo-trained 8B models go **183W–44L–2T (79.9%)**—including **22W–17L (56.4%)** against the World Top-4 (**10–0** undefeated sweep of #1 `Claude Fable 5.2` and **9–1** over #3 Reasoning `Claude Opus 5.5` under a 1,024-token turn budget, versus **2–7** against `Gemini 4 Neon` and **1–9** against `GPT-6.2 Sol`, which spend 130×–190× more latency per turn on explicit multi-turn lookahead)—plus **20–0** sweeps of 405B `Hermes-4-405B` and 30B `Qwen3-30B-A3B`, **19–1** against our own 27B trace teacher (`Gemma-3-27B`), **19–1** against `GPT-4.1-mini`, **18–2** against 671B `DeepSeek-V3`, **18–2** against untuned base `Ministral-3-8B`, **8–2** against `DeepSeek-V4-Pro`, and **39–19–2** across 60 battles against `Gemini 3 Flash`—while running at 0.09–0.12 seconds per turn. [[claim:C-c31db4277224]] [[claim:C-26ea9a534c1a]] [[claim:C-230b6c3a02ed]] [[claim:C-cc46605fdb6f]]

A six-way post-training ablation explains why this recipe works. Three negative-gradient reinforcement learning and preference methods—single-turn Offline GRPO-DAPO, multi-turn battle-outcome Offline GRPO-DAPO, and reference-free Halo SMPO—each degraded live win rates to 25.0%–32.5% against `Gen1Heuristics` and `Gemini 3 Flash` while raising illegal action fallbacks 2× to 11×. [[claim:C-c1dd8032f921]] [[claim:C-040e2bdd6206]] Because competitive Gen 1 OU equilibria require mixed strategies in which multiple moves and switches are defensible on the same turn, pushing negative gradients onto plausible unselected actions destabilizes both tactical calibration and output legality. Positive-only objectives—scaling verified `<think>` SFT from 20k to 45k to 80k turns and filtering self-play trajectories with Positive-Only ReST-EM—preserve 99.6%–100.0% legality and improve live play monotonically. [[claim:C-5f0a5427e131]]

## Problem and Evaluation Protocol

Standard LLM evaluations rarely test simultaneous partial-observability decision-making over 40+ turns. Gen 1 OU compresses Pokémon's state space into a tight competitive metagame (Tauros, Snorlax, Chansey, Exeggutor, Starmie, Alakazam, Zapdos, Rhydon, Gengar, Cloyster) governed by sharp, non-obvious rules: a unified Special stat, Sleep Clause and Freeze Clause, Ghost immunity to Normal and zero-effectiveness against Psychic, critical-hit rates proportional to base Speed divided by 512, and Hyper Beam skipping its recharge turn on a knockout.

Every model we evaluate receives an identical structured text rendering of the current battle state (`poke_gen1/state_serializer.py`): active Pokémon HP and status, revealed team rosters, move types, base powers, Gen 1 type-effectiveness multipliers, recent turn history, and the exact list of legal actions. The agent must output a concise reasoning block inside `<think>...</think>` followed by its chosen action inside `\boxed{move: <name>}` or `\boxed{switch: <species>}`.

We measure performance on three complementary benchmarks:

1. **Held-out 1450+ Elo Grandmaster Decision Accuracy:** Exact Top-1 agreement with winning human players rated 1450+ Elo on the Smogon Gen 1 OU ladder (2,500 held-out turns constructed from UT Austin's Metamon replay archive; 200-turn fixed comparator shard across 14 models, plus an official 3-seed evaluation across seeds 42, 142, and 242 totaling 600 turns via `scripts/eval_submission.py`). [[claim:C-cc46605fdb6f]] We track overall accuracy, move-only accuracy, switch-only accuracy, strict `\boxed{...}` format rate, and latency.
2. **Official Showdown Heuristic Ladder (120 live battles per checkpoint):** Full 6v6 Gen 1 OU matches on a local Pokémon Showdown server using 28 canonical competitive teams cycled deterministically (`seed=42`) against three rule-based bots: `MaxBasePower` (40 games), `SimpleHeuristics` (40 games), and `Gen1Heuristics` (40 games, a custom Gen 1 OU opponent aware of Sleep Clause, paralysis spreading, and type matchups).
3. **Direct Head-to-Head Frontier LLM Arena:** Full 6v6 live Gen 1 OU battles pitting our local bf16 8B checkpoint directly against untuned base `Ministral-3-8B` and external frontier or large open-weight LLMs served via OpenRouter and Nebius Token Factory under identical prompts and team distributions, saving full Showdown HTML battle logs.

## Method: Factually Grounded `<think>` Halo SFT

### Data Curation and Teacher Verification

Raw human replay logs record which action a 1450+ Elo player chose, not why. We enriched each turn with explicit tactical reasoning after an initial teacher audit found that `Qwen/Qwen3-30B-A3B` hallucinated Gen 1 type rules (describing Psychic attacks as super-effective against Psychic, whereas Gen 1 Psychic resists Psychic at 0.5×).

We audited candidate teachers on Gen 1 mechanics accuracy and selected `google/gemma-3-27b-it` on Nebius Token Factory, constraining the teacher prompt to rely strictly on the exact Gen 1 type multipliers printed in the battle state and to keep rationales under 40 words. Using this verified pipeline (`poke_gen1/enrich_sft_nebius.py`), we constructed `premxai/gen1ou-halo-think-80k` with 80,000 training turns and 2,500 held-out validation turns from distinct battles.

### Halo v1.3.0 Training Configuration

Because `Ministral-3-8B-Instruct-2512-BF16` uses full-weight synchronization in Halo's architecture, all post-training runs optimize full bf16 weights under FSDP2 on a single `4× H100 80GB` Modal node (`configs/sft_ministral3_8b_gen1ou.yaml`): cosine learning rate schedule with peak LR `1.5e-5`, global batch size 64 (micro-batch 4 × 4 grad accumulation × 4 GPUs), and 2 epochs (2,450 optimizer steps for 80k turns, 90 minutes wall-clock). [[claim:C-5f0a5427e131]]

## Results

### 1. Official 3-Seed Verification (Base vs. Halo SFT 80k)

Running the standalone zero-key judge script (`scripts/eval_submission.py`) across seeds `42, 142, 242` on `1× H100 80GB` confirms a large, low-variance gain over the untuned base model (`n=600` held-out turns total): [[claim:C-323c42408c17]]

| Model | Seed 42 | Seed 142 | Seed 242 | 3-Seed Mean ± SD | Move Acc | Switch Acc | Strict Format | Runtime (600 turns) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Ministral-3-8B` | 19.0% | 14.0% | 12.5% | 15.17% ± 3.40% | 16.31% | 12.61% | 58.17% | 102.6s |
| **Halo SFT 80k (`sft80k`)** | **55.0%** | **53.0%** | **52.5%** | **53.50% ± 1.32%** | **59.73%** | **39.83%** | **100.00%** | **52.8s** |
| **Delta** | **+36.0 pts** | **+39.0 pts** | **+40.0 pts** | **+38.33 pts (3.53×)** | **+43.42 pts** | **+27.22 pts** | **+41.83 pts** | **1.94× faster** |

Table: Official 3-seed reproduction on held-out 1450+ Elo Gen 1 OU grandmaster turns (`premxai/gen1ou-halo-think-80k` validation split). [[claim:C-cc46605fdb6f]]

### 2. Monotonic Scaling of Verified `<think>` Halo SFT (0k → 80k Turns)

Scaling verified `<think>` training turns from 0k (Base) to 20k, 45k, and 80k yields steady gains on both offline grandmaster switching and live multi-turn play. [[claim:C-5f0a5427e131]] Across the identical 140-battle live suite (40 `MaxBasePower` + 40 `SimpleHeuristics` + 40 `Gen1Heuristics` + 20 `Gemini 3 Flash`), aggregate wins rise monotonically from **94/140 (67.1%)** at 20k to **99/140 (70.7%)** at 45k to **105/140 (75.0%)** at 80k, with the sharpest jump against our strongest rule-based opponent (`Gen1Heuristics`: 47.5% at 45k → **67.5%** at 80k, +20.0 percentage points) and grandmaster switch accuracy climbing from 9.9% (Base) to **43.7%** at 80k. [[claim:C-5f0a5427e131]]

[[figure:C-6caf16ede643]]

Figure: Monotonic scaling of verified `<think>` Halo SFT on `Ministral-3-8B` from 0k to 80k turns across (A) held-out 1450+ Elo grandmaster Top-1, Move, and Switch accuracy (`n=200`, fixed shard) compared with `Gemini 3 Flash` (43.0%), and (B) live Gen 1 OU Showdown win rates across 140 battles per checkpoint (`n=40` per heuristic bot, `n=20` vs. `Gemini 3 Flash`; open circle shows untuned Base vs. `SimpleHeuristics` at 10.0%, `n=20`).

### 3. Six-Way Post-Training Ablation: Why Negative-Gradient RL Hurts Nash Mixed Strategies

To test whether reinforcement learning or preference optimization improves live win rate on top of SFT, we compared six post-training paradigms using the same Halo v1.3.0 codebase and identical 140-battle evaluation protocol: [[claim:C-55a5e8a5aad0]] [[claim:C-c1dd8032f921]] [[claim:C-040e2bdd6206]]

1. **Single-Turn Offline GRPO-DAPO** (`configs/offline_grpo_dapo_ministral3_8b_gen1ou.yaml`, 3,591 switch-oversampled groups from `sft20k`): lifted offline switch accuracy to 39.4% (50.0% overall GM acc), yet collapsed live play to **25.0%** vs. `Gen1Heuristics` and **30.0%** vs. `Gemini 3 Flash` while spiking illegal action fallbacks 11× to **3.80%–5.27%**. [[claim:C-55a5e8a5aad0]]
2. **Multi-Turn Battle-Outcome Offline GRPO-DAPO** (`configs/stage3_battle_grpo_ministral3_8b_gen1ou.yaml`, 3,224 self-play battle groups with `kl_coef=0.10`): reduced fallbacks to 0.88%, yet still degraded live win rates to **50.0%** vs. `SimpleHeuristics`, **32.5%** vs. `Gen1Heuristics`, and **25.0%** vs. `Gemini 3 Flash`. [[claim:C-c1dd8032f921]]
3. **Reference-Free Halo SMPO** (`configs/smpo_ministral3_8b_gen1ou.yaml`, 9,543 on-policy chosen/rejected pairs with `chosen_sft_ratio=0.75`): also dropped live play to **27.5%** vs. `Gen1Heuristics` and **25.0%** vs. `Gemini 3 Flash`. [[claim:C-040e2bdd6206]]
4. **Positive-Only ReST-EM** (8,488 winning turns harvested from `sft45k` self-play blended 1:1 with replay buffer, pure positive cross-entropy with zero negative gradients): lifted `Gen1Heuristics` from 47.5% to **55.0%** (+7.5 pts) while preserving **80.0%** vs. `SimpleHeuristics` and `0.35%` fallback rate. [[claim:C-eb14c371c6f4]]
5. **Scaled Verified `<think>` Halo SFT (45k and 80k):** delivered the highest live and offline results across every single metric (**75.0%** across 140 battles, **67.5%** vs. `Gen1Heuristics`, **87.5%** vs. `MaxBasePower`, **0.09%** fallback). [[claim:C-5f0a5427e131]]

[[figure:C-db4038194faf]]

Figure: Six-way post-training ablation on `Ministral-3-8B` comparing (A) live Gen 1 OU win rates against `SimpleHeuristics` (`n=40`), `Gen1Heuristics` (`n=40`), and `Gemini 3 Flash` (`n=20`), and (B) average illegal action fallback rates across live heuristic games. Positive-only methods (`Halo SFT 80k/45k/20k` and `Positive-Only ReST-EM`) consistently outperform negative-gradient objectives (`SMPO`, `Battle GRPO`, `1-Turn GRPO`) on both win rate and action legality.

Two mechanisms explain this divergence. First, competitive Gen 1 OU is a stochastic, imperfect-information Nash game: on a given turn, both staying in to Thunderbolt and switching to Chansey are often sound equilibrium plays. Offline single-turn GRPO and SMPO treat every action that differs from the one human move recorded in a replay as a negative example, applying downward gradient pressure onto legal, high-value alternatives (likelihood displacement). Second, outcome-level battle GRPO assigns noisy game-end wins or losses uniformly across 40–60 turns—penalizing strong early-game switches whenever a late-game freeze or critical hit flips the match. Positive-only SFT and ReST-EM avoid both failure modes by reinforcing verified winning lines without suppressing valid equilibrium alternatives.

### 4. Benchmark Against Frontier and Large Open-Weight LLMs

On the identical 200-turn held-out 1450+ Elo grandmaster split, our 8B Halo models rank **#1 among all 18 models tested**, outperforming every proprietary and large open-weight model while running 13× to 190× faster per turn: [[claim:C-cc46605fdb6f]] [[claim:C-c31db4277224]]

| Model | Size / Gateway | Top-1 GM Acc | Move Acc | Switch Acc | Strict Format | Latency |
|---|---|---:|---:|---:|---:|---:|
| **Halo `Ministral-3-8B` (`sft80k`, 3-seed)** | **8B (Local H100)** | **53.5%** | **59.7%** | **39.8%** | **100.0%** | **0.09s** |
| **Halo `Ministral-3-8B` (`sft80k`, seed 42)** | **8B (Local H100)** | **52.0%** | **56.6%** | **43.7%** | **100.0%** | **0.13s** |
| **Halo `Ministral-3-8B` (`sft45k`, seed 42)** | **8B (Local H100)** | **51.5%** | **59.7%** | **36.6%** | **100.0%** | **0.12s** |
| `google/gemini-3-flash-preview` | Frontier (OpenRouter) | 43.0% | 54.3% | 22.5% | 99.5% | 1.57s |
| `google/gemini-4-neon` (`llm-stats` #3) | World Top-4 (OpenRouter) | 42.5% | 48.8% | 31.0% | 86.0% | 16.99s |
| `openai/gpt-6.2-sol` (OpenAI Top) | World Top-4 (OpenRouter) | 39.0% | 47.3% | 23.9% | 86.5% | 11.90s |
| `google/gemma-3-27b-it` (Teacher) | 27B (Nebius) | 36.5% | 42.6% | 25.4% | 97.5% | 1.80s |
| `openai/gpt-4.1` | Frontier (OpenRouter) | 34.5% | 45.7% | 14.1% | 93.0% | 5.76s |
| `deepseek-ai/DeepSeek-V4-Pro-0813` (`1536` tok) | Frontier Reasoning (Nebius) | 34.0% | 43.4% | 16.9% | 74.5% | 17.14s |
| `Qwen/Qwen3-30B-A3B` | 30B MoE (Nebius) | 30.0% | 34.9% | 21.1% | 100.0% | 1.60s |
| `anthropic/claude-sonnet-5.5` | Frontier (OpenRouter) | 27.5% | 36.4% | 11.3% | 66.5% | 6.12s |
| `moonshotai/Kimi-K3.1-Pro` (`1536` tok) | Frontier Reasoning (Nebius) | 26.5% | 38.0% | 5.6% | 58.5% | 6.95s |
| `NousResearch/Hermes-4-405B` | 405B (Nebius) | 25.5% | 31.8% | 14.1% | 88.0% | 5.56s |
| `deepseek/deepseek-chat-v3-0324` | 671B MoE (OpenRouter) | 24.0% | 31.8% | 9.9% | 100.0% | 3.55s |
| `zai-org/GLM-5.4` (`1536` tok) | Frontier Reasoning (Nebius) | 22.5% | 31.0% | 7.0% | 45.0% | 22.88s |
| `openai/gpt-4.1-mini` | OpenAI (OpenRouter) | 19.5% | 25.6% | 8.5% | 100.0% | 1.81s |
| Base `mistralai/Ministral-3-8B` (3-seed) | 8B (Untuned Base) | 15.2% | 16.3% | 12.6% | 58.2% | 0.17s |
| `anthropic/claude-fable-5.2` (`llm-stats` #1, 1k tok) | World Top-4 (OpenRouter) | 12.5% | 16.3% | 5.6% | 28.5% | 16.61s |
| `anthropic/claude-opus-5.5` (`llm-stats` #3R, 1k tok) | World Top-4 (OpenRouter) | 6.5% | 9.3% | 1.4% | 13.0% | 13.01s |

Table: Held-out 1450+ Elo Gen 1 OU grandmaster decision benchmark across all 18 models tested (`n=200` fixed shard; 3-seed `n=600` rows noted explicitly). [[claim:C-cc46605fdb6f]]

In direct live Showdown head-to-head battles across 229 full games against 12 LLMs, our Halo-trained 8B models go **183W–44L–2T (79.9%)** overall, revealing a sharp test-time compute boundary at the very top of the `llm-stats.com` leaderboard: [[claim:C-c31db4277224]] [[claim:C-26ea9a534c1a]] [[claim:C-230b6c3a02ed]] [[claim:C-eb14c371c6f4]]

[[figure:C-182d79e6dfcc]]

Figure: (A) Top-1 grandmaster agreement across 18 models on held-out 1450+ Elo Gen 1 OU turns (`n=200` fixed shard; 3-seed `n=600` for Halo `sft80k` and Base `Ministral-3-8B`), and (B) direct live Pokémon Showdown head-to-head win rates with 95% Wilson confidence intervals across 229 battles against 12 LLMs grouped by tier (`llm-stats World Top-4`, `Nebius Flagships`, `OpenRouter Frontier`, and local `Base`).

- **vs. `anthropic/claude-fable-5.2` (OpenRouter, World #1, `sft80k`):** **10W–0L (100.0%)**, `100.0%` strict legal, `0.0%` fallback [[claim:C-c31db4277224]]
- **vs. `NousResearch/Hermes-4-405B` (Nebius, 405B, `sft80k`):** **20W–0L (100.0%)**, `100.0%` strict legal, `0.0%` fallback [[claim:C-26ea9a534c1a]]
- **vs. `Qwen/Qwen3-30B-A3B` (Nebius, 30B MoE, `sft80k`):** **20W–0L (100.0%)**, `99.6%` legal [[claim:C-26ea9a534c1a]]
- **vs. `google/gemma-3-27b-it` (Nebius, 27B Teacher, `sft80k`):** **19W–1L (95.0%)**, `99.0%` legal [[claim:C-26ea9a534c1a]]
- **vs. `openai/gpt-4.1-mini` (OpenRouter, `sft45k`):** **19W–1L (95.0%)**, `99.8%` legal [[claim:C-230b6c3a02ed]]
- **vs. `anthropic/claude-opus-5.5` (OpenRouter, World #3R, `sft80k`):** **9W–1L (90.0%)**, `99.8%` legal [[claim:C-c31db4277224]]
- **vs. `deepseek/deepseek-chat-v3-0324` 671B (OpenRouter, `sft45k`):** **18W–2L (90.0%)**, `99.9%` legal [[claim:C-230b6c3a02ed]]
- **vs. Base `Ministral-3-8B` (Local, `sft45k`):** **18W–2L (90.0%)**, `100.0%` legal [[claim:C-230b6c3a02ed]]
- **vs. `deepseek-ai/DeepSeek-V4-Pro-0813` (Nebius, `sft80k`):** **8W–2L (80.0%)**, `n=10` verified HTML replays [[claim:C-26ea9a534c1a]]
- **vs. `google/gemini-3-flash-preview` (OpenRouter, `sft45k` 40g + `sft80k` 20g):** **39W–19L–2T (65.0%)**, `99.7%` legal [[claim:C-230b6c3a02ed]] [[claim:C-5f0a5427e131]]
- **vs. `google/gemini-4-neon` (OpenRouter, World #3, `sft80k`):** **2W–7L (22.2%)**, `n=9` (`17.0s/turn` test-time reasoning vs. our `0.09s/turn`) [[claim:C-c31db4277224]]
- **vs. `openai/gpt-6.2-sol` (OpenRouter, OpenAI Top, `sft80k`):** **1W–9L (10.0%)**, `n=10` (`11.9s/turn` test-time reasoning vs. our `0.09s/turn`) [[claim:C-c31db4277224]]

This World Top-4 split clarifies an important capability boundary: under a 1,024-token turn budget, `Claude Fable 5.2` and `Claude Opus 5.5` frequently exhaust tokens before emitting `\boxed{...}`, allowing our 8B policy to sweep them `10–0` and `9–1`. [[claim:C-c31db4277224]] By contrast, `Gemini 4 Neon` and `GPT-6.2 Sol` fit structured multi-turn lookahead inside 1,024 tokens (`86%` strict format at `11.9–17.0s/turn`) and defeat our single-forward-pass 8B model in 60-turn endgames despite trailing it by 11–14.5 percentage points on single-turn human grandmaster accuracy. [[claim:C-c31db4277224]]

## Platforms Used

- **Modal:** Ran all multi-GPU `4× H100 80GB` Halo v1.3.0 FSDP2 training runs (20k/45k/80k SFT, single-turn and multi-turn Offline GRPO-DAPO, Halo SMPO, Positive-Only ReST-EM; ~90 minutes for the final 80k SFT checkpoint), 4-GPU batched bf16 live Pokémon Showdown evaluation across 1,000+ battles, official 3-seed judge verification, and persistent Modal Volume storage for checkpoints and battle replays. Running all multi-GPU jobs inside a single Modal container avoided cross-container IPv6 weight-sync constraints.
- **Nebius Token Factory:** Generated 80,000 factually verified Gen 1 OU `<think>` tactical rationales via `google/gemma-3-27b-it` (after auditing and ruling out `Qwen3-30B-A3B` for Gen 1 mechanics hallucinations), benchmarked 7 open-weight and reasoning models on our held-out 1450+ Elo grandmaster split, and powered our 70-battle live head-to-head arena against `Hermes-4-405B`, `Qwen3-30B-A3B`, `Gemma-3-27B`, and `DeepSeek-V4-Pro`.
- **OpenRouter:** Powered offline grandmaster benchmarking and 100+ live head-to-head Pokémon Showdown battles against frontier proprietary and open-weight models (`Gemini 3 Flash`, `GPT-4.1`, `GPT-4.1-mini`, `Claude Sonnet 5.5`, `DeepSeek-V3`).
- **Lovable:** Hosts our public, sign-in-free interactive technical writeup, scaling/ablation visualizations, and turn-by-turn Pokémon Showdown battle replay viewer.

## Reproduction, Third-Party Materials, and Limits

**Reproduction:** Once `premxai/ministral-3-8b-gen1ou-halo` and `premxai/gen1ou-halo-think-80k` are public on HuggingFace, judges can verify the exact 3-seed headline score (`15.17%` → `53.50%`) on a single H100 GPU with zero API keys in ~2 minutes: [[claim:C-323c42408c17]]

```bash
python3 scripts/eval_submission.py \
  --model premxai/ministral-3-8b-gen1ou-halo \
  --hf_dataset premxai/gen1ou-halo-think-80k \
  --seeds 42 142 242 \
  --n_offline_per_seed 200 \
  --batch_size 32
```

**Third-Party Materials:** Built on White Circle Halo (`v1.3.0`, competition branch `b33183caa566f75af85d7d9d71b53f28ac91bd47`), Mistral AI's `Ministral-3-8B-Instruct-2512-BF16`, UT Austin's Metamon Gen 1 OU Smogon replay archive, Pokémon Showdown, and `poke-env`.

**Limits:** Our evaluation covers Gen 1 OU singles with a single policy forward pass per turn (no external minimax or MCTS tree search) and does not test modern Gen 9 OU mechanics such as Team Preview, items, or Terastallization. Under deterministic greedy decoding (`temperature=0`), rare symmetric Chansey/Starmie mirror states can stall unless guarded by a consecutive-switch cap (included in `poke_gen1/batched_hf_arena.py`). In the World Top-4 gauntlet under a 1,024-token turn budget, `Claude Fable 5.2` and `Claude Opus 5.5` frequently truncated mid-thought, whereas 130×–190× slower frontier reasoning models that fit cleanly within 1,024 tokens (`GPT-6.2 Sol` 9–1, `Gemini 4 Neon` 7–2) still outperformed our single-pass 8B policy in long endgames. [[claim:C-c31db4277224]] Finally, the public NeurIPS PokéAgent Challenge server returned Cloudflare HTTP 530 during testing, so live evaluations were conducted on a deterministic local Pokémon Showdown server with saved HTML replays for full auditability.

**Team lead:** `@premxai`
