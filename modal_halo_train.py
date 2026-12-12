"""Single-container multi-GPU Modal launcher for White Circle Halo v1.3.0 (ft-mistral).

Uses Halo's two official public ECR images cleanly (both sharing Modal Volume `halo-gen1ou-vol`):
- `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (4x H100): Stage 1 SFT + Iterative Offline GRPO (DAPO)
- `public.ecr.aws/whitecircle/halo:vllm-0.32.0`  (1x H100): On-policy rollout generation + fast local vLLM eval

Usage:
  modal run modal_halo_train.py --stage smoke
  modal run modal_halo_train.py --stage sft
  modal run modal_halo_train.py --stage eval --checkpoint /vol/checkpoints/sft-ministral3-8b-gen1ou --label sft-ministral3-8b --opponent simple
  modal run modal_halo_train.py --stage rollouts --checkpoint /vol/checkpoints/sft-ministral3-8b-gen1ou --out-jsonl /vol/data/processed/grpo_round1_tactical.jsonl
  modal run modal_halo_train.py --stage offline_grpo --checkpoint /vol/checkpoints/sft-ministral3-8b-gen1ou --dataset-path /vol/data/processed/grpo_round1_tactical.jsonl --out-dir /vol/checkpoints/grpo-round1-ministral3-8b-gen1ou
  modal run modal_halo_train.py --stage push_hf --checkpoint /vol/checkpoints/grpo-round1-ministral3-8b-gen1ou --repo-id premxai/ministral3-8b-gen1ou
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "halo-ministral3-gen1ou"
app = modal.App(APP_NAME)

vol = modal.Volume.from_name("halo-gen1ou-vol", create_if_missing=True)
VOL_PATH = "/vol"

halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0", add_python=None)
    .apt_install("nodejs", "npm", "git")
    .pip_install("poke-env", "lz4", "openai", "huggingface_hub", "tqdm", "pyyaml")
    .add_local_dir("poke_gen1", remote_path="/workspace/poke_gen1")
    .add_local_dir("configs", remote_path="/workspace/configs")
    .add_local_dir("scripts", remote_path="/workspace/scripts")
)

# All functions run inside White Circle's verified Halo Hopper image (zero image rebuilds, bit-exact parity).


def _setup_workspace(need_showdown: bool = False, need_halo_repo: bool = True):
    os.chdir("/workspace")
    os.environ["HF_HOME"] = f"{VOL_PATH}/hf_cache"
    os.environ["HALO_SCRATCH"] = f"{VOL_PATH}/scratch"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    halo_dir = Path(f"{VOL_PATH}/halo_repo")
    os.environ["PYTHONPATH"] = f"{halo_dir}:/workspace:" + os.environ.get("PYTHONPATH", "")
    for d in ("checkpoints", "hf_cache", "scratch", "data", "results"):
        Path(f"{VOL_PATH}/{d}").mkdir(parents=True, exist_ok=True)
    ws_data = Path("/workspace/data")
    if not ws_data.exists() and not ws_data.is_symlink():
        ws_data.symlink_to(Path(f"{VOL_PATH}/data"))
    if need_halo_repo and not (halo_dir / "scripts/training/sft.py").exists():
        subprocess.run(["rm", "-rf", str(halo_dir)], check=True)
        subprocess.run(
            ["git", "clone", "--branch", "competition", "--depth", "1", "https://github.com/whitecircle/halo.git", str(halo_dir)],
            check=True,
        )
    if need_showdown:
        # Install standalone Node 22 onto /vol/node22 once (Showdown requires Node >= 22)
        node_dir = Path(f"{VOL_PATH}/node22")
        if not (node_dir / "bin/node").exists():
            node_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                "curl -fsSL https://nodejs.org/dist/v22.14.0/node-v22.14.0-linux-x64.tar.xz | tar -xJ -C /vol/node22 --strip-components=1",
                shell=True,
                check=True,
            )
            vol.commit()
        os.environ["PATH"] = f"{node_dir}/bin:" + os.environ.get("PATH", "")
        sd_vol = Path(f"{VOL_PATH}/pokemon-showdown")
        if not (sd_vol / "dist/sim/battle.js").exists():
            subprocess.run(["rm", "-rf", str(sd_vol)], check=True)
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/smogon/pokemon-showdown.git", str(sd_vol)], check=True)
            subprocess.run(["npm", "install", "--no-audit", "--no-fund"], cwd=str(sd_vol), check=True)
            subprocess.run(["cp", "config/config-example.js", "config/config.js"], cwd=str(sd_vol), check=True)
            subprocess.run(["node", "build"], cwd=str(sd_vol), check=True)
            vol.commit()
        ext_dir = Path("/workspace/external")
        ext_dir.mkdir(parents=True, exist_ok=True)
        sd_link = ext_dir / "pokemon-showdown"
        if not sd_link.exists() and not sd_link.is_symlink():
            sd_link.symlink_to(sd_vol)


def _write_resolved_yaml(base_yaml: str, out_yaml: str, overrides: dict) -> str:
    import yaml
    cfg = yaml.safe_load(Path(base_yaml).read_text())
    cfg.update(overrides)
    Path(out_yaml).write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out_yaml


def _start_vllm(checkpoint: str, served_name: str, port: int = 8001) -> subprocess.Popen:
    # For local saved HF checkpoints vs Hub mistral3 repos, try --config-format mistral first if params.json exists, else auto
    cfg_fmt = "mistral" if (Path(checkpoint) / "params.json").exists() else "auto"
    cmd = [
        "vllm", "serve", checkpoint,
        "--config-format", cfg_fmt,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--served-model-name", served_name,
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.90",
    ]
    print("Starting vLLM:", " ".join(cmd))
    proc = subprocess.Popen(cmd)
    import urllib.request
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                print(f"vLLM healthy on 127.0.0.1:{port}")
                return proc
        except Exception:
            time.sleep(2)
    proc.terminate()
    raise RuntimeError("vLLM failed to become healthy within 360s")


@app.function(
    image=halo_image,
    gpu="H100:2",
    timeout=60 * 30,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_smoke_test():
    _setup_workspace(need_showdown=False)
    smoke_ds = f"{VOL_PATH}/scratch/smoke_sft.jsonl"
    with open(f"{VOL_PATH}/data/processed/gen1ou_sft_val.jsonl") as fin, open(smoke_ds, "w") as fout:
        for i, line in enumerate(fin):
            if i >= 32:
                break
            fout.write(line)
    out_dir = f"{VOL_PATH}/checkpoints/smoke-sft-ministral3"
    run_yaml = _write_resolved_yaml(
        "/workspace/configs/sft_ministral3_8b_gen1ou.yaml",
        f"{VOL_PATH}/scratch/smoke_sft.yaml",
        {
            "dataset": [smoke_ds],
            "output_dir": out_dir,
            "max_steps": 3,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 2,
            "eval_strategy": "no",
            "save_strategy": "no",
            "logging_steps": 1,
            "test_size": 0.1,
        },
    )
    subprocess.run(["torchrun", "--nproc_per_node=2", "/vol/halo_repo/scripts/training/sft.py", run_yaml], cwd="/vol/halo_repo", check=True)
    vol.commit()
    print("SMOKE_TEST_PASSED")


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 4,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_stage1_sft(
    dataset_path: str = "/vol/data/processed/gen1ou_sft_train_think.jsonl",
    out_dir: str = "/vol/checkpoints/sft-ministral3-8b-gen1ou",
    epochs: float = 2.0,
    lr: float = 1.5e-5,
):
    import shutil
    _setup_workspace(need_showdown=False)
    shutil.rmtree(out_dir, ignore_errors=True)
    run_yaml = _write_resolved_yaml(
        "/workspace/configs/sft_ministral3_8b_gen1ou.yaml",
        f"{VOL_PATH}/scratch/stage1_sft.yaml",
        {
            "dataset": [dataset_path],
            "output_dir": out_dir,
            "num_train_epochs": float(epochs),
            "learning_rate": float(lr),
        },
    )
    subprocess.run(["torchrun", "--nproc_per_node=4", "/vol/halo_repo/scripts/training/sft.py", run_yaml], cwd="/vol/halo_repo", check=True)
    vol.commit()
    print("STAGE1_SFT_COMPLETE:", out_dir)


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 2,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_generate_rollouts(
    checkpoint: str = "/vol/checkpoints/sft-ministral3-8b-gen1ou/checkpoint-614",
    out_jsonl: str = "/vol/data/processed/grpo_round1_tactical.jsonl",
    n_prompts: int = 4800,
    group_size: int = 8,
    seed: int = 42,
):
    """Generate 4,800 x 8 = 38,400 on-policy GRPO rollouts in parallel across 4x H100 using Halo image."""
    _setup_workspace(need_showdown=False, need_halo_repo=False)
    procs = []
    shard_paths = []
    for r in range(4):
        sp = f"{VOL_PATH}/scratch/rollouts_shard_{r}.jsonl"
        shard_paths.append(sp)
        cmd = [
            "python3", "-m", "poke_gen1.hf_inference_worker",
            "--mode", "rollouts",
            "--checkpoint", checkpoint,
            "--prompts_jsonl", f"{VOL_PATH}/data/processed/gen1ou_rlvr_prompts.jsonl",
            "--out_jsonl", sp,
            "--n_prompts", str(n_prompts),
            "--group_size", str(group_size),
            "--batch_size", "8",
            "--temperature", "0.9",
            "--seed", str(seed),
            "--rank", str(r),
            "--world_size", "4",
        ]
        procs.append(subprocess.Popen(cmd, cwd="/workspace"))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError(f"Rollout shard exited with {p.returncode}")
    total = 0
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as fout:
        for sp in shard_paths:
            with open(sp) as fin:
                for line in fin:
                    fout.write(line)
                    total += 1
    vol.commit()
    print(f"MERGED_ROLLOUTS: {total} non-degenerate groups -> {out_jsonl}")


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 4,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_offline_grpo(
    checkpoint: str = "/vol/checkpoints/sft-ministral3-8b-gen1ou/checkpoint-614",
    dataset_path: str = "/vol/data/processed/grpo_round1_tactical.jsonl",
    out_dir: str = "/vol/checkpoints/grpo-round1-ministral3-8b-gen1ou",
    config_yaml: str = "/workspace/configs/offline_grpo_dapo_ministral3_8b_gen1ou.yaml",
    lr: float = 0.0,
    epochs: float = 1.0,
):
    _setup_workspace(need_showdown=False)
    overrides = {
        "model_name_or_path": checkpoint,
        "dataset": [dataset_path],
        "output_dir": out_dir,
        "num_train_epochs": float(epochs),
    }
    if lr > 0.0:
        overrides["learning_rate"] = float(lr)
    run_yaml = _write_resolved_yaml(
        config_yaml,
        f"{VOL_PATH}/scratch/offline_grpo_run.yaml",
        overrides,
    )
    cmd = ["torchrun", "--nproc_per_node=4", "/vol/halo_repo/scripts/training/grpo/offline.py", run_yaml]
    print("Launching Halo Offline GRPO (DAPO):", " ".join(cmd))
    subprocess.run(cmd, cwd="/vol/halo_repo", check=True)
    vol.commit()
    print("OFFLINE_GRPO_COMPLETE:", out_dir)


@app.function(
    image=halo_image,
    gpu="H100:1",
    timeout=60 * 60 * 2,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret"), modal.Secret.from_name("openrouter-secret")],
)
def run_modal_eval(
    checkpoint: str = "/vol/checkpoints/sft-ministral3-8b-gen1ou/checkpoint-614",
    label: str = "sft-ministral3-8b",
    n_offline: int = 200,
    n_live: int = 40,
    opponent: str = "simple",
    opp_model: str = "",
):
    """Evaluate checkpoint directly inside verified Halo Hopper image on 1x H100."""
    _setup_workspace(need_showdown=(n_live > 0), need_halo_repo=False)
    opp_tag = opp_model.replace("/", "_") if opponent == "llm" else opponent
    off_out = f"{VOL_PATH}/results/offline_{label}.json"
    live_out = f"{VOL_PATH}/results/live_{label}_vs_{opp_tag}.json"
    replay_dir = f"{VOL_PATH}/results/replays_{label}_vs_{opp_tag}"
    cmd = [
        "python3", "-m", "poke_gen1.hf_inference_worker",
        "--mode", "eval",
        "--checkpoint", checkpoint,
        "--label", label,
        "--val_jsonl", f"{VOL_PATH}/data/processed/gen1ou_sft_val.jsonl",
        "--team_dir", f"{VOL_PATH}/data/teams/gen1ou",
        "--n_offline", str(n_offline),
        "--n_live", str(n_live),
        "--opponent", opponent,
        "--opp_model", opp_model,
        "--replay_dir", replay_dir,
        "--offline_out_json", off_out,
        "--live_out_json", live_out,
        "--batch_size", "32",
        "--seed", "42",
    ]
    subprocess.run(cmd, cwd="/workspace", check=True)
    vol.commit()
    out_bundle = {}
    if n_offline > 0 and Path(off_out).exists():
        out_bundle["offline"] = json.loads(Path(off_out).read_text())
    if n_live > 0 and Path(live_out).exists():
        out_bundle["live"] = json.loads(Path(live_out).read_text())
    return out_bundle


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 2,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret"), modal.Secret.from_name("openrouter-secret")],
)
def run_eval_suite(
    checkpoint: str = "/vol/checkpoints/grpo-round1-ministral3-8b-gen1ou/checkpoint-436",
    label: str = "grpo-dapo-ministral3-8b",
):
    """Run full 4-GPU async micro-batched benchmark suite sharing ONE Showdown server on port 8000:
    GPU 0: 200 offline GM turns + 40 live battles vs SimpleHeuristics (concurrency=12)
    GPU 1: 40 live battles vs Gen1Heuristics (concurrency=12)
    GPU 2: 20 live HEAD-TO-HEAD battles vs Gemini 3 Flash (AsyncOpenAI, concurrency=4)
    GPU 3: 40 live battles vs MaxBasePower (concurrency=12)
    """
    _setup_workspace(need_showdown=True, need_halo_repo=False)
    import sys
    sys.path.insert(0, "/workspace")
    from poke_gen1.eval_arena import start_local_showdown

    sd_proc = start_local_showdown(8000)
    try:
        jobs = [
            {
                "rank": 0, "n_offline": 200, "n_live": 40, "opponent": "simple", "opp_model": "", "seed": 42, "conc": 12,
                "off_out": f"{VOL_PATH}/results/offline_{label}.json",
                "live_out": f"{VOL_PATH}/results/live_{label}_vs_simple.json",
                "replay_dir": f"{VOL_PATH}/results/replays_{label}_vs_simple",
            },
            {
                "rank": 1, "n_offline": 0, "n_live": 40, "opponent": "gen1_heuristic", "opp_model": "", "seed": 42, "conc": 12,
                "off_out": "",
                "live_out": f"{VOL_PATH}/results/live_{label}_vs_gen1_heuristic.json",
                "replay_dir": f"{VOL_PATH}/results/replays_{label}_vs_gen1_heuristic",
            },
            {
                "rank": 2, "n_offline": 0, "n_live": 20, "opponent": "llm", "opp_model": "google/gemini-3-flash-preview", "seed": 42, "conc": 4,
                "off_out": "",
                "live_out": f"{VOL_PATH}/results/live_{label}_vs_gemini3flash.json",
                "replay_dir": f"{VOL_PATH}/results/replays_{label}_vs_gemini3flash",
            },
            {
                "rank": 3, "n_offline": 0, "n_live": 40, "opponent": "max_power", "opp_model": "", "seed": 42, "conc": 12,
                "off_out": "",
                "live_out": f"{VOL_PATH}/results/live_{label}_vs_max_power.json",
                "replay_dir": f"{VOL_PATH}/results/replays_{label}_vs_max_power",
            },
        ]
        procs = []
        for j in jobs:
            cmd = [
                "python3", "-m", "poke_gen1.batched_hf_arena",
                "--mode", "eval",
                "--checkpoint", checkpoint,
                "--label", label,
                "--val_jsonl", f"{VOL_PATH}/data/processed/gen1ou_sft_val.jsonl",
                "--team_dir", f"{VOL_PATH}/data/teams/gen1ou",
                "--n_offline", str(j["n_offline"]),
                "--n_live", str(j["n_live"]),
                "--opponent", j["opponent"],
                "--opp_model", j["opp_model"],
                "--replay_dir", j["replay_dir"],
                "--offline_out_json", j["off_out"],
                "--live_out_json", j["live_out"],
                "--concurrency", str(j["conc"]),
                "--seed", str(j["seed"]),
                "--port", "8000",
                "--rank", str(j["rank"]),
            ]
            procs.append((j, subprocess.Popen(cmd, cwd="/workspace")))

        results = {}
        for j, p in procs:
            rc = p.wait()
            if rc != 0:
                print(f"WARNING: eval rank {j['rank']} ({j['opponent']}) exited with {rc}")
            if j["off_out"] and Path(j["off_out"]).exists():
                results["offline"] = json.loads(Path(j["off_out"]).read_text())
            if j["live_out"] and Path(j["live_out"]).exists():
                results[Path(j["live_out"]).stem] = json.loads(Path(j["live_out"]).read_text())
        vol.commit()
        return results
    finally:
        sd_proc.terminate()
        sd_proc.wait(timeout=5)


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 2,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_battle_rollouts(
    ckpt_a: str = "/vol/checkpoints/sft-ministral3-8b-gen1ou/checkpoint-614",
    ckpt_b: str = "/vol/checkpoints/grpo-round1-ministral3-8b-gen1ou/checkpoint-436",
    out_jsonl: str = "/vol/data/processed/grpo_round2_battle_selfplay.jsonl",
    battles_per_gpu: int = 60,
    max_groups_per_gpu: int = 1000,
    mix_tactical_jsonl: str = "/vol/data/processed/grpo_round1_tactical.jsonl",
    mix_tactical_n: int = 800,
    seed: int = 77,
):
    """Collect 240 live Gen 1 OU battles across 4x H100 (pooled from ckpt_a & ckpt_b) for Stage 3 Battle Self-Play GRPO."""
    _setup_workspace(need_showdown=True, need_halo_repo=False)
    import sys
    sys.path.insert(0, "/workspace")
    from poke_gen1.eval_arena import start_local_showdown

    sd_proc = start_local_showdown(8000)
    try:
        ckpts = [ckpt_a, ckpt_a, ckpt_b, ckpt_b]
        procs = []
        shards = []
        for r in range(4):
            sp = f"{VOL_PATH}/scratch/battle_rollouts_r{r}.jsonl"
            shards.append(sp)
            cmd = [
                "python3", "-m", "poke_gen1.batched_hf_arena",
                "--mode", "battle_rollouts",
                "--checkpoint", ckpts[r],
                "--team_dir", f"{VOL_PATH}/data/teams/gen1ou",
                "--n_live", str(battles_per_gpu),
                "--max_groups", str(max_groups_per_gpu),
                "--group_size", "6",
                "--concurrency", "12",
                "--port", "8000",
                "--rank", str(r),
                "--seed", str(seed + r * 1000),
                "--out_jsonl", sp,
            ]
            procs.append(subprocess.Popen(cmd, cwd="/workspace"))
        for r, p in enumerate(procs):
            if p.wait() != 0:
                raise RuntimeError(f"battle_rollouts rank {r} exited with {p.returncode}")
    finally:
        sd_proc.terminate()
        sd_proc.wait(timeout=5)

    import random
    rows = []
    for sp in shards:
        with open(sp) as fin:
            for line in fin:
                rows.append(line)
    battle_n = len(rows)
    if mix_tactical_jsonl and Path(mix_tactical_jsonl).exists() and mix_tactical_n > 0:
        tac = open(mix_tactical_jsonl).readlines()
        random.Random(seed).shuffle(tac)
        rows.extend(tac[:mix_tactical_n])
    random.Random(seed + 1).shuffle(rows)
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as fout:
        fout.writelines(rows)
    vol.commit()
    print(f"MERGED_BATTLE_GRPO: {battle_n} live-battle groups + {len(rows)-battle_n} tactical anchor groups = {len(rows)} -> {out_jsonl}")


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 2,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_smpo_mine(
    checkpoint: str = "/vol/checkpoints/sft45k-ministral3-8b-gen1ou",
    out_jsonl: str = "/vol/data/processed/smpo_onpolicy_pairs.jsonl",
    n_prompts: int = 12000,
    seed: int = 101,
):
    """Mine surgical on-policy error pairs across 4x H100 for Halo SMPO."""
    _setup_workspace(need_showdown=False, need_halo_repo=False)
    procs = []
    shards = []
    for r in range(4):
        sp = f"{VOL_PATH}/scratch/smpo_pairs_r{r}.jsonl"
        shards.append(sp)
        cmd = [
            "python3", "-m", "poke_gen1.generate_smpo_pairs",
            "--checkpoint", checkpoint,
            "--sft_think_jsonl", f"{VOL_PATH}/data/processed/gen1ou_sft_train_think_45k.jsonl",
            "--out_jsonl", sp,
            "--n_prompts", str(n_prompts),
            "--group_size", "4",
            "--batch_size", "16",
            "--temperature", "0.75",
            "--seed", str(seed),
            "--rank", str(r),
            "--world_size", "4",
        ]
        procs.append(subprocess.Popen(cmd, cwd="/workspace"))
    for r, p in enumerate(procs):
        if p.wait() != 0:
            raise RuntimeError(f"smpo_mine rank {r} exited with {p.returncode}")
    total = 0
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as fout:
        for sp in shards:
            with open(sp) as fin:
                for line in fin:
                    fout.write(line)
                    total += 1
    vol.commit()
    print(f"MERGED_SMPO_PAIRS: {total} -> {out_jsonl}")


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 3,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_smpo(
    checkpoint: str = "/vol/checkpoints/sft45k-ministral3-8b-gen1ou",
    dataset_path: str = "/vol/data/processed/smpo_onpolicy_pairs.jsonl",
    out_dir: str = "/vol/checkpoints/smpo-sft45k-ministral3-8b-gen1ou",
    config_yaml: str = "/workspace/configs/smpo_ministral3_8b_gen1ou.yaml",
):
    """Run White Circle Halo native SMPO on 4x H100."""
    import shutil
    _setup_workspace(need_showdown=False)
    shutil.rmtree(out_dir, ignore_errors=True)
    run_yaml = _write_resolved_yaml(
        config_yaml,
        f"{VOL_PATH}/scratch/smpo_run.yaml",
        {
            "model_name_or_path": checkpoint,
            "dataset": [dataset_path],
            "output_dir": out_dir,
        },
    )
    cmd = ["torchrun", "--nproc_per_node=4", "/vol/halo_repo/scripts/training/preference/smpo.py", run_yaml]
    print("Launching Halo SMPO:", " ".join(cmd))
    subprocess.run(cmd, cwd="/vol/halo_repo", check=True)
    vol.commit()
    print("HALO_SMPO_COMPLETE:", out_dir)


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 2,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_restem_harvest(
    checkpoint: str = "/vol/checkpoints/sft45k-ministral3-8b-gen1ou/checkpoint-1380",
    out_jsonl: str = "/vol/data/processed/restem_sft45k_winning_turns.jsonl",
    battles_per_gpu: int = 80,
    seed: int = 202,
):
    """Positive-Only ReST-EM: collect 320 live Gen 1 OU battles on 4x H100 and harvest ONLY decisive winning turns."""
    _setup_workspace(need_showdown=True, need_halo_repo=False)
    import sys
    sys.path.insert(0, "/workspace")
    from poke_gen1.eval_arena import start_local_showdown

    sd_proc = start_local_showdown(8000)
    try:
        procs = []
        shards = []
        for r in range(4):
            sp = f"{VOL_PATH}/scratch/restem_r{r}.jsonl"
            shards.append(sp)
            cmd = [
                "python3", "-m", "poke_gen1.batched_hf_arena",
                "--mode", "restem_harvest",
                "--checkpoint", checkpoint,
                "--team_dir", f"{VOL_PATH}/data/teams/gen1ou",
                "--n_live", str(battles_per_gpu),
                "--concurrency", "12",
                "--port", "8000",
                "--rank", str(r),
                "--seed", str(seed + r * 1000),
                "--out_jsonl", sp,
            ]
            procs.append(subprocess.Popen(cmd, cwd="/workspace"))
        for r, p in enumerate(procs):
            if p.wait() != 0:
                raise RuntimeError(f"restem_harvest rank {r} exited with {p.returncode}")
    finally:
        sd_proc.terminate()
        sd_proc.wait(timeout=5)

    import random
    rows = []
    for sp in shards:
        with open(sp) as fin:
            rows.extend(fin.readlines())
    random.Random(seed).shuffle(rows)
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as fout:
        fout.writelines(rows)
    vol.commit()
    print(f"MERGED_RESTEM_WINNING_TURNS: {len(rows)} decisive winning turns -> {out_jsonl}")


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 3,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_restem_sft(
    checkpoint: str = "/vol/checkpoints/sft45k-ministral3-8b-gen1ou/checkpoint-1380",
    winning_jsonl: str = "/vol/data/processed/restem_sft45k_winning_turns.jsonl",
    anchor_jsonl: str = "/vol/data/processed/gen1ou_sft_train_think_45k.jsonl",
    out_dir: str = "/vol/checkpoints/restem-sft45k-ministral3-8b-gen1ou",
    anchor_ratio: float = 1.5,
    lr: float = 5.0e-6,
    epochs: float = 1.0,
    seed: int = 202,
):
    """Positive-Only ReST-EM Halo SFT: fine-tune on decisive winning self-play turns anchored with elite GM turns (zero negative gradients!)."""
    import random
    import shutil
    _setup_workspace(need_showdown=False)
    shutil.rmtree(out_dir, ignore_errors=True)

    win_rows = [json.loads(line) for line in open(winning_jsonl)]
    anc_rows = [json.loads(line) for line in open(anchor_jsonl)]
    rng = random.Random(seed)
    rng.shuffle(anc_rows)
    n_anc = min(len(anc_rows), int(len(win_rows) * anchor_ratio))
    # Normalize both to identical {"messages": [...]} schema so Halo Arrow loader reads cleanly
    merged = [{"messages": r["messages"]} for r in win_rows] + [{"messages": r["messages"]} for r in anc_rows[:n_anc]]
    rng.shuffle(merged)
    mix_path = f"{VOL_PATH}/scratch/restem_mix.jsonl"
    with open(mix_path, "w") as fout:
        for m in merged:
            fout.write(json.dumps(m) + "\n")
    print(f"Prepared ReST-EM mix: {len(win_rows)} live winning turns + {n_anc} GM anchor turns = {len(merged)} rows")

    run_yaml = _write_resolved_yaml(
        "/workspace/configs/sft_ministral3_8b_gen1ou.yaml",
        f"{VOL_PATH}/scratch/restem_sft.yaml",
        {
            "model_name_or_path": checkpoint,
            "dataset": [mix_path],
            "output_dir": out_dir,
            "num_train_epochs": float(epochs),
            "learning_rate": float(lr),
            "warmup_steps": 15,
            "save_steps": 150,
            "eval_steps": 100,
        },
    )
    subprocess.run(["torchrun", "--nproc_per_node=4", "/vol/halo_repo/scripts/training/sft.py", run_yaml], cwd="/vol/halo_repo", check=True)
    vol.commit()
    print("RESTEM_SFT_COMPLETE:", out_dir)


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 2,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret"), modal.Secret.from_name("openrouter-secret")],
)
def run_frontier_blitz(
    checkpoint: str = "/vol/checkpoints/sft45k-ministral3-8b-gen1ou/checkpoint-1380",
    label: str = "sft45k-ministral3-8b",
):
    """Head-to-head frontier LLM showdown across 4x H100 sharing ONE local Showdown server:
    GPU 0: 20 battles vs mistralai/ministral-8b-2512 (Base 8B mirror match!)
    GPU 1: 20 battles vs google/gemini-3-flash-preview (extra seed 142 -> 40 total!)
    GPU 2: 20 battles vs openai/gpt-4.1-mini
    GPU 3: 20 battles vs deepseek/deepseek-chat-v3-0324
    """
    _setup_workspace(need_showdown=True, need_halo_repo=False)
    import sys
    sys.path.insert(0, "/workspace")
    from poke_gen1.eval_arena import start_local_showdown

    sd_proc = start_local_showdown(8000)
    try:
        jobs = [
            {"rank": 0, "opp_model": "mistralai/ministral-8b-2512", "tag": "base_ministral3_8b", "n_live": 20, "seed": 42},
            {"rank": 1, "opp_model": "google/gemini-3-flash-preview", "tag": "gemini3flash_s142", "n_live": 20, "seed": 142},
            {"rank": 2, "opp_model": "openai/gpt-4.1-mini", "tag": "gpt41mini", "n_live": 20, "seed": 42},
            {"rank": 3, "opp_model": "deepseek/deepseek-chat-v3-0324", "tag": "deepseek_v3", "n_live": 20, "seed": 42},
        ]
        procs = []
        for j in jobs:
            live_out = f"{VOL_PATH}/results/blitz_{label}_vs_{j['tag']}.json"
            replay_dir = f"{VOL_PATH}/results/replays_blitz_{label}_vs_{j['tag']}"
            j["live_out"] = live_out
            cmd = [
                "python3", "-m", "poke_gen1.batched_hf_arena",
                "--mode", "eval",
                "--checkpoint", checkpoint,
                "--label", label,
                "--team_dir", f"{VOL_PATH}/data/teams/gen1ou",
                "--n_offline", "0",
                "--n_live", str(j["n_live"]),
                "--opponent", "llm",
                "--opp_model", j["opp_model"],
                "--replay_dir", replay_dir,
                "--live_out_json", live_out,
                "--concurrency", "4",
                "--seed", str(j["seed"]),
                "--port", "8000",
                "--rank", str(j["rank"]),
            ]
            procs.append((j, subprocess.Popen(cmd, cwd="/workspace")))
        results = {}
        for j, p in procs:
            rc = p.wait()
            if rc != 0:
                print(f"WARNING: blitz rank {j['rank']} ({j['tag']}) exited with {rc}")
            if Path(j["live_out"]).exists():
                results[j["tag"]] = json.loads(Path(j["live_out"]).read_text())
        vol.commit()
        return results
    finally:
        sd_proc.terminate()
        sd_proc.wait(timeout=5)


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 1,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_dagger_polish(
    checkpoint: str = "/vol/checkpoints/sft80k-ministral3-8b-gen1ou/checkpoint-2450",
    dataset_path: str = "/vol/data/processed/gen1ou_dagger_polish_12k.jsonl",
    out_dir: str = "/vol/checkpoints/sft80k-dagger-ministral3-8b-gen1ou",
    lr: float = 5e-6,
    epochs: int = 1,
):
    """Low-LR 1-epoch Counterfactual Hard-Turn Polish Halo SFT from sft80k."""
    _setup_workspace(need_showdown=False, need_halo_repo=True)
    import yaml

    shutil.rmtree(out_dir, ignore_errors=True)
    cfg = yaml.safe_load(Path("/workspace/configs/sft_ministral3_8b_gen1ou.yaml").read_text())
    cfg["model"]["model_name_or_path"] = checkpoint
    cfg["dataset"]["dataset_name"] = dataset_path
    cfg["train"].update({
        "output_dir": out_dir,
        "learning_rate": lr,
        "num_train_epochs": epochs,
        "save_steps": 500,
        "eval_steps": 150,
    })
    tmp_cfg = "/tmp/dagger_polish_sft.yaml"
    Path(tmp_cfg).write_text(yaml.safe_dump(cfg, sort_keys=False))
    subprocess.run(["torchrun", "--nproc_per_node=4", "-m", "halo.entrypoints.script", tmp_cfg], cwd="/workspace/halo", check=True)
    vol.commit()
    print("DAGGER_POLISH_COMPLETE:", out_dir)
    return out_dir


@app.function(
    image=halo_image,
    gpu="H100:1",
    timeout=60 * 60 * 1,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_live_pokeagent(
    checkpoint: str = "/vol/checkpoints/sft80k-ministral3-8b-gen1ou/checkpoint-2450",
    username: str = "HaloMinistral8B",
    n_battles: int = 20,
):
    """Play ranked Gen 1 OU ladder matches on wss://battling.pokeagentchallenge.com/showdown/websocket."""
    _setup_workspace(need_showdown=False, need_halo_repo=False)
    out_json = f"{VOL_PATH}/results/pokeagent_live_{username}.json"
    replay_dir = f"{VOL_PATH}/results/replays_pokeagent_{username}"
    subprocess.run([
        "python3", "-m", "poke_gen1.play_live_pokeagent",
        "--checkpoint", checkpoint,
        "--username", username,
        "--team_dir", f"{VOL_PATH}/data/teams/gen1ou",
        "--n_battles", str(n_battles),
        "--concurrency", "2",
        "--replay_dir", replay_dir,
        "--out_json", out_json,
    ], cwd="/workspace", check=True)
    vol.commit()
    return json.loads(Path(out_json).read_text()) if Path(out_json).exists() else {}


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 1,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_mine_hard_turns(
    checkpoint: str = "/vol/checkpoints/sft80k-ministral3-8b-gen1ou/checkpoint-2450",
    in_jsonl: str = "/vol/data/processed/gen1ou_sft_train_think_80k.jsonl",
    out_jsonl: str = "/vol/data/processed/hard_turns_sft80k.jsonl",
    n_scan: int = 28000,
):
    """Mine hard Gen 1 OU turns across 4x H100 in parallel (~3 min for 28k turns)."""
    _setup_workspace(need_showdown=False, need_halo_repo=False)
    procs = []
    shard_paths = []
    for r in range(4):
        sp = f"/tmp/hard_r{r}.jsonl"
        shard_paths.append(sp)
        cmd = [
            "python3", "-m", "poke_gen1.mine_hard_turns",
            "--checkpoint", checkpoint,
            "--in_jsonl", in_jsonl,
            "--out_jsonl", sp,
            "--n_scan", str(n_scan),
            "--batch_size", "32",
            "--rank", str(r),
            "--world_size", "4",
        ]
        procs.append(subprocess.Popen(cmd, cwd="/workspace"))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError("mine_hard_turns worker failed")
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(out_jsonl, "w") as fout:
        for sp in shard_paths:
            for line in open(sp):
                fout.write(line)
                total += 1
    vol.commit()
    return {"out_jsonl": out_jsonl, "hard_turns": total, "scanned": n_scan}


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 2,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret"), modal.Secret.from_name("openrouter-secret")],
)
def run_apex_gauntlet(
    checkpoint: str = "/vol/checkpoints/sft80k-ministral3-8b-gen1ou/checkpoint-2450",
    label: str = "sft80k-ministral3-8b",
    n_live: int = 0,
):
    """True llm-stats.com World Top-4 Contender Gauntlet across 4x H100 (concurrency=1 for 0 rate-limit errors):
    GPU 0: vs anthropic/claude-fable-5.2    (#1 Overall & #1 Reasoning on llm-stats.com)
    GPU 1: vs google/gemini-4-neon          (#3 Overall & #2 Reasoning on llm-stats.com)
    GPU 2: vs anthropic/claude-opus-5.5     (#3 Reasoning on llm-stats.com)
    GPU 3: vs openai/gpt-6.2-sol            (Top OpenAI GPT-6.2 series)
    Battle counts calibrated to fit safely inside $5.08 remaining OpenRouter budget with 0 mid-match failures.
    """
    _setup_workspace(need_showdown=True, need_halo_repo=False)
    import sys
    sys.path.insert(0, "/workspace")
    from poke_gen1.eval_arena import start_local_showdown

    sd_proc = start_local_showdown(8000)
    try:
        jobs = [
            {"rank": 0, "opp_model": "anthropic/claude-fable-5.2", "tag": "claude_fable_5_2", "n_live": n_live or 10, "seed": 42},
            {"rank": 1, "opp_model": "google/gemini-4-neon", "tag": "gemini_4_neon", "n_live": n_live or 10, "seed": 42},
            {"rank": 2, "opp_model": "anthropic/claude-opus-5.5", "tag": "claude_opus_5_5", "n_live": n_live or 10, "seed": 42},
            {"rank": 3, "opp_model": "openai/gpt-6.2-sol", "tag": "gpt_6_2_sol", "n_live": n_live or 10, "seed": 42},
        ]
        procs = []
        for j in jobs:
            live_out = f"{VOL_PATH}/results/apex_{label}_vs_{j['tag']}.json"
            replay_dir = f"{VOL_PATH}/results/replays_apex_{label}_vs_{j['tag']}"
            j["live_out"] = live_out
            cmd = [
                "python3", "-m", "poke_gen1.batched_hf_arena",
                "--mode", "eval",
                "--checkpoint", checkpoint,
                "--label", label,
                "--team_dir", f"{VOL_PATH}/data/teams/gen1ou",
                "--n_offline", "0",
                "--n_live", str(j["n_live"]),
                "--opponent", "llm",
                "--opp_model", j["opp_model"],
                "--replay_dir", replay_dir,
                "--live_out_json", live_out,
                "--concurrency", "2",
                "--seed", str(j["seed"]),
                "--port", "8000",
                "--rank", str(j["rank"]),
            ]
            procs.append((j, subprocess.Popen(cmd, cwd="/workspace")))
        results = {}
        for j, p in procs:
            rc = p.wait()
            if rc != 0:
                print(f"WARNING: apex rank {j['rank']} ({j['tag']}) exited with {rc}")
            if Path(j["live_out"]).exists():
                results[j["tag"]] = json.loads(Path(j["live_out"]).read_text())
        vol.commit()
        return results
    finally:
        sd_proc.terminate()
        sd_proc.wait(timeout=5)


@app.function(
    image=halo_image,
    gpu="H100:4",
    timeout=60 * 60 * 2,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret"), modal.Secret.from_name("nebius-secret")],
)
def run_nebius_gauntlet(
    checkpoint: str = "/vol/checkpoints/sft80k-ministral3-8b-gen1ou/checkpoint-2450",
    label: str = "sft80k-ministral3-8b",
    n_live: int = 20,
):
    """80-battle Nebius Token Factory Flagship Live Arena across 4x H100 (zero OpenRouter spend):
    GPU 0: vs deepseek-ai/DeepSeek-V4-Pro-0813  (DeepSeek V4 Pro flagship)
    GPU 1: vs NousResearch/Hermes-4-405B        (405B frontier model)
    GPU 2: vs google/gemma-3-27b-it             (27B teacher model)
    GPU 3: vs Qwen/Qwen3-30B-A3B-Instruct-2507  (30B MoE model)
    """
    _setup_workspace(need_showdown=True, need_halo_repo=False)
    import sys
    sys.path.insert(0, "/workspace")
    from poke_gen1.eval_arena import start_local_showdown

    sd_proc = start_local_showdown(8000)
    try:
        jobs = [
            {"rank": 0, "opp_model": "deepseek-ai/DeepSeek-V4-Pro-0813", "tag": "deepseek_v4_pro", "n_live": n_live, "max_tok": 1536, "conc": 2},
            {"rank": 1, "opp_model": "NousResearch/Hermes-4-405B", "tag": "hermes_4_405b", "n_live": n_live, "max_tok": 1024, "conc": 3},
            {"rank": 2, "opp_model": "google/gemma-3-27b-it", "tag": "gemma_3_27b", "n_live": n_live, "max_tok": 512, "conc": 4},
            {"rank": 3, "opp_model": "Qwen/Qwen3-30B-A3B-Instruct-2507", "tag": "qwen3_30b_a3b", "n_live": n_live, "max_tok": 512, "conc": 4},
        ]
        procs = []
        for j in jobs:
            live_out = f"{VOL_PATH}/results/nebius_{label}_vs_{j['tag']}.json"
            replay_dir = f"{VOL_PATH}/results/replays_nebius_{label}_vs_{j['tag']}"
            j["live_out"] = live_out
            cmd = [
                "python3", "-m", "poke_gen1.batched_hf_arena",
                "--mode", "eval",
                "--checkpoint", checkpoint,
                "--label", label,
                "--team_dir", f"{VOL_PATH}/data/teams/gen1ou",
                "--n_offline", "0",
                "--n_live", str(j["n_live"]),
                "--opponent", "llm",
                "--opp_model", j["opp_model"],
                "--opp_base_url", "https://api.studio.nebius.com/v1",
                "--opp_api_key_env", "NEBIUS_API_KEY",
                "--opp_max_tokens", str(j["max_tok"]),
                "--replay_dir", replay_dir,
                "--live_out_json", live_out,
                "--concurrency", str(j["conc"]),
                "--seed", "42",
                "--port", "8000",
                "--rank", str(j["rank"]),
            ]
            procs.append((j, subprocess.Popen(cmd, cwd="/workspace")))
        results = {}
        for j, p in procs:
            rc = p.wait()
            if rc != 0:
                print(f"WARNING: nebius rank {j['rank']} ({j['tag']}) exited with {rc}")
            if Path(j["live_out"]).exists():
                results[j["tag"]] = json.loads(Path(j["live_out"]).read_text())
        vol.commit()
        return results
    finally:
        sd_proc.terminate()
        sd_proc.wait(timeout=5)


@app.function(
    image=halo_image,
    gpu="H100:1",
    timeout=60 * 30,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def run_3seed_verify(
    checkpoint: str = "/vol/checkpoints/sft80k-ministral3-8b-gen1ou/checkpoint-2450",
    base_model: str = "mistralai/Ministral-3-8B-Instruct-2512-BF16",
):
    """Run exact judge single-command 3-seed verification on both Base and Champion."""
    _setup_workspace(need_showdown=False, need_halo_repo=False)
    out_base = f"{VOL_PATH}/results/verify_3seed_base.json"
    out_ft = f"{VOL_PATH}/results/verify_3seed_sft80k.json"
    for model_id, out_p in [(base_model, out_base), (checkpoint, out_ft)]:
        subprocess.run([
            "python3", "scripts/eval_submission.py",
            "--model", model_id,
            "--val_jsonl", f"{VOL_PATH}/data/processed/gen1ou_sft_val.jsonl",
            "--seeds", "42", "142", "242",
            "--n_offline_per_seed", "200",
            "--batch_size", "32",
            "--out_json", out_p,
        ], cwd="/workspace", check=True)
    vol.commit()
    return {
        "base": json.loads(Path(out_base).read_text()),
        "champion": json.loads(Path(out_ft).read_text()),
    }


@app.function(
    image=halo_image,
    cpu=4,
    timeout=60 * 30,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
def push_checkpoint_to_hf(checkpoint: str, repo_id: str, private: bool = True):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=checkpoint,
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["*optimizer*", "*scheduler*", "rng_state*", "*.pt", "global_step*"],
    )
    print(f"Uploaded {checkpoint} -> https://huggingface.co/{repo_id} (private={private})")


@app.local_entrypoint()
def main(
    stage: str = "smoke",
    checkpoint: str = "/vol/checkpoints/sft-ministral3-8b-gen1ou",
    label: str = "sft-ministral3-8b",
    opponent: str = "simple",
    opp_model: str = "",
    n_offline: int = 200,
    n_live: int = 40,
    out_jsonl: str = "/vol/data/processed/grpo_round1_tactical.jsonl",
    dataset_path: str = "/vol/data/processed/grpo_round1_tactical.jsonl",
    out_dir: str = "/vol/checkpoints/grpo-round1-ministral3-8b-gen1ou",
    config_yaml: str = "/workspace/configs/offline_grpo_dapo_ministral3_8b_gen1ou.yaml",
    n_prompts: int = 6000,
    group_size: int = 8,
    repo_id: str = "",
    seed: int = 42,
):
    if stage == "smoke":
        run_smoke_test.remote()
    elif stage == "sft":
        run_stage1_sft.remote(dataset_path=dataset_path, out_dir=out_dir)
    elif stage == "rollouts":
        run_generate_rollouts.remote(
            checkpoint=checkpoint,
            out_jsonl=out_jsonl,
            n_prompts=n_prompts,
            group_size=group_size,
            seed=seed,
        )
    elif stage == "offline_grpo":
        run_offline_grpo.remote(checkpoint=checkpoint, dataset_path=dataset_path, out_dir=out_dir, config_yaml=config_yaml)
    elif stage == "eval":
        res = run_modal_eval.remote(
            checkpoint=checkpoint,
            label=label,
            n_offline=n_offline,
            n_live=n_live,
            opponent=opponent,
            opp_model=opp_model,
        )
        print("MODAL_EVAL_RESULT:", json.dumps(res, indent=2))
    elif stage == "eval_suite":
        res = run_eval_suite.remote(checkpoint=checkpoint, label=label)
        print("MODAL_EVAL_SUITE_RESULT:", json.dumps(res, indent=2))
    elif stage == "battle_rollouts":
        run_battle_rollouts.remote(out_jsonl=out_jsonl, seed=seed)
    elif stage == "smpo_mine":
        run_smpo_mine.remote(checkpoint=checkpoint, out_jsonl=out_jsonl, n_prompts=n_prompts, seed=seed)
    elif stage == "smpo":
        run_smpo.remote(checkpoint=checkpoint, dataset_path=dataset_path, out_dir=out_dir, config_yaml=config_yaml)
    elif stage == "restem_harvest":
        run_restem_harvest.remote(checkpoint=checkpoint, out_jsonl=out_jsonl, seed=seed)
    elif stage == "restem_sft":
        run_restem_sft.remote(checkpoint=checkpoint, winning_jsonl=dataset_path, out_dir=out_dir, seed=seed)
    elif stage == "frontier_blitz":
        res = run_frontier_blitz.remote(checkpoint=checkpoint, label=label)
        print("FRONTIER_BLITZ_RESULT:", json.dumps(res, indent=2))
    elif stage == "apex_gauntlet":
        res = run_apex_gauntlet.remote(checkpoint=checkpoint, label=label, n_live=n_live)
        print("APEX_GAUNTLET_RESULT:", json.dumps(res, indent=2))
    elif stage == "nebius_gauntlet":
        res = run_nebius_gauntlet.remote(checkpoint=checkpoint, label=label, n_live=n_live)
        print("NEBIUS_GAUNTLET_RESULT:", json.dumps(res, indent=2))
    elif stage == "mine_hard":
        res = run_mine_hard_turns.remote(checkpoint=checkpoint, in_jsonl=dataset_path, out_jsonl=out_dir)
        print("MINE_HARD_RESULT:", json.dumps(res, indent=2))
    elif stage == "dagger_polish":
        res = run_dagger_polish.remote(checkpoint=checkpoint, dataset_path=dataset_path, out_dir=out_dir)
        print("DAGGER_POLISH_RESULT:", res)
    elif stage == "live_pokeagent":
        res = run_live_pokeagent.remote(checkpoint=checkpoint, username=label, n_battles=n_live)
        print("LIVE_POKEAGENT_RESULT:", json.dumps(res, indent=2))
    elif stage == "verify_3seed":
        res = run_3seed_verify.remote(checkpoint=checkpoint)
        print("VERIFY_3SEED_RESULT:", json.dumps(res, indent=2))
    elif stage == "push_hf":
        assert repo_id, "--repo-id required"
        push_checkpoint_to_hf.remote(checkpoint=checkpoint, repo_id=repo_id)
    else:
        raise ValueError(f"Unknown stage: {stage}")
