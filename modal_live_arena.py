"""Scale-to-zero Modal FastAPI server hosting LIVE interactive Gen 1 OU Pokemon Showdown battles
against our Halo-trained 8B Ministral-3-8B Champion (`premxai/ministral-3-8b-gen1ou-halo`).

Deploy once:
  modal deploy modal_live_arena.py

Endpoints (CORS enabled for Lovable / any browser):
  GET  /health               -> status + model info
  POST /api/battle/new       -> start a live battle (mode: human_vs_halo | halo_vs_heuristic | halo_vs_halo)
  POST /api/battle/step      -> advance 1 turn (human choice or AI step) -> returns arena state + live <think> trace
  GET  /api/replays          -> 18 real saved Showdown victory replays
"""
import json
import os
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

APP_NAME = "halo-gen1ou-live-arena"
app = modal.App(APP_NAME)
vol = modal.Volume.from_name("halo-gen1ou-vol", create_if_missing=True)
VOL_PATH = "/vol"

arena_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0", add_python=None)
    .apt_install("nodejs", "npm", "git")
    .pip_install("fastapi", "uvicorn", "pydantic", "poke-env", "huggingface_hub", "pyyaml")
    .add_local_dir("poke_gen1", remote_path="/workspace/poke_gen1")
    .add_local_file("competition/demo_data.json", remote_path="/workspace/demo_data.json")
)


@app.cls(
    image=arena_image,
    gpu="A100",
    scaledown_window=180,
    min_containers=0,
    max_containers=1,
    timeout=600,
    volumes={VOL_PATH: vol},
    secrets=[modal.Secret.from_name("hf-secret")],
)
class LiveGen1OUArena:
    @modal.enter()
    def startup(self):
        import sys
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        sys.path.insert(0, "/workspace")
        os.chdir("/workspace")
        os.environ["PATH"] = f"{VOL_PATH}/node22/bin:" + os.environ.get("PATH", "")

        from poke_gen1.live_battle_sim import pack_showdown_team

        self.showdown_bin = f"{VOL_PATH}/pokemon-showdown/pokemon-showdown"
        team_files = sorted(Path(f"{VOL_PATH}/data/teams/gen1ou").glob("*.gen1ou_team"))
        self.packed_teams = [pack_showdown_team(p.read_text()) for p in team_files]

        ckpt = f"{VOL_PATH}/checkpoints/sft80k-ministral3-8b-gen1ou/checkpoint-2450"
        self.tok = AutoTokenizer.from_pretrained(ckpt)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            ckpt, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda:0").eval()
        self.model.generation_config.max_length = None

        self._gen_lock = threading.Lock()
        self._lb_lock = threading.Lock()
        self.sessions: Dict[str, Any] = {}
        self._sprite_cache: Dict[str, tuple[bytes, str]] = {}
        self.lb_path = Path(f"{VOL_PATH}/results/live_challenger_leaderboard.json")
        self.lb_path.parent.mkdir(parents=True, exist_ok=True)
        self.demo_replays = json.loads(Path("/workspace/demo_data.json").read_text()).get("replays", [])
        print(f"LiveGen1OUArena ready: {len(self.packed_teams)} Gen 1 OU teams, model loaded on cuda:0")

    def _load_matches(self) -> List[Dict[str, Any]]:
        if self.lb_path.exists():
            try:
                return json.loads(self.lb_path.read_text())
            except Exception:
                return []
        return []

    def _record_human_match(self, sess: Any, state: Dict[str, Any]):
        if sess.mode != "human_vs_halo" or not sess.ended or sess.recorded:
            return
        with self._lb_lock:
            if sess.recorded:
                return
            sess.recorded = True
            matches = self._load_matches()
            winner = state.get("winner") or ""
            if winner == sess.p1_name:
                outcome = "human_win"
            elif winner == "Halo-8B":
                outcome = "halo_win"
            else:
                outcome = "tie"
            p1_alive = sum(1 for p in state["p1"]["party"] if not p.get("fainted"))
            p2_alive = sum(1 for p in state["p2"]["party"] if not p.get("fainted"))
            matches.append({
                "battle_id": sess.battle_id,
                "player_name": sess.player_name,
                "outcome": outcome,
                "winner": winner,
                "turns": state.get("turn", 0),
                "player_alive": p1_alive,
                "halo_alive": p2_alive,
                "timestamp": int(time.time()),
            })
            self.lb_path.write_text(json.dumps(matches[-500:], indent=2))
            try:
                vol.commit()
            except Exception:
                pass

    def _build_leaderboard(self) -> Dict[str, Any]:
        with self._lb_lock:
            matches = self._load_matches()
        halo_wins = sum(1 for m in matches if m["outcome"] == "halo_win")
        human_wins = sum(1 for m in matches if m["outcome"] == "human_win")
        ties = sum(1 for m in matches if m["outcome"] == "tie")
        by_player: Dict[str, Dict[str, Any]] = {}
        for m in matches:
            name = m["player_name"]
            row = by_player.setdefault(
                name,
                {"player_name": name, "wins": 0, "losses": 0, "ties": 0, "battles": 0, "best_turns": None, "last_played": 0},
            )
            row["battles"] += 1
            row["last_played"] = max(row["last_played"], m.get("timestamp", 0))
            if m["outcome"] == "human_win":
                row["wins"] += 1
                t = m.get("turns", 999)
                row["best_turns"] = t if row["best_turns"] is None else min(row["best_turns"], t)
            elif m["outcome"] == "halo_win":
                row["losses"] += 1
            else:
                row["ties"] += 1
        standings = []
        for row in by_player.values():
            row["win_rate"] = round(100.0 * row["wins"] / max(1, row["battles"]), 1)
            standings.append(row)
        standings.sort(key=lambda r: (-r["wins"], -r["win_rate"], r["best_turns"] or 9999, -r["battles"]))
        return {
            "summary": {
                "total_battles": len(matches),
                "halo_wins": halo_wins,
                "human_wins": human_wins,
                "ties": ties,
                "halo_win_rate": round(100.0 * halo_wins / max(1, len(matches)), 1) if matches else 0.0,
            },
            "standings": standings[:50],
            "recent_matches": list(reversed(matches[-20:])),
        }

    def _generate_move(self, msgs: List[Dict[str, str]]) -> str:
        import torch
        with self._gen_lock, torch.inference_mode():
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = self.tok([text], return_tensors="pt", truncation=True, max_length=1024).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            out_ids = self.model.generate(
                **enc,
                max_new_tokens=150,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
                eos_token_id=self.tok.eos_token_id,
            )
            return self.tok.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)[0].strip()

    def _cleanup_old_sessions(self):
        now = time.time()
        stale = [k for k, s in self.sessions.items() if now - s.last_used > 600]
        for k in stale:
            self.sessions[k].close()
            del self.sessions[k]

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, HTTPException, Request, Response
        from fastapi.middleware.cors import CORSMiddleware
        import re, urllib.request

        from poke_gen1.live_battle_sim import ShowdownLiveSession

        api = FastAPI(title="Halo Ministral-3-8B Live Gen 1 OU Arena")
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @api.get("/health")
        def health():
            return {
                "status": "ok",
                "model": "premxai/ministral-3-8b-gen1ou-halo",
                "n_teams": len(self.packed_teams),
                "active_battles": len(self.sessions),
            }

        @api.get("/api/replays")
        def replays():
            return {"replays": self.demo_replays}

        @api.get("/api/leaderboard")
        def leaderboard():
            return self._build_leaderboard()

        @api.get("/api/sprite/{view}/{sprite_id}")
        def sprite_proxy(view: str, sprite_id: str):
            sid = re.sub(r"[^a-z0-9-]", "", sprite_id.lower())
            if view not in ("front", "back") or not sid:
                raise HTTPException(status_code=400, detail="Invalid sprite request")
            key = f"{view}:{sid}"
            if key not in self._sprite_cache:
                urls = (
                    [
                        f"https://play.pokemonshowdown.com/sprites/gen5ani/{sid}.gif",
                        f"https://play.pokemonshowdown.com/sprites/gen1/{sid}.png",
                    ]
                    if view == "front"
                    else [
                        f"https://play.pokemonshowdown.com/sprites/gen5ani-back/{sid}.gif",
                        f"https://play.pokemonshowdown.com/sprites/gen1-back/{sid}.png",
                    ]
                )
                data, ctype = None, "image/gif"
                for u in urls:
                    try:
                        req_u = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
                        with urllib.request.urlopen(req_u, timeout=10) as resp:
                            data = resp.read()
                            ctype = resp.headers.get("content-type", "image/gif")
                            break
                    except Exception:
                        continue
                if not data:
                    raise HTTPException(status_code=404, detail="Sprite not found")
                self._sprite_cache[key] = (data, ctype)
            data, ctype = self._sprite_cache[key]
            return Response(
                content=data,
                media_type=ctype,
                headers={"Cache-Control": "public, max-age=86400"},
            )

        @api.post("/api/battle/new")
        async def new_battle(request: Request):
            try:
                body = await request.json()
            except Exception:
                body = {}
            self._cleanup_old_sessions()
            mode = body.get("mode", "human_vs_halo")
            if mode not in ("human_vs_halo", "halo_vs_heuristic", "halo_vs_halo"):
                mode = "human_vs_halo"
            seed = body.get("seed")
            player_name = str(body.get("player_name") or "Challenger")
            rng = random.Random(seed) if seed is not None else random.Random()
            t1, t2 = rng.sample(self.packed_teams, 2)
            bid = uuid.uuid4().hex[:10]
            sess = ShowdownLiveSession(
                battle_id=bid,
                mode=mode,
                team1_packed=t1,
                team2_packed=t2,
                showdown_bin=self.showdown_bin,
                player_name=player_name,
            )
            self.sessions[bid] = sess
            return sess.to_ui_state()

        @api.post("/api/battle/step")
        async def step_battle(request: Request):
            body = await request.json()
            sess = self.sessions.get(body.get("battle_id", ""))
            if sess is None:
                raise HTTPException(status_code=404, detail="Battle session not found or expired; start a new battle.")
            t0 = time.time()
            state = sess.step(body.get("choice"), self._generate_move)
            state["latency_ms"] = round((time.time() - t0) * 1000, 1)
            if state.get("ended"):
                self._record_human_match(sess, state)
                state["leaderboard"] = self._build_leaderboard()
            return state

        return api
