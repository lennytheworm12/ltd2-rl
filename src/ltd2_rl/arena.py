"""Playable 2v2 Human-vs-Bot Arena engine and reusable PolicyAdvisor inference pipeline.

Provides two cleanly decoupled library abstractions:
1. `PolicyAdvisor`: Takes a loaded `Ltd2ActorCritic` checkpoint and a live env state dict,
   returning masked action recommendations, probabilities, and win-probability estimates.
2. `HumanArenaSession`: Runs an interactive strict-fog-of-war 1v1/2v2 match where a human
   controls Slot 1 (West) alongside an AI ally (`nn`, `platinum`, `gold`, or `heuristic`)
   against two AI opponents, recording complete human match traces for post-game analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import threading
from typing import Any

import ltd2_env_rs
import numpy as np
import torch
import torch.nn.functional as F

from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import (
    Ltd2ActorCritic,
    _safe_masked_logits,
    load_checkpoint,
    masks_np_to_torch,
    v2_extras_np_to_torch,
)

ACTION_LABELS: dict[int, str] = {
    int(ActionType.PASS): "Pass / Ready",
    int(ActionType.CHOOSE_VARIANT): "Mastermind",
    int(ActionType.BUILD): "Build",
    int(ActionType.UPGRADE): "Upgrade",
    int(ActionType.SELL): "Sell",
    int(ActionType.DOWNGRADE): "Downgrade",
    int(ActionType.TRAIN_WORKER): "Train Worker",
    int(ActionType.HIRE_MERC): "Hire Merc",
    int(ActionType.RESEARCH_KING): "King Upgrade",
    int(ActionType.USE_TOWER_ABILITY): "Tower Ability",
    int(ActionType.CHOOSE_SPELL): "Legion Spell",
    int(ActionType.PLACE_CHAMPION): "Champion",
    int(ActionType.REROLL): "Reroll",
    int(ActionType.MONEYLENDER): "Moneylender",
}

KING_LABELS: tuple[str, str, str] = ("Upgrade King Attack", "Upgrade King Spell", "Upgrade King Regen")


def pretty_id(raw_id: str) -> str:
    s = raw_id
    for suf in ("_unit_id", "_powerup_id", "_ability_id", "_spell_id", "_research_id"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return " ".join(w.capitalize() for w in s.split("_") if w)


def short_name(name: str) -> str:
    parts = name.strip().split()
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:7]
    return (parts[0][:3] + " " + parts[1][:3]).strip()


def _select_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class PolicyAdvisor:
    """Reusable inference wrapper over a trained `Ltd2ActorCritic` checkpoint."""

    def __init__(self, ckpt_path: str | Path, device: str = "auto") -> None:
        self.ckpt_path = Path(ckpt_path)
        self.device = _select_device(device)
        self.model, self.extra = load_checkpoint(self.ckpt_path, device=self.device)
        self.model.eval()

    @property
    def half_tile(self) -> bool:
        return bool(self.model.cfg.half_tile)

    @torch.no_grad()
    def act(
        self,
        state: dict[str, np.ndarray],
        *,
        deterministic: bool = False,
        temperature: float = 0.85,
    ) -> tuple[int, int, int, float]:
        """Selects one legal `(atype, arg0, arg1)` plus scalar value estimate `V(s)` in `[-1, 1]`."""
        obs_t = torch.from_numpy(np.ascontiguousarray(state["obs"])).to(
            device=self.device, dtype=torch.float32
        )
        extras_t = v2_extras_np_to_torch(state, self.device)
        masks_t = masks_np_to_torch(state, self.device)
        at, a0, a1, _lp, _ent, val = self.model.act(
            obs_t,
            masks_t,
            deterministic=deterministic,
            need_entropy=False,
            temperature=temperature,
            extras=extras_t,
        )
        return int(at[0].item()), int(a0[0].item()), int(a1[0].item()), float(val[0].item())

    @torch.no_grad()
    def advise(
        self,
        state: dict[str, np.ndarray],
        vocab_info: dict[str, Any],
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Returns win probability estimate and top-K legal action types + greedy recommendation."""
        obs_t = torch.from_numpy(np.ascontiguousarray(state["obs"])).to(
            device=self.device, dtype=torch.float32
        )
        extras_t = v2_extras_np_to_torch(state, self.device)
        masks_t = masks_np_to_torch(state, self.device)

        h, cell_feats = self.model.encode_with_spatial(obs_t, extras=extras_t)
        v_raw = self.model.value_head(h)
        val = float(self.model.value_logits_to_scalar(v_raw)[0].item())
        win_prob = float(np.clip(0.5 * (val + 1.0), 0.0, 1.0))

        at_raw = self.model.action_type_head(h)
        at_logits, _ = _safe_masked_logits(at_raw, masks_t["action_types"])
        at_probs = F.softmax(at_logits, dim=-1)[0].cpu().numpy()
        legal_at = state["action_types"][0]

        ranked = sorted(
            (
                {
                    "atype": int(i),
                    "label": ACTION_LABELS.get(int(i), str(i)),
                    "prob": round(float(at_probs[i]), 4),
                }
                for i in range(len(at_probs))
                if bool(legal_at[i])
            ),
            key=lambda x: -x["prob"],
        )[:top_k]

        g_at, g_a0, g_a1, _ = self.act(state, deterministic=True, temperature=1.0)
        return {
            "value": round(val, 4),
            "win_prob": round(win_prob, 4),
            "top_action_types": ranked,
            "recommended": {
                "atype": g_at,
                "arg0": g_a0,
                "arg1": g_a1,
                "label": format_action_label(g_at, g_a0, g_a1, vocab_info),
            },
        }


def format_action_label(
    atype: int, arg0: int, arg1: int, vocab_info: dict[str, Any]
) -> str:
    umeta = vocab_info.get("unit_meta", {})
    cols = int(vocab_info.get("grid_cols", 9))

    def _uname(uid: str) -> str:
        info = umeta.get(uid)
        return str(info["name"]) if info and info.get("name") else pretty_id(uid)

    if atype == int(ActionType.PASS):
        return "Pass / Ready"
    if atype == int(ActionType.CHOOSE_VARIANT):
        variants = vocab_info["variants"]
        return f"Mastermind: {variants[arg0] if 0 <= arg0 < len(variants) else arg0}"
    if atype == int(ActionType.BUILD):
        fighters = vocab_info["fighters"]
        ut = fighters[arg0] if 0 <= arg0 < len(fighters) else str(arg0)
        r, c = divmod(arg1, cols)
        return f"Build {_uname(ut)} @ (r{r}, c{c})"
    if atype == int(ActionType.UPGRADE):
        fighters = vocab_info["fighters"]
        ut = fighters[arg1] if 0 <= arg1 < len(fighters) else str(arg1)
        return f"Upgrade tower #{arg0 + 1} -> {_uname(ut)}"
    if atype == int(ActionType.SELL):
        return f"Sell tower #{arg0 + 1}"
    if atype == int(ActionType.DOWNGRADE):
        return f"Downgrade tower #{arg0 + 1}"
    if atype == int(ActionType.TRAIN_WORKER):
        return "Train Worker"
    if atype == int(ActionType.HIRE_MERC):
        mercs = vocab_info["mercs"]
        ut = mercs[arg0] if 0 <= arg0 < len(mercs) else str(arg0)
        return f"Send {_uname(ut)}"
    if atype == int(ActionType.RESEARCH_KING):
        return KING_LABELS[arg0] if 0 <= arg0 < len(KING_LABELS) else f"King Upg #{arg0}"
    if atype == int(ActionType.USE_TOWER_ABILITY):
        abs_list = vocab_info["tower_abilities"]
        ab_id = abs_list[arg1] if 0 <= arg1 < len(abs_list) else str(arg1)
        ab_meta = vocab_info.get("ability_meta", {}).get(ab_id)
        ab_nm = ab_meta[0] if ab_meta else pretty_id(ab_id)
        return f"Ability {ab_nm} on tower #{arg0 + 1}"
    if atype == int(ActionType.CHOOSE_SPELL):
        spells = vocab_info["spells"]
        sp = spells[arg0] if 0 <= arg0 < len(spells) else str(arg0)
        return f"Spell: {pretty_id(sp)}"
    if atype == int(ActionType.PLACE_CHAMPION):
        return f"Place Champion on tower #{arg0 + 1}"
    if atype == int(ActionType.REROLL):
        return "Redraw" if arg0 else "Reroll"
    if atype == int(ActionType.MONEYLENDER):
        return "Moneylender"
    return f"Action({atype}, {arg0}, {arg1})"


@dataclass
class ArenaConfig:
    map_dir: str
    ckpt_path: str
    mode: str = "2v2"
    human_slot: int = 1
    ally_bot: str = "nn"  # "nn" | "platinum" | "gold" | "heuristic"
    enemy_bot: str = "nn"  # "nn" | "platinum" | "gold" | "heuristic"
    seed: int = 4242
    max_waves: int = 21
    deterministic: bool = False
    temperature: float = 0.85
    device: str = "auto"
    record_dir: str = "runs/human_games"


class HumanArenaSession:
    """Thread-safe interactive match controller: Human (Slot 1) + AI Ally vs AI Opponents."""

    def __init__(self, cfg: ArenaConfig) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        self.advisor = PolicyAdvisor(cfg.ckpt_path, device=cfg.device)
        self.half_tile = self.advisor.half_tile
        ht_kw = {"half_tile": True} if self.half_tile else {}
        self.bridge = ltd2_env_rs.EnvBridge(cfg.map_dir, **ht_kw)
        self.vocab_info = self.bridge.vocab_info()
        self.grid_rows = int(self.vocab_info["grid_rows"])
        self.grid_cols = int(self.vocab_info["grid_cols"])
        self.grid_cells = int(self.vocab_info["grid_cells"])

        self.vec: Any = None
        self.state: dict[str, np.ndarray] = {}
        self.done: bool = False
        self.winner: str | None = None
        self.human_actions: list[dict[str, Any]] = []
        self.wave_snapshots: list[dict[str, Any]] = []
        self.recent_events: list[str] = []
        self.trace_saved_path: str | None = None
        self._last_recorded_hist_len = 0
        self.auto_income: bool = False
        self.combat_checkpoint_interval_ms: int = 2000

        self.new_game(
            seed=cfg.seed,
            ally_bot=cfg.ally_bot,
            enemy_bot=cfg.enemy_bot,
            deterministic=cfg.deterministic,
        )

    def new_game(
        self,
        *,
        seed: int | None = None,
        ally_bot: str | None = None,
        enemy_bot: str | None = None,
        deterministic: bool | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if seed is not None:
                self.cfg.seed = int(seed)
            if ally_bot is not None:
                self.cfg.ally_bot = str(ally_bot)
            if enemy_bot is not None:
                self.cfg.enemy_bot = str(enemy_bot)
            if deterministic is not None:
                self.cfg.deterministic = bool(deterministic)

            ht_kw: dict[str, Any] = {
                "anti_loop_exempt_slot": self.cfg.human_slot,
                "pre_income_ms": 100,
            }
            if self.half_tile:
                ht_kw["half_tile"] = True
            self.vec = ltd2_env_rs.PyVecEnv(
                self.cfg.map_dir,
                mode=self.cfg.mode,
                num_envs=1,
                base_seed=self.cfg.seed,
                max_waves=self.cfg.max_waves,
                combat_checkpoint_interval_ms=self.combat_checkpoint_interval_ms,
                auto_reset=False,
                num_threads=1,
                **ht_kw,
            )
            self.state = self.vec.reset_all()
            self.done = False
            self.winner = None
            self.human_actions = []
            self.wave_snapshots = []
            self.recent_events = [
                f"Match started (seed={self.cfg.seed}, mode={self.cfg.mode}, "
                f"Ally={self.cfg.ally_bot.upper()}, Enemies={self.cfg.enemy_bot.upper()})."
            ]
            self.trace_saved_path = None
            self._last_recorded_hist_len = 0
            self._advance_ai_turns_locked(skip_human_combat=False)
            return self._build_payload_locked(include_advisor=False)

    def _controller_for_slot(self, slot: int) -> str:
        if slot == self.cfg.human_slot:
            return "human"
        human_west = self.cfg.human_slot <= 4
        if (slot <= 4) == human_west:
            return self.cfg.ally_bot
        return self.cfg.enemy_bot

    def _step_one_locked(self, at: int, a0: int, a1: int) -> None:
        self.state = self.vec.step_all(
            np.array([at], dtype=np.uint8),
            np.array([a0], dtype=np.int32),
            np.array([a1], dtype=np.int32),
        )
        if bool(self.state["dones"][0]):
            self.done = True
            w = int(self.state["winners"][0])
            self.winner = "west" if w == 1 else ("east" if w == -1 else "draw")
            self._sync_wave_snapshots_locked()
            self._save_trace_locked()

    def _sync_wave_snapshots_locked(self) -> None:
        view = json.loads(self.vec.public_view_json(0, self.cfg.human_slot))
        wh = view.get("wave_history") or []
        if len(wh) <= self._last_recorded_hist_len:
            return
        sv = view.get("self_view") or {}
        av = view.get("ally_view") or {}
        wk = view.get("west_king") or {}
        ek = view.get("east_king") or {}
        for entry in wh[self._last_recorded_hist_len :]:
            w_num = int(entry.get("wave", 0))
            ls = entry.get("lane_status") or {}
            ms = entry.get("mercs_sent_to") or {}
            def _leak(sl: int) -> int:
                st = ls.get(str(sl)) or ls.get(sl) or {}
                return 0 if st.get("cleared") else int(st.get("leak_pct", 0))
            def _mercs_str(sl: int) -> str:
                arr = ms.get(str(sl)) or ms.get(sl) or []
                if not arr:
                    return "none"
                return ", ".join(
                    f"{m.get('count', 1)}x {pretty_id(m.get('unit_type', ''))}" for m in arr
                )
            snap = {
                "wave": w_num,
                "self_leak": _leak(1),
                "ally_leak": _leak(2),
                "enemy5_leak": _leak(5),
                "enemy6_leak": _leak(6),
                "sent_to_self": _mercs_str(1),
                "sent_to_enemy": _mercs_str(5),
                "self_workers": round(float(sv.get("workers", 0.0)), 2),
                "self_value": int(sv.get("value", 0)),
                "ally_workers": round(float(av.get("workers", 0.0)), 2) if av else 0.0,
                "ally_value": int(av.get("value", 0)) if av else 0,
                "west_king_hp_pct": round(
                    100.0 * float(wk.get("hp", 0.0)) / max(1.0, float(wk.get("max_hp", 1.0))), 1
                ),
                "east_king_hp_pct": round(
                    100.0 * float(ek.get("hp", 0.0)) / max(1.0, float(ek.get("max_hp", 1.0))), 1
                ),
            }
            self.wave_snapshots.append(snap)
            self.recent_events.append(
                f"Wave {w_num} cleared — You leak {snap['self_leak']}%, Ally {snap['ally_leak']}% | "
                f"Enemies {snap['enemy5_leak']}%/{snap['enemy6_leak']}% | Sent to you: {snap['sent_to_self']}"
            )
        self._last_recorded_hist_len = len(wh)
        if len(self.recent_events) > 80:
            self.recent_events = self.recent_events[-80:]

    def _pick_auto_income_merc_locked(self) -> int | None:
        """Selects the highest-income legal pure-income merc (matching LTD2's IncomeSends)."""
        if self.done or not bool(self.state["action_types"][0, int(ActionType.HIRE_MERC)]):
            return None
        merc_mask = self.state["mercs"][0]
        mercs = self.vocab_info["mercs"]
        umeta = self.vocab_info.get("unit_meta", {})
        best_pure: tuple[int, int, int] | None = None
        best_any: tuple[int, int, int] | None = None
        for mi in np.flatnonzero(merc_mask):
            m_idx = int(mi)
            info = umeta.get(mercs[m_idx], {})
            m_cost = int(info.get("mythium_cost", 0))
            inc = int(info.get("income_bonus", 0))
            if m_cost <= 0 or inc <= 0:
                continue
            key = (inc, -m_cost, -m_idx)
            if inc * 10 >= m_cost * 3:
                if best_pure is None or key > best_pure:
                    best_pure = key
            if best_any is None or key > best_any:
                best_any = key
        chosen = best_pure if best_pure is not None else best_any
        return -chosen[2] if chosen is not None else None

    def _run_auto_income_locked(self) -> None:
        """Spends available mythium on income mercs for the human slot when Auto-Income is ON."""
        if not self.auto_income or self.done:
            return
        for _ in range(16):
            if self.done or int(self.state["current_slots"][0]) != self.cfg.human_slot:
                break
            m_idx = self._pick_auto_income_merc_locked()
            if m_idx is None:
                break
            lbl = format_action_label(int(ActionType.HIRE_MERC), m_idx, 0, self.vocab_info)
            self.recent_events.append(f"[You Auto-Inc] {lbl}")
            if len(self.recent_events) > 80:
                self.recent_events = self.recent_events[-80:]
            self._step_one_locked(int(ActionType.HIRE_MERC), m_idx, 0)
            self._sync_wave_snapshots_locked()

    def set_auto_income(self, enabled: bool, *, include_advisor: bool = False) -> dict[str, Any]:
        with self.lock:
            self.auto_income = bool(enabled)
            if self.auto_income and not self.done and int(self.state["current_slots"][0]) == self.cfg.human_slot:
                if int(self.state["phases"][0]) == 1:
                    self._run_auto_income_locked()
            return self._build_payload_locked(include_advisor=include_advisor)

    def _advance_ai_turns_locked(self, *, skip_human_combat: bool) -> None:
        guard = 0
        while not self.done and guard < 6000:
            cur_slot = int(self.state["current_slots"][0])
            cur_phase = int(self.state["phases"][0])
            if cur_slot == self.cfg.human_slot:
                if cur_phase in (1, 2) and self.auto_income:
                    self._run_auto_income_locked()
                    if self.done or int(self.state["current_slots"][0]) != self.cfg.human_slot:
                        guard += 1
                        continue
                if skip_human_combat and cur_phase in (1, 2):
                    self._step_one_locked(int(ActionType.PASS), 0, 0)
                    self._sync_wave_snapshots_locked()
                    guard += 1
                    continue
                break

            ctrl = self._controller_for_slot(cur_slot)
            if ctrl == "platinum":
                pa, p0, p1 = self.vec.platinum_actions()
                at, a0, a1 = int(pa[0]), int(p0[0]), int(p1[0])
            elif ctrl == "gold":
                ga, g0, g1 = self.vec.gold_actions()
                at, a0, a1 = int(ga[0]), int(g0[0]), int(g1[0])
            elif ctrl == "heuristic":
                ha, h0, h1 = self.vec.heuristic_actions()
                at, a0, a1 = int(ha[0]), int(h0[0]), int(h1[0])
            else:
                at, a0, a1, _ = self.advisor.act(
                    self.state,
                    deterministic=self.cfg.deterministic,
                    temperature=self.cfg.temperature,
                )

            # Log only public/ally actions — strict fog-of-war hides enemy Build-phase actions.
            if (cur_slot <= 4) == (self.cfg.human_slot <= 4) and at != int(ActionType.PASS):
                lbl = format_action_label(at, a0, a1, self.vocab_info)
                self.recent_events.append(f"[Ally S{cur_slot}] {lbl}")
                if len(self.recent_events) > 80:
                    self.recent_events = self.recent_events[-80:]

            self._step_one_locked(at, a0, a1)
            self._sync_wave_snapshots_locked()
            guard += 1

    def apply_human_action(
        self,
        atype: int,
        arg0: int = 0,
        arg1: int = 0,
        *,
        skip_combat: bool = False,
        include_advisor: bool = False,
    ) -> dict[str, Any]:
        with self.lock:
            if self.done:
                return self._build_payload_locked(include_advisor=include_advisor)
            cur_slot = int(self.state["current_slots"][0])
            if cur_slot != self.cfg.human_slot:
                self._advance_ai_turns_locked(skip_human_combat=skip_combat)
                if self.done:
                    return self._build_payload_locked(include_advisor=include_advisor)

            self._validate_legal_locked(atype, arg0, arg1)
            view_before = json.loads(self.vec.public_view_json(0, self.cfg.human_slot))
            sv = view_before.get("self_view") or {}
            lbl = format_action_label(atype, arg0, arg1, self.vocab_info)
            self.human_actions.append(
                {
                    "wave": int(view_before.get("wave", 1)),
                    "phase": str(view_before.get("phase", "")),
                    "atype": int(atype),
                    "arg0": int(arg0),
                    "arg1": int(arg1),
                    "label": lbl,
                    "gold": int(sv.get("gold", 0)),
                    "mythium": int(sv.get("mythium", 0)),
                    "workers": float(sv.get("workers", 0.0)),
                    "value": int(sv.get("value", 0)),
                }
            )
            if atype != int(ActionType.PASS):
                self.recent_events.append(f"[You] {lbl}")
                if len(self.recent_events) > 80:
                    self.recent_events = self.recent_events[-80:]

            if atype == int(ActionType.PASS) and self.auto_income:
                cur_phase_now = int(self.state["phases"][0])
                rem_ms = int(view_before.get("remaining_ms", 0))
                if cur_phase_now in (1, 2) or (cur_phase_now == 0 and rem_ms <= 2000):
                    self._run_auto_income_locked()
                    if self.done:
                        return self._build_payload_locked(include_advisor=include_advisor)

            self._step_one_locked(atype, arg0, arg1)
            self._sync_wave_snapshots_locked()
            self._advance_ai_turns_locked(skip_human_combat=skip_combat)
            return self._build_payload_locked(include_advisor=include_advisor)

    def skip_to_next_build(self, *, include_advisor: bool = False) -> dict[str, Any]:
        """Passes through remaining combat/pre-income checkpoints until the next Build phase or GameOver."""
        with self.lock:
            if not self.done:
                self._advance_ai_turns_locked(skip_human_combat=True)
                if not self.done and int(self.state["phases"][0]) in (1, 2):
                    self._step_one_locked(int(ActionType.PASS), 0, 0)
                    self._sync_wave_snapshots_locked()
                    self._advance_ai_turns_locked(skip_human_combat=True)
            return self._build_payload_locked(include_advisor=include_advisor)

    def _validate_legal_locked(self, atype: int, arg0: int, arg1: int) -> None:
        if atype < 0 or atype >= len(self.state["action_types"][0]):
            raise ValueError(f"invalid action_type {atype}")
        if not bool(self.state["action_types"][0, atype]):
            raise ValueError(f"action_type {ACTION_LABELS.get(atype, atype)} is currently illegal")
        if atype == int(ActionType.CHOOSE_VARIANT):
            if not (0 <= arg0 < self.state["variants"].shape[1] and bool(self.state["variants"][0, arg0])):
                raise ValueError(f"illegal variant {arg0}")
        elif atype == int(ActionType.BUILD):
            if not (0 <= arg0 < self.state["build_fighters"].shape[1] and bool(self.state["build_fighters"][0, arg0])):
                raise ValueError(f"illegal build fighter {arg0}")
            if not (0 <= arg1 < self.state["build_cells"].shape[1] and bool(self.state["build_cells"][0, arg1])):
                raise ValueError(f"illegal build cell {arg1}")
        elif atype == int(ActionType.UPGRADE):
            if not (
                0 <= arg0 < self.state["upgrade_targets"].shape[1]
                and 0 <= arg1 < self.state["upgrade_targets"].shape[2]
                and bool(self.state["upgrade_targets"][0, arg0, arg1])
            ):
                raise ValueError(f"illegal upgrade ({arg0}, {arg1})")
        elif atype == int(ActionType.SELL):
            if not (0 <= arg0 < self.state["sell_towers"].shape[1] and bool(self.state["sell_towers"][0, arg0])):
                raise ValueError(f"illegal sell tower {arg0}")
        elif atype == int(ActionType.DOWNGRADE):
            if not (
                0 <= arg0 < self.state["downgrade_towers"].shape[1]
                and bool(self.state["downgrade_towers"][0, arg0])
            ):
                raise ValueError(f"illegal downgrade tower {arg0}")
        elif atype == int(ActionType.HIRE_MERC):
            if not (0 <= arg0 < self.state["mercs"].shape[1] and bool(self.state["mercs"][0, arg0])):
                raise ValueError(f"illegal merc {arg0}")
        elif atype == int(ActionType.RESEARCH_KING):
            if not (
                0 <= arg0 < self.state["king_researches"].shape[1]
                and bool(self.state["king_researches"][0, arg0])
            ):
                raise ValueError(f"illegal king research {arg0}")
        elif atype == int(ActionType.USE_TOWER_ABILITY):
            if not (
                0 <= arg0 < self.state["tower_abilities"].shape[1]
                and 0 <= arg1 < self.state["tower_abilities"].shape[2]
                and bool(self.state["tower_abilities"][0, arg0, arg1])
            ):
                raise ValueError(f"illegal tower ability ({arg0}, {arg1})")
        elif atype == int(ActionType.CHOOSE_SPELL):
            if not (0 <= arg0 < self.state["spells"].shape[1] and bool(self.state["spells"][0, arg0])):
                raise ValueError(f"illegal spell {arg0}")
        elif atype == int(ActionType.PLACE_CHAMPION):
            if not (
                0 <= arg0 < self.state["champion_towers"].shape[1]
                and bool(self.state["champion_towers"][0, arg0])
            ):
                raise ValueError(f"illegal champion tower {arg0}")
        elif atype == int(ActionType.REROLL):
            if not (0 <= arg0 < 2 and bool(self.state["reroll_modes"][0, arg0])):
                raise ValueError(f"illegal reroll mode {arg0}")

    def _save_trace_locked(self) -> str:
        out_dir = Path(self.cfg.record_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"match_{ts}_seed{self.cfg.seed}_{self.winner or 'unfinished'}.json"
        payload = {
            "timestamp": datetime.now().isoformat(),
            "seed": self.cfg.seed,
            "mode": self.cfg.mode,
            "ckpt": str(self.cfg.ckpt_path),
            "ally_bot": self.cfg.ally_bot,
            "enemy_bot": self.cfg.enemy_bot,
            "half_tile": self.half_tile,
            "winner": self.winner,
            "human_won": (self.winner == "west") if self.cfg.human_slot <= 4 else (self.winner == "east"),
            "wave_snapshots": self.wave_snapshots,
            "human_actions": self.human_actions,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self.trace_saved_path = str(path)
        return self.trace_saved_path

    def state_payload(self, *, include_advisor: bool = False) -> dict[str, Any]:
        with self.lock:
            return self._build_payload_locked(include_advisor=include_advisor)

    def _enrich_towers(
        self,
        slot: int,
        towers: list[dict[str, Any]],
        *,
        with_legal_masks: bool = False,
    ) -> list[dict[str, Any]]:
        umeta = self.vocab_info.get("unit_meta", {})
        ab_meta = self.vocab_info.get("ability_meta", {})
        fighters = self.vocab_info["fighters"]
        abilities = self.vocab_info["tower_abilities"]
        out: list[dict[str, Any]] = []
        for ti, t in enumerate(towers):
            ut = str(t.get("unit_type", ""))
            cell = self.bridge.world_to_cell(slot, float(t.get("x", 0.0)), float(t.get("z", 0.0)))
            row, col = divmod(int(cell), self.grid_cols) if cell is not None else (0, 0)
            info = umeta.get(ut, {})
            name = str(info.get("name") or pretty_id(ut))
            item: dict[str, Any] = {
                "tower_slot_idx": ti,
                "owner_ordinal": int(t.get("owner_ordinal", ti)),
                "unit_type": ut,
                "name": name,
                "short": short_name(name),
                "row": row,
                "col": col,
                "cell": int(cell) if cell is not None else -1,
                "value": int(t.get("value", 0)),
                "upgraded_this_wave": bool(t.get("upgraded_this_wave", False)),
                "buffs": [pretty_id(b) for b in (t.get("buffs") or [])],
                "attack_type": str(info.get("attack_type", "")),
                "armor_type": str(info.get("armor_type", "")),
                "is_melee": bool(info.get("is_melee", True)),
                "hp": float(info.get("hp", 0.0)),
                "dps": float(info.get("dps", 0.0)),
                "range": int(info.get("range", 0)),
            }
            if with_legal_masks and ti < self.state["upgrade_targets"].shape[1]:
                up_mask = self.state["upgrade_targets"][0, ti]
                up_list = []
                cur_val = int(info.get("total_value", info.get("gold_cost", 0)))
                for fi in np.flatnonzero(up_mask):
                    f_id = fighters[int(fi)]
                    fi_info = umeta.get(f_id, {})
                    tgt_val = int(fi_info.get("total_value", fi_info.get("gold_cost", 0)))
                    cost = max(0, tgt_val - cur_val) if tgt_val > cur_val else int(fi_info.get("gold_cost", 0))
                    up_list.append(
                        {
                            "fighter_idx": int(fi),
                            "id": f_id,
                            "name": str(fi_info.get("name") or pretty_id(f_id)),
                            "cost": cost,
                            "hp": float(fi_info.get("hp", 0.0)),
                            "dps": float(fi_info.get("dps", 0.0)),
                        }
                    )
                ab_mask = self.state["tower_abilities"][0, ti]
                ab_list = []
                for ai in np.flatnonzero(ab_mask):
                    ab_id = abilities[int(ai)]
                    am = ab_meta.get(ab_id)
                    ab_list.append(
                        {
                            "ability_idx": int(ai),
                            "id": ab_id,
                            "name": str(am[0]) if am else pretty_id(ab_id),
                            "gold_cost": int(am[1]) if am else 0,
                        }
                    )
                item["legal_upgrades"] = up_list
                item["legal_abilities"] = ab_list
                item["can_sell"] = bool(self.state["sell_towers"][0, ti])
                item["can_downgrade"] = bool(self.state["downgrade_towers"][0, ti])
                item["can_champion"] = bool(self.state["champion_towers"][0, ti])
            out.append(item)
        return out

    def _build_payload_locked(self, *, include_advisor: bool) -> dict[str, Any]:
        view = json.loads(self.vec.public_view_json(0, self.cfg.human_slot))
        wave = int(view.get("wave", 1))
        rec_vals = self.vocab_info.get("wave_recommended_value", [])
        wave_rec = int(rec_vals[wave - 1]) if 1 <= wave <= len(rec_vals) else 0
        umeta = self.vocab_info.get("unit_meta", {})

        sv = view.get("self_view") or {}
        av = view.get("ally_view")
        ev_list = view.get("enemy_views") or []

        self_towers = self._enrich_towers(
            self.cfg.human_slot, sv.get("towers") or [], with_legal_masks=(not self.done)
        )
        ally_payload = None
        if av:
            ally_slot = int(av.get("slot", 2))
            ally_payload = {
                "slot": ally_slot,
                "gold": int(av.get("gold", 0)),
                "mythium": int(av.get("mythium", 0)),
                "workers": round(float(av.get("workers", 0.0)), 2),
                "income": int(av.get("income", 0)),
                "value": int(av.get("value", 0)),
                "variant": av.get("variant"),
                "spell": pretty_id(av["spell_id"]) if av.get("spell_id") else None,
                "queued_mercs": [
                    {"name": str(umeta.get(m[0], {}).get("name") or pretty_id(m[0])), "count": int(m[1])}
                    for m in (av.get("queued_mercs") or [])
                ],
                "towers": self._enrich_towers(ally_slot, av.get("towers") or []),
            }

        enemies_payload = []
        for ev in ev_list:
            eslot = int(ev.get("slot", 5))
            enemies_payload.append(
                {
                    "slot": eslot,
                    "variant": ev.get("variant"),
                    "spell": pretty_id(ev["spell_id"]) if ev.get("spell_id") else None,
                    "revealed_fighter_value": int(ev.get("revealed_fighter_value", 0)),
                    "towers": self._enrich_towers(eslot, ev.get("revealed_towers") or []),
                }
            )

        at_mask = self.state["action_types"][0]
        fighters = self.vocab_info["fighters"]
        f_to_idx = {u: i for i, u in enumerate(fighters)}
        mercs = self.vocab_info["mercs"]
        variants = self.vocab_info["variants"]
        spells = self.vocab_info["spells"]

        rolls_enriched = []
        seen_roll: set[str] = set()
        for r_id in sv.get("rolls") or []:
            if r_id in seen_roll:
                continue
            seen_roll.add(r_id)
            fidx = f_to_idx.get(r_id, -1)
            info = umeta.get(r_id, {})
            rolls_enriched.append(
                {
                    "fighter_idx": fidx,
                    "id": r_id,
                    "name": str(info.get("name") or pretty_id(r_id)),
                    "short": short_name(str(info.get("name") or pretty_id(r_id))),
                    "gold_cost": int(info.get("gold_cost", 0)),
                    "hp": float(info.get("hp", 0.0)),
                    "dps": float(info.get("dps", 0.0)),
                    "attack_type": str(info.get("attack_type", "")),
                    "armor_type": str(info.get("armor_type", "")),
                    "is_melee": bool(info.get("is_melee", True)),
                    "range": int(info.get("range", 0)),
                    "legal": bool(
                        not self.done
                        and bool(at_mask[int(ActionType.BUILD)])
                        and fidx >= 0
                        and bool(self.state["build_fighters"][0, fidx])
                    ),
                }
            )

        legal_mercs = []
        for mi, m_id in enumerate(mercs):
            info = umeta.get(m_id, {})
            legal_mercs.append(
                {
                    "merc_idx": mi,
                    "id": m_id,
                    "name": str(info.get("name") or pretty_id(m_id)),
                    "mythium_cost": int(info.get("mythium_cost", 0)),
                    "income_bonus": int(info.get("income_bonus", 0)),
                    "attack_type": str(info.get("attack_type", "")),
                    "armor_type": str(info.get("armor_type", "")),
                    "legal": bool(
                        not self.done
                        and bool(at_mask[int(ActionType.HIRE_MERC)])
                        and bool(self.state["mercs"][0, mi])
                    ),
                }
            )

        legal_variants = [
            {"variant_idx": int(vi), "name": variants[int(vi)]}
            for vi in np.flatnonzero(self.state["variants"][0])
        ] if (not self.done and bool(at_mask[int(ActionType.CHOOSE_VARIANT)])) else []

        legal_spells = [
            {"spell_idx": int(si), "id": spells[int(si)], "name": pretty_id(spells[int(si)])}
            for si in np.flatnonzero(self.state["spells"][0])
        ] if (not self.done and bool(at_mask[int(ActionType.CHOOSE_SPELL)])) else []

        legal_king = [
            {
                "king_idx": ki,
                "label": KING_LABELS[ki],
                "legal": bool(
                    not self.done
                    and bool(at_mask[int(ActionType.RESEARCH_KING)])
                    and bool(self.state["king_researches"][0, ki])
                ),
            }
            for ki in range(min(3, self.state["king_researches"].shape[1]))
        ]

        advisor_data = (
            self.advisor.advise(self.state, self.vocab_info)
            if (include_advisor and not self.done)
            else None
        )

        human_west = self.cfg.human_slot <= 4
        human_won = None
        if self.done:
            if self.winner == "draw":
                human_won = False
            else:
                human_won = (self.winner == "west") == human_west

        return {
            "seed": self.cfg.seed,
            "mode": self.cfg.mode,
            "human_slot": self.cfg.human_slot,
            "ally_bot": self.cfg.ally_bot,
            "enemy_bot": self.cfg.enemy_bot,
            "ckpt_name": self.advisor.ckpt_path.name,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "half_tile": self.half_tile,
            "done": self.done,
            "winner": self.winner,
            "human_won": human_won,
            "wave": wave,
            "max_waves": self.cfg.max_waves,
            "phase": str(view.get("phase", "")).capitalize(),
            "remaining_ms": int(view.get("remaining_ms", 0)),
            "wave_rec_value": wave_rec,
            "west_king": view.get("west_king"),
            "east_king": view.get("east_king"),
            "self": {
                "slot": self.cfg.human_slot,
                "gold": int(sv.get("gold", 0)),
                "mythium": int(sv.get("mythium", 0)),
                "total_mythium": int(sv.get("total_mythium", 0)),
                "workers": round(float(sv.get("workers", 0.0)), 2),
                "income": int(sv.get("income", 0)),
                "value": int(sv.get("value", 0)),
                "variant": sv.get("variant"),
                "spell": pretty_id(sv["spell_id"]) if sv.get("spell_id") else None,
                "training_queue_len": int(sv.get("training_queue_len", 0)),
                "queued_mercs": [
                    {"name": str(umeta.get(m[0], {}).get("name") or pretty_id(m[0])), "count": int(m[1])}
                    for m in (sv.get("queued_mercs") or [])
                ],
                "rolls": rolls_enriched,
                "towers": self_towers,
            },
            "ally": ally_payload,
            "enemies": enemies_payload,
            "live_combat": view.get("live_combat_lanes") or {},
            "wave_snapshots": self.wave_snapshots,
            "recent_events": self.recent_events[-25:],
            "legal": {
                "can_pass": bool(not self.done and bool(at_mask[int(ActionType.PASS)])),
                "can_train_worker": bool(not self.done and bool(at_mask[int(ActionType.TRAIN_WORKER)])),
                "can_reroll": bool(
                    not self.done
                    and bool(at_mask[int(ActionType.REROLL)])
                    and bool(self.state["reroll_modes"][0, 0])
                ),
                "can_redraw": bool(
                    not self.done
                    and bool(at_mask[int(ActionType.REROLL)])
                    and bool(self.state["reroll_modes"][0, 1])
                ),
                "can_moneylender": bool(not self.done and bool(at_mask[int(ActionType.MONEYLENDER)])),
                "variants": legal_variants,
                "spells": legal_spells,
                "mercs": legal_mercs,
                "king": legal_king,
                "build_cells": [int(x) for x in self.state["build_cells"][0].tolist()]
                if (not self.done and bool(at_mask[int(ActionType.BUILD)]))
                else [0] * self.grid_cells,
            },
            "advisor": advisor_data,
            "auto_income": self.auto_income,
            "combat_interval_ms": self.combat_checkpoint_interval_ms,
            "human_action_count": len(self.human_actions),
            "trace_saved_path": self.trace_saved_path,
        }
