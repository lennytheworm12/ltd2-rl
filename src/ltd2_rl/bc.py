"""Behavior Cloning dataset builder (from Legion TD 2 APIv2 JSONs) and supervised trainer."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ltd2_rl.action_codec import ActionType
from ltd2_rl.model import Ltd2ActorCritic, PolicyConfig, save_checkpoint

DEFENDER_TARGET = {1: 5, 2: 6, 5: 2, 6: 1}
ALLY_PARTNER = {1: 2, 2: 1, 5: 6, 6: 5}


def _select_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _parse_build_entry(entry: str, lane_origin: tuple[float, float]) -> tuple[str, float, float, float, float, int] | None:
    parts = entry.split(":")
    if len(parts) < 2 or "|" not in parts[1]:
        return None
    ut = parts[0]
    try:
        gx_s, gz_s = parts[1].split("|", 1)
        gx, gz = float(gx_s), float(gz_s)
    except ValueError:
        return None
    stacks = 0
    if len(parts) >= 3 and parts[2]:
        try:
            stacks = int(parts[2])
        except ValueError:
            stacks = 0
    wx = lane_origin[0] + gx
    wz = lane_origin[1] + gz
    return ut, gx, gz, wx, wz, stacks


def _make_tower_view(
    ord_id: int,
    ut: str,
    wx: float,
    wz: float,
    value: int,
    upgrades_to: dict[str, list[str]],
) -> dict[str, Any]:
    return {
        "owner_ordinal": ord_id,
        "unit_type": ut,
        "x": wx,
        "z": wz,
        "value": value,
        "upgraded_this_wave": False,
        "upgrades_to": upgrades_to.get(ut, []),
        "abilities": [],
        "buffs": [],
    }


def _build_public_view_json(
    viewer_slot: int,
    wave: int,
    active_slots: list[int],
    boards: dict[int, dict[tuple[float, float], tuple[str, int, float, float, int]]],
    revealed_enemy_boards: dict[int, list[dict[str, Any]]],
    revealed_enemy_values: dict[int, int],
    player_state: dict[int, dict[str, Any]],
    offered_spells_ids: list[str],
    west_king: dict[str, Any],
    east_king: dict[str, Any],
    wave_history: list[dict[str, Any]],
    vocab_info: dict[str, Any],
) -> str:
    sv_raw = player_state[viewer_slot]
    upgrades_to = vocab_info["fighter_upgrades_to"]
    unit_costs = vocab_info["fighter_gold_cost"]

    def _towers_for(slot: int) -> list[dict[str, Any]]:
        items = sorted(boards[slot].values(), key=lambda x: x[1])
        return [
            _make_tower_view(ord_id, ut, wx, wz, unit_costs.get(ut, 50), upgrades_to)
            for (ut, ord_id, wx, wz, _stacks) in items
        ]

    self_towers = _towers_for(viewer_slot)
    self_val = sv_raw["value"]
    self_view = {
        "slot": viewer_slot,
        "gold": sv_raw["gold"],
        "mythium": sv_raw["mythium"],
        "total_mythium": sv_raw["total_mythium"],
        "workers": sv_raw["workers"],
        "income": sv_raw["income"],
        "value": self_val,
        "food_used": 0,
        "food_cap": 100,
        "variant": sv_raw["variant"],
        "rolls": sv_raw["rolls"],
        "offered_spells": offered_spells_ids if wave >= 11 else [],
        "spell_id": sv_raw["spell_id"],
        "champion_ready": False,
        "lent": False,
        "can_reroll": False,
        "can_redraw": False,
        "towers": self_towers,
        "queued_mercs": [],
        "researched": {},
        "stock": {},
        "training_queue_len": 0,
    }

    viewer_west = viewer_slot <= 4
    ally_view = None
    enemy_views = []
    for s in active_slots:
        if s == viewer_slot:
            continue
        ps = player_state[s]
        if (s <= 4) == viewer_west:
            ally_view = {
                "slot": s,
                "gold": ps["gold"],
                "mythium": ps["mythium"],
                "total_mythium": ps["total_mythium"],
                "workers": ps["workers"],
                "income": ps["income"],
                "value": ps["value"],
                "food_used": 0,
                "food_cap": 100,
                "variant": ps["variant"],
                "rolls": ps["rolls"],
                "spell_id": ps["spell_id"],
                "towers": _towers_for(s),
                "queued_mercs": [],
            }
        else:
            # Strict ranked fog-of-war: enemy towers and value come strictly from prior wave reveal.
            enemy_views.append(
                {
                    "slot": s,
                    "variant": ps["variant"],
                    "spell_id": ps["spell_id"] if wave >= 11 else None,
                    "revealed_fighter_value": revealed_enemy_values.get(s, 0),
                    "revealed_towers": revealed_enemy_boards.get(s, []),
                }
            )

    payload = {
        "viewer_slot": viewer_slot,
        "now_ms": (wave - 1) * 60_000,
        "wave": wave,
        "phase": "build",
        "wave_end_ms": (wave - 1) * 60_000 + 30_000,
        "remaining_ms": 30_000,
        "west_king": west_king,
        "east_king": east_king,
        "self_view": self_view,
        "ally_view": ally_view,
        "enemy_views": enemy_views,
        "current_wave_lane_status": {},
        "current_wave_mercs_sent_to": {},
        "wave_history": wave_history[-1:] if wave_history else [],
        "winner_west": None,
    }
    return json.dumps(payload)


def _load_games_file(path: Path) -> list[dict[str, Any]]:
    """Loads matches from either a JSON array (`.json`) or newline-delimited `.jsonl`."""
    if path.suffix.lower() == ".jsonl":
        games: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    games.append(json.loads(raw))
                except json.JSONDecodeError:
                    continue
        return games
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(loaded, list):
        return loaded
    raise ValueError(f"{path} must contain a JSON list or JSONL match records")


def convert_api_games_to_bc(
    games_path: str | Path,
    bridge: Any,
    out_npz: str | Path,
    min_elo: int = 0,
    max_games: int | None = None,
) -> dict[str, Any]:
    """Converts official LTD2 APIv2 match JSON/JSONL records into Behavior Cloning `.npz` transitions."""
    raw_games = _load_games_file(Path(games_path))
    if max_games is not None:
        raw_games = raw_games[:max_games]

    vinfo = bridge.vocab_info()
    fighter_to_idx = {u: i for i, u in enumerate(vinfo["fighters"])}
    merc_to_idx = {m: i for i, m in enumerate(vinfo["mercs"])}
    variant_to_idx = {v: i for i, v in enumerate(vinfo["variants"])}
    spell_to_idx = {s: i for i, s in enumerate(vinfo["spells"])}
    king_to_idx = {k: i for i, k in enumerate(vinfo["king_researches"])}

    merc_name_to_id = vinfo["merc_name_to_id"]
    spell_name_to_id = vinfo["spell_name_to_id"]
    king_name_to_id = vinfo["king_name_to_id"]
    upgrades_to = vinfo["fighter_upgrades_to"]
    unit_costs = vinfo["fighter_gold_cost"]
    lane_origins = {int(k): tuple(v) for k, v in vinfo["lane_origins"].items()}
    king_atk_id = vinfo.get("king_attack_research", "king_attack_research_id")
    king_spl_id = vinfo.get("king_spell_research", "king_spell_research_id")
    king_reg_id = vinfo.get("king_regen_research", "king_regen_research_id")

    obs_list: list[np.ndarray] = []
    atype_list: list[int] = []
    arg0_list: list[int] = []
    arg1_list: list[int] = []
    val_list: list[float] = []
    elo_list: list[int] = []
    games_used = 0
    players_used = 0

    for g in raw_games:
        players_raw = g.get("playersData") or []
        by_slot = {
            int(p["playerSlot"]): p
            for p in players_raw
            if p.get("playerSlot") in lane_origins
        }
        if len(by_slot) not in (2, 4):
            continue
        active_slots = sorted(by_slot.keys())
        ending_wave = int(g.get("endingWave") or 0)
        if ending_wave < 1:
            continue

        games_used += 1
        boards: dict[int, dict[tuple[float, float], tuple[str, int, float, float, int]]] = {
            s: {} for s in active_slots
        }
        next_ord = {s: 1 for s in active_slots}
        prev_workers = {s: 2 for s in active_slots}

        player_state: dict[int, dict[str, Any]] = {}
        for s in active_slots:
            pd = by_slot[s]
            legion = pd.get("legion")
            rolls_raw = [r.strip() for r in (pd.get("rolls") or "").split(",") if r.strip()]
            player_state[s] = {
                "variant": legion if legion in variant_to_idx else None,
                "variant_picked": False,
                "spell_id": None,
                "rolls": rolls_raw,
                "gold": 250,
                "mythium": 0,
                "total_mythium": 0,
                "workers": 2.0,
                "income": 10,
                "value": 0,
            }

        offered_spells = [
            spell_name_to_id[sp.strip().lower()]
            for sp in (g.get("spellChoices") or [])
            if isinstance(sp, str) and sp.strip().lower() in spell_name_to_id
        ]

        west_king = {
            "hp": 1000.0,
            "max_hp": 1000.0,
            "level": 1,
            "attack_stacks": 0,
            "spell_stacks": 0,
            "regen_stacks": 0,
            "dead": False,
        }
        east_king = dict(west_king)
        revealed_boards: dict[int, list[dict[str, Any]]] = {s: [] for s in active_slots}
        revealed_values: dict[int, int] = {s: 0 for s in active_slots}
        wave_history: list[dict[str, Any]] = []

        for s in active_slots:
            if int(by_slot[s].get("overallElo") or 0) >= min_elo and by_slot[s].get("gameResult") in ("won", "lost"):
                players_used += 1

        for w in range(1, ending_wave + 1):
            w_idx = w - 1
            for s in active_slots:
                pd = by_slot[s]
                wpw = pd.get("workersPerWave") or []
                vpw = pd.get("valuePerWave") or []
                ipw = pd.get("incomePerWave") or []
                npw = pd.get("netWorthPerWave") or []
                cur_workers = float(wpw[w_idx]) if w_idx < len(wpw) else player_state[s]["workers"]
                cur_val = int(vpw[w_idx]) if w_idx < len(vpw) else player_state[s]["value"]
                cur_inc = int(ipw[w_idx]) if w_idx < len(ipw) else player_state[s]["income"]
                cur_nw = int(npw[w_idx]) if w_idx < len(npw) else cur_val
                player_state[s]["gold"] = max(0, cur_nw - cur_val)
                player_state[s]["workers"] = cur_workers
                player_state[s]["income"] = cur_inc

            # Record transitions for eligible players before applying end-of-build wave snapshot.
            for s in active_slots:
                pd = by_slot[s]
                elo = int(pd.get("overallElo") or 0)
                res = pd.get("gameResult")
                eligible = elo >= min_elo and res in ("won", "lost")
                y_val = 1.0 if res == "won" else -1.0

                bpw = pd.get("buildPerWave") or []
                raw_build = bpw[w_idx] if w_idx < len(bpw) else []
                parsed_target: dict[tuple[float, float], tuple[str, float, float, int]] = {}
                for item in raw_build:
                    parsed = _parse_build_entry(item, lane_origins[s])
                    if parsed:
                        ut, gx, gz, wx, wz, stacks = parsed
                        parsed_target[(round(gx, 1), round(gz, 1))] = (ut, wx, wz, stacks)

                def _emit(at: ActionType, a0: int, a1: int) -> None:
                    if not eligible:
                        return
                    v_json = _build_public_view_json(
                        viewer_slot=s,
                        wave=w,
                        active_slots=active_slots,
                        boards=boards,
                        revealed_enemy_boards=revealed_boards,
                        revealed_enemy_values=revealed_values,
                        player_state=player_state,
                        offered_spells_ids=offered_spells,
                        west_king=west_king,
                        east_king=east_king,
                        wave_history=wave_history,
                        vocab_info=vinfo,
                    )
                    obs_vec = bridge.encode_public_view_json(v_json)
                    obs_list.append(obs_vec.astype(np.float16))
                    atype_list.append(int(at))
                    arg0_list.append(int(a0))
                    arg1_list.append(int(a1))
                    val_list.append(y_val)
                    elo_list.append(elo)

                # 1. Wave 1 Mastermind variant choice.
                if w == 1 and player_state[s]["variant"] in variant_to_idx:
                    v_name = player_state[s]["variant"]
                    _emit(ActionType.CHOOSE_VARIANT, variant_to_idx[v_name], 0)

                # 2. Wave 11 Legion Spell choice.
                if w == 11 and player_state[s]["spell_id"] is None:
                    sp_name = (pd.get("chosenSpell") or "").strip().lower()
                    if sp_name in spell_name_to_id:
                        sp_id = spell_name_to_id[sp_name]
                        if sp_id in spell_to_idx:
                            _emit(ActionType.CHOOSE_SPELL, spell_to_idx[sp_id], 0)
                            player_state[s]["spell_id"] = sp_id

                # 3. Fighter Builds and Upgrades relative to wave (w - 1) board.
                for coord, (ut, wx, wz, stacks) in parsed_target.items():
                    if coord not in boards[s]:
                        if ut in fighter_to_idx:
                            cell = bridge.world_to_cell(s, wx, wz)
                            if cell is not None:
                                _emit(ActionType.BUILD, fighter_to_idx[ut], cell)
                        ord_id = next_ord[s]
                        next_ord[s] += 1
                        boards[s][coord] = (ut, ord_id, wx, wz, stacks)
                        player_state[s]["value"] += unit_costs.get(ut, 50)
                    else:
                        old_ut, old_ord, old_wx, old_wz, _ = boards[s][coord]
                        if old_ut != ut:
                            if ut in upgrades_to.get(old_ut, []) and ut in fighter_to_idx:
                                ordered = sorted(boards[s].values(), key=lambda x: x[1])
                                t_slot_idx = next(
                                    (i for i, x in enumerate(ordered) if x[1] == old_ord),
                                    None,
                                )
                                if t_slot_idx is not None and t_slot_idx < int(vinfo["max_towers"]):
                                    _emit(ActionType.UPGRADE, t_slot_idx, fighter_to_idx[ut])
                            boards[s][coord] = (ut, old_ord, old_wx, old_wz, stacks)

                # 4. Workers trained on wave w.
                w_target = int(round(player_state[s]["workers"]))
                if w_target > prev_workers[s]:
                    for _ in range(min(8, w_target - prev_workers[s])):
                        _emit(ActionType.TRAIN_WORKER, 0, 0)
                    prev_workers[s] = w_target

                # 5. Mercs sent on wave w.
                mpw = pd.get("mercenariesSentPerWave") or []
                raw_mercs = mpw[w_idx] if w_idx < len(mpw) else []
                for mname in raw_mercs:
                    mid = merc_name_to_id.get(str(mname).strip().lower())
                    if mid and mid in merc_to_idx:
                        _emit(ActionType.HIRE_MERC, merc_to_idx[mid], 0)

                # 6. King upgrades bought on wave w.
                kpw = pd.get("kingUpgradesPerWave") or []
                raw_kings = kpw[w_idx] if w_idx < len(kpw) else []
                for kname in raw_kings:
                    kid = king_name_to_id.get(str(kname).strip().lower())
                    if kid and kid in king_to_idx:
                        _emit(ActionType.RESEARCH_KING, king_to_idx[kid], 0)

                # 7. Pass to conclude wave build decisions.
                _emit(ActionType.PASS, 0, 0)

            # End-of-wave update: update revealed fog-of-war boards, king upgrades, and wave history.
            for s in active_slots:
                items = sorted(boards[s].values(), key=lambda x: x[1])
                revealed_boards[s] = [
                    _make_tower_view(ord_id, ut, wx, wz, unit_costs.get(ut, 50), upgrades_to)
                    for (ut, ord_id, wx, wz, _stacks) in items
                ]
                vpw = by_slot[s].get("valuePerWave") or []
                revealed_values[s] = int(vpw[w_idx]) if w_idx < len(vpw) else player_state[s]["value"]
                player_state[s]["value"] = revealed_values[s]

                kpw = by_slot[s].get("kingUpgradesPerWave") or []
                raw_kings = kpw[w_idx] if w_idx < len(kpw) else []
                kt = west_king if s <= 4 else east_king
                for kname in raw_kings:
                    kid = king_name_to_id.get(str(kname).strip().lower())
                    if kid == king_atk_id:
                        kt["attack_stacks"] += 1
                    elif kid == king_spl_id:
                        kt["spell_stacks"] += 1
                    elif kid == king_reg_id:
                        kt["regen_stacks"] += 1

            west_king["level"] = min(21, w + 1)
            east_king["level"] = min(21, w + 1)

            lane_status = {}
            mercs_sent_to: dict[str, list[dict[str, Any]]] = {}
            for s in active_slots:
                lpw = by_slot[s].get("leaksPerWave") or []
                leaks = lpw[w_idx] if w_idx < len(lpw) else []
                lane_status[str(s)] = {
                    "cleared": len(leaks) == 0,
                    "leak_pct": 0 if not leaks else 50,
                }
                mpw = by_slot[s].get("mercenariesSentPerWave") or []
                raw_mercs = mpw[w_idx] if w_idx < len(mpw) else []
                target = str(DEFENDER_TARGET[s]) if len(active_slots) == 4 else str(active_slots[1] if s == active_slots[0] else active_slots[0])
                counts: dict[str, int] = {}
                for mname in raw_mercs:
                    mid = merc_name_to_id.get(str(mname).strip().lower())
                    if mid:
                        counts[mid] = counts.get(mid, 0) + 1
                if counts:
                    lst = mercs_sent_to.setdefault(target, [])
                    for mid, cnt in counts.items():
                        lst.append(
                            {
                                "sender_slot": s,
                                "unit_type": mid,
                                "count": cnt,
                                "mythium_cost": 20,
                            }
                        )
            wave_history.append(
                {
                    "wave": w,
                    "lane_status": lane_status,
                    "mercs_sent_to": mercs_sent_to,
                }
            )

    if not obs_list:
        raise RuntimeError(f"no BC transitions extracted from {games_path}")

    obs_dim = int(obs_list[0].shape[0])
    obs_arr = np.empty((len(obs_list), obs_dim), dtype=np.float16)
    for i in range(len(obs_list)):
        obs_arr[i] = obs_list[i]
        obs_list[i] = None  # release chunk early to avoid doubling RAM
    del obs_list
    atype_arr = np.asarray(atype_list, dtype=np.int64)
    arg0_arr = np.asarray(arg0_list, dtype=np.int64)
    arg1_arr = np.asarray(arg1_list, dtype=np.int64)
    val_arr = np.asarray(val_list, dtype=np.float32)
    elo_arr = np.asarray(elo_list, dtype=np.int32)

    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        obs=obs_arr,
        action_type=atype_arr,
        arg0=arg0_arr,
        arg1=arg1_arr,
        value_target=val_arr,
        elo=elo_arr,
    )
    return {
        "games_used": games_used,
        "players_used": players_used,
        "num_samples": int(obs_arr.shape[0]),
        "obs_dim": int(obs_arr.shape[1]),
        "out_npz": str(out_p),
    }


def train_bc(
    dataset_npz: str | Path,
    bridge: Any,
    out_ckpt: str | Path,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 3e-4,
    hidden_dim: int = 256,
    num_blocks: int = 2,
    use_spatial: bool = True,
    spatial_channels: int = 48,
    value_coef: float = 0.5,
    device: str = "auto",
    seed: int = 42,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Trains `Ltd2ActorCritic` via supervised Behavior Cloning and saves checkpoint."""
    torch.manual_seed(seed)
    dev = _select_device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_amp and dev.type == "cuda")
        else contextlib.nullcontext()
    )
    data = np.load(dataset_npz)
    obs_t = torch.from_numpy(data["obs"])
    atype_t = torch.from_numpy(data["action_type"]).long()
    arg0_t = torch.from_numpy(data["arg0"]).long()
    arg1_t = torch.from_numpy(data["arg1"]).long()
    val_t = torch.from_numpy(data["value_target"]).float()

    cfg = PolicyConfig.from_bridge(
        bridge,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        use_spatial=use_spatial,
        spatial_channels=spatial_channels,
    )
    model = Ltd2ActorCritic(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    n = obs_t.shape[0]
    epoch_losses: list[float] = []
    last_acc = 0.0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        loss_sum = 0.0
        acc_sum = 0.0
        batches = 0
        model.train()
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            with amp_ctx:
                loss, stats = model.bc_loss(
                    obs_t[idx].to(dev, dtype=torch.float32),
                    atype_t[idx].to(dev),
                    arg0_t[idx].to(dev),
                    arg1_t[idx].to(dev),
                    val_t[idx].to(dev),
                    value_coef=value_coef,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += stats["loss"]
            acc_sum += stats["type_acc"]
            batches += 1
        ep_loss = loss_sum / max(1, batches)
        ep_acc = acc_sum / max(1, batches)
        epoch_losses.append(ep_loss)
        last_acc = ep_acc
        print(
            f"[bc] epoch={ep}/{epochs} loss={ep_loss:.4f} type_acc={ep_acc:.4f} "
            f"elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    save_checkpoint(
        out_ckpt,
        model,
        extra={"bc_epochs": epochs, "bc_samples": n, "bc_final_loss": epoch_losses[-1]},
    )
    return {
        "num_samples": n,
        "epochs": epochs,
        "initial_loss": epoch_losses[0],
        "final_loss": epoch_losses[-1],
        "action_type_acc": last_acc,
        "device": str(dev),
        "out_ckpt": str(out_ckpt),
    }
