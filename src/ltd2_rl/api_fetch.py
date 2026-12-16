"""Resumable high-Elo Legion TD 2 APIv2 replay fetcher with rate-limit backoff."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

API_BASE_URL = "https://apiv2.legiontd2.com"


@dataclass
class FetchConfig:
    mode: str = "leaderboard"
    target_games: int = 500
    min_elo: int = 2000
    version_prefix: str = "v26.12"
    queue_type: str = "Normal"
    max_players: int = 200
    player_offset: int = 0
    pages_per_player: int = 2
    delay_secs: float = 0.35
    timeout_secs: float = 20.0
    max_retries: int = 4


def filter_game(
    g: dict[str, Any],
    min_elo: int,
    version_prefix: str,
    queue_type: str,
) -> bool:
    """Checks whether a match record satisfies rank, patch, queue, and replay completeness checks."""
    if not g.get("_id"):
        return False
    if g.get("playerCount") != 4:
        return False
    if queue_type and g.get("queueType") != queue_type:
        return False
    ver = str(g.get("version") or "")
    if version_prefix and not ver.startswith(version_prefix):
        return False
    elo = int(g.get("gameElo") or 0)
    if elo < min_elo:
        return False
    players = g.get("playersData") or []
    if len(players) != 4:
        return False
    return all(bool(p.get("buildPerWave")) for p in players)


def load_existing_ids(jsonl_path: Path) -> tuple[set[str], list[int]]:
    """Loads already-saved game IDs and Elos from a JSONL archive (ignoring partial trailing lines)."""
    ids: set[str] = set()
    elos: list[int] = []
    if not jsonl_path.exists():
        return ids, elos
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            gid = obj.get("_id")
            if isinstance(gid, str) and gid:
                ids.add(gid)
                elos.append(int(obj.get("gameElo") or 0))
    return ids, elos


def append_games_jsonl(jsonl_path: Path, games: list[dict[str, Any]]) -> int:
    """Appends accepted game dicts atomically line-by-line and flushes immediately."""
    if not games:
        return 0
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for g in games:
            fh.write(json.dumps(g, separators=(",", ":")) + "\n")
            written += 1
        fh.flush()
    return written


def _http_get_json(
    url: str,
    api_key: str,
    timeout_secs: float,
    max_retries: int,
) -> Any:
    """Fetches JSON with bounded exponential backoff on HTTP 429 / 5xx / transient timeouts."""
    headers = {
        "x-api-key": api_key.strip(),
        "Accept": "application/json",
        "User-Agent": "ltd2-rl/0.1",
    }
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_secs) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise RuntimeError(f"API authentication failed with HTTP {exc.code} at {url}") from exc
            if exc.code == 404:
                return []
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = float(retry_after) if retry_after and retry_after.isdigit() else (1.5 * (2**attempt))
                wait = min(30.0, wait + random.uniform(0.05, 0.45))
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {exc.code} from {url}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < max_retries:
                wait = min(20.0, 1.0 * (2**attempt) + random.uniform(0.05, 0.35))
                time.sleep(wait)
                continue
            raise RuntimeError(f"network error fetching {url}: {exc}") from exc
    return []


def fetch_games(
    api_key: str,
    cfg: FetchConfig,
    out_jsonl: str | Path,
) -> dict[str, Any]:
    """Fetches deduplicated high-Elo replays into a resumable JSONL file."""
    if not api_key or not api_key.strip():
        raise ValueError("API key must not be empty")
    if cfg.mode not in ("leaderboard", "recent"):
        raise ValueError(f"unsupported fetch mode '{cfg.mode}' (use leaderboard or recent)")

    out_p = Path(out_jsonl)
    seen_ids, elos = load_existing_ids(out_p)
    initial_count = len(seen_ids)
    requests_made = 0
    players_scanned = 0

    def _accept_batch(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        accepted: list[dict[str, Any]] = []
        for g in batch:
            gid = g.get("_id")
            if not isinstance(gid, str) or not gid or gid in seen_ids:
                continue
            if not filter_game(g, cfg.min_elo, cfg.version_prefix, cfg.queue_type):
                continue
            seen_ids.add(gid)
            elos.append(int(g.get("gameElo") or 0))
            accepted.append(g)
            if len(seen_ids) >= cfg.target_games:
                break
        if accepted:
            append_games_jsonl(out_p, accepted)
        return accepted

    if len(seen_ids) < cfg.target_games:
        if cfg.mode == "leaderboard":
            player_ids: list[str] = []
            start_off = max(0, cfg.player_offset)
            end_off = start_off + cfg.max_players
            for p_off in range(start_off, end_off, 50):
                params = urllib.parse.urlencode(
                    {
                        "limit": min(50, end_off - p_off),
                        "offset": p_off,
                        "sortBy": "overallElo",
                        "sortDirection": -1,
                    }
                )
                url = f"{API_BASE_URL}/players/stats?{params}"
                batch = _http_get_json(url, api_key, cfg.timeout_secs, cfg.max_retries)
                requests_made += 1
                if not isinstance(batch, list) or not batch:
                    break
                for row in batch:
                    pid = row.get("_id")
                    if isinstance(pid, str) and pid and pid not in player_ids:
                        player_ids.append(pid)
                if len(batch) < 50:
                    break
                time.sleep(cfg.delay_secs)

            for pid in player_ids:
                if len(seen_ids) >= cfg.target_games:
                    break
                players_scanned += 1
                for page in range(cfg.pages_per_player):
                    if len(seen_ids) >= cfg.target_games:
                        break
                    params = urllib.parse.urlencode(
                        {"limit": 50, "offset": page * 50}
                    )
                    url = f"{API_BASE_URL}/players/matchHistory/{urllib.parse.quote(pid, safe='')}?{params}"
                    batch = _http_get_json(url, api_key, cfg.timeout_secs, cfg.max_retries)
                    requests_made += 1
                    if not isinstance(batch, list) or not batch:
                        break
                    _accept_batch(batch)
                    # Stop paging this player early if every match on the page is on an older patch.
                    if cfg.version_prefix and not any(
                        str(g.get("version") or "").startswith(cfg.version_prefix)
                        for g in batch
                    ):
                        break
                    if len(batch) < 50:
                        break
                    time.sleep(cfg.delay_secs)

                if players_scanned % 10 == 0 or len(seen_ids) >= cfg.target_games:
                    print(
                        f"[fetch] players={players_scanned}/{len(player_ids)} "
                        f"games={len(seen_ids)}/{cfg.target_games} requests={requests_made}",
                        flush=True,
                    )
        else:
            max_pages = 200
            for page in range(max_pages):
                if len(seen_ids) >= cfg.target_games:
                    break
                params = urllib.parse.urlencode(
                    {
                        "limit": 50,
                        "offset": page * 50,
                        "sortBy": "date",
                        "sortDirection": -1,
                        "includeDetails": "true",
                        "queueType": cfg.queue_type,
                    }
                )
                url = f"{API_BASE_URL}/games?{params}"
                batch = _http_get_json(url, api_key, cfg.timeout_secs, cfg.max_retries)
                requests_made += 1
                if not isinstance(batch, list) or not batch:
                    break
                _accept_batch(batch)
                if len(batch) < 50:
                    break
                if (page + 1) % 5 == 0 or len(seen_ids) >= cfg.target_games:
                    print(
                        f"[fetch] page={page + 1} games={len(seen_ids)}/{cfg.target_games} "
                        f"requests={requests_made}",
                        flush=True,
                    )
                time.sleep(cfg.delay_secs)

    return {
        "mode": cfg.mode,
        "total_games": len(seen_ids),
        "new_games": len(seen_ids) - initial_count,
        "players_scanned": players_scanned,
        "requests_made": requests_made,
        "min_elo": min(elos) if elos else 0,
        "median_elo": int(statistics.median(elos)) if elos else 0,
        "max_elo": max(elos) if elos else 0,
        "out_jsonl": str(out_p),
    }
