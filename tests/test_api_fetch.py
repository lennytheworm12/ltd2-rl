import json
from pathlib import Path

import pytest

import ltd2_env_rs
from ltd2_rl.api_fetch import append_games_jsonl, filter_game, load_existing_ids
from ltd2_rl.bc import convert_api_games_to_bc

MAP_DIR = Path(__file__).resolve().parents[2] / "ltd2-rl-sim" / "extracted" / "legiontd2_2v2"
HAS_MAP = MAP_DIR.exists()


def _sample_game(gid: str = "g1", elo: int = 2300, ver: str = "v26.12a") -> dict:
    players = []
    for slot in (1, 2, 5, 6):
        players.append(
            {
                "playerSlot": slot,
                "overallElo": elo,
                "legion": "Greed",
                "gameResult": "won" if slot <= 4 else "lost",
                "rolls": "peewee_unit_id, bazooka_unit_id, proton_unit_id, aqua_spirit_unit_id, harpy_unit_id, masked_spirit_unit_id",
                "chosenSpell": "Allowance",
                "buildPerWave": [["peewee_unit_id:0.5|7:0"]],
                "mercenariesSentPerWave": [[]],
                "workersPerWave": [3],
                "valuePerWave": [50],
                "incomePerWave": [10],
                "netWorthPerWave": [250],
                "kingUpgradesPerWave": [[]],
                "leaksPerWave": [[]],
            }
        )
    return {
        "_id": gid,
        "playerCount": 4,
        "queueType": "Normal",
        "version": ver,
        "gameElo": elo,
        "endingWave": 1,
        "spellChoices": ["Allowance"],
        "playersData": players,
    }


def test_filter_game_rules() -> None:
    assert filter_game(_sample_game(), min_elo=2000, version_prefix="v26.12", queue_type="Normal")
    assert not filter_game(_sample_game(elo=1850), min_elo=2000, version_prefix="v26.12", queue_type="Normal")
    assert not filter_game(_sample_game(ver="v25.10"), min_elo=2000, version_prefix="v26.12", queue_type="Normal")

    bad_queue = _sample_game()
    bad_queue["queueType"] = "Classic"
    assert not filter_game(bad_queue, min_elo=2000, version_prefix="v26.12", queue_type="Normal")

    missing_build = _sample_game()
    missing_build["playersData"][2]["buildPerWave"] = []
    assert not filter_game(missing_build, min_elo=2000, version_prefix="v26.12", queue_type="Normal")


def test_resumable_jsonl_and_bc_loader(tmp_path: Path) -> None:
    jsonl = tmp_path / "games.jsonl"
    append_games_jsonl(jsonl, [_sample_game("g1", 2100), _sample_game("g2", 2400)])
    # Simulate corrupt trailing partial line recovery.
    with jsonl.open("a", encoding="utf-8") as fh:
        fh.write('{"_id": "broken')

    ids, elos = load_existing_ids(jsonl)
    assert ids == {"g1", "g2"}
    assert elos == [2100, 2400]

    if HAS_MAP:
        bridge = ltd2_env_rs.EnvBridge(str(MAP_DIR))
        out_npz = tmp_path / "bc.npz"
        stats = convert_api_games_to_bc(jsonl, bridge, out_npz, min_elo=2000)
        assert stats["games_used"] == 2
        assert stats["num_samples"] > 0
