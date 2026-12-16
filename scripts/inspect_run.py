"""Inspect progress, Elo, eval win rates, and action mix of a PPO --run-dir."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, help="Path to PPO run directory")
    args = p.parse_args()

    run_p = Path(args.run_dir)
    metrics_p = run_p / "metrics.jsonl"
    league_p = run_p / "league.json"

    rows = []
    if metrics_p.exists():
        for line in metrics_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    if not rows:
        print(f"No metrics found in {metrics_p}")
        return

    latest = rows[-1]
    evals = [r for r in rows if r.get("eval_wr") is not None]
    best_eval = max(evals, key=lambda r: float(r["eval_wr"])) if evals else None

    summary = {
        "run_dir": str(run_p),
        "latest_update": latest["update"],
        "total_env_steps": latest["total_env_steps"],
        "mean_wave": round(float(latest["mean_wave"]), 2),
        "learner_elo": round(float(latest["learner_elo"]), 1),
        "best_eval_wr": best_eval["eval_wr"] if best_eval else None,
        "best_eval_update": best_eval["update"] if best_eval else None,
        "latest_steps_per_sec": round(float(latest["steps_per_sec"]), 1),
        "latest_action_dist": latest.get("action_dist"),
    }
    if league_p.exists():
        lg = json.loads(league_p.read_text(encoding="utf-8"))
        summary["league_opponents"] = {
            k: {
                "elo": round(float(v["elo"]), 1),
                "games": v["games"],
                "w_l_d": [v["learner_wins"], v["learner_losses"], v["learner_draws"]],
            }
            for k, v in lg.get("entries", {}).items()
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
