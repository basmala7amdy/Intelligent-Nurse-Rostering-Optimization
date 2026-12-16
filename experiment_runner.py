import argparse
import csv
import json
import os
import statistics

import integration
from problem_model import load_problem

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RUNS_FILE = os.path.join(FOLDER, "runs.csv")
SUMMARY_FILE = os.path.join(FOLDER, "summary.csv")
FIELDS = ["algorithm", "seed", "fitness", "feasible", "hard_violations",
          "soft_penalty", "runtime_seconds", "schedule"]


def read_runs():
    if not os.path.exists(RUNS_FILE):
        return []
    with open(RUNS_FILE, newline="") as f:
        return list(csv.DictReader(f))


def save_run(result):
    new_file = not os.path.exists(RUNS_FILE)
    with open(RUNS_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "algorithm": result["algorithm_name"],
            "seed": result["seed"],
            "fitness": result["best_fitness"],
            "feasible": result["feasible"],
            "hard_violations": result["hard_violations"],
            "soft_penalty": result["soft_penalty"],
            "runtime_seconds": round(result["runtime_seconds"], 3),
            "schedule": json.dumps({e: "".join(row) for e, row in result["best_schedule"].items()}),
        })


def save_summary():
    runs = read_runs()
    rows = []
    for name in integration.ALGORITHMS:
        mine = [r for r in runs if r["algorithm"] == name]
        if not mine:
            continue
        fitness = [float(r["fitness"]) for r in mine]
        times = [float(r["runtime_seconds"]) for r in mine]
        rows.append({
            "algorithm": name,
            "runs": len(mine),
            "feasible_runs": sum(r["feasible"] == "True" for r in mine),
            "best": min(fitness),
            "mean": round(statistics.mean(fitness), 2),
            "std": round(statistics.stdev(fitness), 2) if len(fitness) > 1 else 0,
            "mean_runtime_seconds": round(statistics.mean(times), 3),
        })
    if rows:
        with open(SUMMARY_FILE, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--only", nargs="+", choices=list(integration.ALGORITHMS),
                        default=list(integration.ALGORITHMS))
    args = parser.parse_args()

    os.makedirs(FOLDER, exist_ok=True)
    data = load_problem()
    done = {(r["algorithm"], int(r["seed"])) for r in read_runs()}

    for name in args.only:
        for seed in range(1, args.runs + 1):
            if (name, seed) in done:
                continue
            result = integration.run(name, data, seed=seed)
            save_run(result)
            save_summary()
            print(f"{name} run {seed}/{args.runs}: fitness={result['best_fitness']}", flush=True)

    print()
    for row in save_summary():
        print(row)


if __name__ == "__main__":
    main()