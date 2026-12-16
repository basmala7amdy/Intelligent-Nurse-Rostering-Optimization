import argparse
import csv
import json
import math
import os
import statistics
import tempfile

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RUNS_FILE = os.path.join(FOLDER, "runs.csv")
SUMMARY_FILE = os.path.join(FOLDER, "summary.csv")
CURRENT_RUNS_FILE = os.path.join(FOLDER, "current", "runs.csv")
CURRENT_SUMMARY_FILE = os.path.join(FOLDER, "current", "summary.csv")
TARGET_RUNS = 30
ALGORITHM_NAMES = ("Baseline", "GA", "SA", "ACO", "PSO")
FIELDS = ["algorithm", "seed", "fitness", "feasible", "hard_violations",
          "soft_penalty", "runtime_seconds", "schedule"]
DEFAULT_PARAMETERS = {
    "Baseline": {},
    "GA": {"population_size": 30, "generations": 900,
           "crossover_probability": 0.65, "mutation_probability": 1.0,
           "tournament_size": 3, "max_patterns": 50000},
    "SA": {"initial_temperature": 50.0, "cooling_rate": 0.9995,
           "iterations": 16000, "min_temperature": 0.01,
           "max_iterations_without_improvement": 12000, "restarts": 3,
           "initial_perturbations": 0, "max_patterns": 50000},
    "ACO": {"n_ants": 20, "iterations": 400, "alpha": 1.0, "beta": 6.0,
            "rho": 0.15, "sample_size": 600, "max_patterns": 50000,
            "archive_size": 12},
    "PSO": {"swarm_size": 20, "iterations": 500, "inertia": 0.3,
            "c1": 0.8, "c2": 0.2},
}


def read_runs(path=RUNS_FILE):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Results CSV has missing columns.")
        return list(reader)


def checked_runs(rows):
    """Use one valid record per algorithm and seed; report ignored records."""
    unique, invalid, duplicates = {}, 0, 0
    for row in rows:
        try:
            name, seed = row["algorithm"], int(row["seed"])
            fitness = float(row["fitness"])
            hard = int(row["hard_violations"])
            soft = float(row["soft_penalty"])
            runtime = float(row["runtime_seconds"])
            flag = str(row["feasible"]).strip().lower()
            schedule = json.loads(row["schedule"])
            if (name not in ALGORITHM_NAMES or seed < 0 or min(hard, soft, runtime) < 0
                    or not all(math.isfinite(x) for x in (fitness, soft, runtime))
                    or flag not in ("true", "false") or (flag == "true") != (hard == 0)
                    or not math.isclose(fitness, soft + 10000 * hard, rel_tol=0, abs_tol=0.000001)
                    or not isinstance(schedule, dict) or not schedule):
                raise ValueError("Invalid result")
        except (ValueError, TypeError, KeyError, AttributeError):
            invalid += 1
            continue
        key = (name, seed)
        if key in unique:
            duplicates += 1
        unique[key] = row
    return list(unique.values()), invalid, duplicates


def missing_seeds(rows, target=TARGET_RUNS):
    done = {(r["algorithm"], int(r["seed"])) for r in rows}
    return {name: [seed for seed in range(1, target + 1)
                   if (name, seed) not in done] for name in ALGORITHM_NAMES}


def summarize_runs(rows):
    summary = []
    for name in ALGORITHM_NAMES:
        mine = [r for r in rows if r["algorithm"] == name]
        if not mine:
            continue
        values = [float(r["fitness"]) for r in mine]
        summary.append({
            "algorithm": name,
            "runs": len(mine),
            "feasible_runs": sum(str(r["feasible"]).lower() == "true" for r in mine),
            "best": min(values),
            "mean": round(statistics.mean(values), 2),
            "std": round(statistics.stdev(values), 2) if len(values) > 1 else None,
            "mean_runtime_seconds": round(statistics.mean(float(r["runtime_seconds"]) for r in mine), 3),
        })
    return summary


def write_csv(path, rows, fields):
    """Replace atomically after a complete write, never truncate on start."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8",
                                         dir=os.path.dirname(path), delete=False) as f:
            temp = f.name
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
    finally:
        if temp and os.path.exists(temp):
            os.remove(temp)


def save_run(result, path=CURRENT_RUNS_FILE):
    rows = read_runs(path)
    row = {
        "algorithm": result["algorithm_name"],
        "seed": result["seed"],
        "fitness": result["best_fitness"],
        "feasible": result["feasible"],
        "hard_violations": result["hard_violations"],
        "soft_penalty": result["soft_penalty"],
        "runtime_seconds": round(result["runtime_seconds"], 3),
        "schedule": json.dumps({e: "".join(row) for e, row in result["best_schedule"].items()}),
    }
    valid, invalid, duplicates = checked_runs(rows + [row])
    if invalid or duplicates:
        raise ValueError("Cannot save: invalid or duplicate experiment records. Existing file preserved.")
    write_csv(path, rows + [row], FIELDS)


def save_summary(path=CURRENT_RUNS_FILE, output=CURRENT_SUMMARY_FILE):
    rows, _, _ = checked_runs(read_runs(path))
    summary = summarize_runs(rows)
    if summary:
        write_csv(output, summary, list(summary[0]))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Inspect saved results or explicitly run new experiments.")
    parser.add_argument("--run", action="store_true", help="Run missing seeds using current code in results/current/.")
    parser.add_argument("--runs", type=int, default=TARGET_RUNS)
    parser.add_argument("--only", nargs="+", choices=ALGORITHM_NAMES, default=ALGORITHM_NAMES)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    path = CURRENT_RUNS_FILE if args.run else RUNS_FILE
    rows, invalid, duplicates = checked_runs(read_runs(path))
    if invalid or duplicates:
        print(f"Invalid records: {invalid}; duplicate seeds: {duplicates}")
        if args.run:
            parser.error("Fix the current CSV before resuming; no records were changed.")
    if args.run:
        import integration
        from problem_model import load_problem
        data = load_problem()
        missing = missing_seeds(rows, args.runs)
        print(f"Saving current-code runs to {path}; original results are untouched.", flush=True)
        for name in dict.fromkeys(args.only):
            for seed in missing[name]:
                result = integration.run(name, data, DEFAULT_PARAMETERS[name].copy(), seed=seed)
                save_run(result)
                save_summary()
                print(f"{name} seed {seed}/{args.runs}: fitness={result['best_fitness']}", flush=True)
        rows, _, _ = checked_runs(read_runs(path))
        save_summary()
    else:
        print("Read-only mode. No experiments were started. Use --run to create current-code results.")
    for row in summarize_runs(rows):
        print(row)
    for name, seeds in missing_seeds(rows, args.runs).items():
        print(f"{name}: {args.runs - len(seeds)}/{args.runs} target seeds; missing: {seeds}")


if __name__ == "__main__":
    main()
