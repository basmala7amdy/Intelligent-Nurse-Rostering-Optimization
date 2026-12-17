"""Automatic one-parameter-at-a-time tuning for the nurse rostering algorithms.

Each candidate is evaluated with the same seed set. Results are written to a
separate tuning_results.csv file; the original benchmark runs.csv is untouched.
"""
from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

import integration
from experiment_runner import DEFAULT_PARAMETERS

TUNING_CANDIDATES = {
    "GA": {
        "population_size": [20, 30, 40],
        "generations": [300, 600, 900],
        "crossover_probability": [0.50, 0.65, 0.80],
        "mutation_probability": [0.50, 0.75, 1.00],
        "tournament_size": [2, 3, 5],
    },
    "SA": {
        "initial_temperature": [25.0, 50.0, 75.0],
        "cooling_rate": [0.9990, 0.9995, 0.9998],
        "iterations": [4000, 8000, 16000],
        "restarts": [1, 2, 3],
    },
    "ACO": {
        "n_ants": [10, 20, 30],
        "iterations": [100, 250, 400],
        "alpha": [0.5, 1.0, 2.0],
        "beta": [3.0, 6.0, 9.0],
        "rho": [0.10, 0.15, 0.30],
        "archive_size": [6, 12, 20],
    },
    "PSO": {
        "swarm_size": [10, 20, 30],
        "iterations": [100, 250, 500],
        "inertia": [0.2, 0.3, 0.6],
        "c1": [0.5, 0.8, 1.2],
        "c2": [0.2, 0.8, 1.2],
        "mutation_rate": [0.10, 0.20, 0.35],
        "local_search_steps": [250, 750, 1500],
    },
}

TUNING_RESULTS_FILE = Path(__file__).resolve().parent / "tuning_results.csv"
TUNING_RUNS_FILE = Path(__file__).resolve().parent / "tuning_runs.csv"
TUNING_RAW_FIELDS = [
    "algorithm", "parameter", "candidate_value", "seed", "fitness",
    "feasible", "hard_violations", "soft_penalty", "runtime_seconds",
    "diversity_score", "unique_solutions", "diversity_samples",
]
TUNING_FIELDS = [
    "algorithm", "parameter", "candidate_value", "runs", "feasible_runs",
    "feasible_rate", "best_fitness", "mean_fitness", "std_fitness",
    "mean_runtime_seconds", "mean_diversity_score", "mean_unique_solutions", "seed_start", "seed_end",
]


def run_parameter_tuning(data, algorithm, parameter, candidate_values,
                         runs=3, seed_start=101, base_parameters=None,
                         progress_callback=None):
    """Evaluate candidate values and return (summary_rows, raw_rows, winner).

    This is a controlled one-factor-at-a-time experiment: all parameters other
    than `parameter` stay fixed, and every candidate uses identical seeds.
    Feasibility rate is the primary selection criterion, then mean fitness,
    then runtime. Lower fitness/runtime are better.
    """
    if algorithm not in TUNING_CANDIDATES:
        raise ValueError("Choose GA, SA, ACO, or PSO for parameter tuning.")
    if parameter not in TUNING_CANDIDATES[algorithm]:
        raise ValueError("The selected parameter is not supported for this algorithm.")
    if not candidate_values:
        raise ValueError("Select at least one candidate value.")
    if runs < 1 or seed_start < 0:
        raise ValueError("Runs must be positive and the starting seed cannot be negative.")

    params_base = DEFAULT_PARAMETERS[algorithm].copy()
    if base_parameters:
        params_base.update(base_parameters)

    summary, raw = [], []
    total = len(candidate_values) * runs
    completed = 0

    for candidate in candidate_values:
        scores, runtimes, diversity_scores, unique_counts, feasible_count = [], [], [], [], 0
        for offset in range(runs):
            seed = seed_start + offset
            params = params_base.copy()
            params[parameter] = candidate
            result = integration.run(algorithm, data, params, seed)
            fitness = float(result["best_fitness"])
            runtime = float(result["runtime_seconds"])
            if not math.isfinite(fitness) or not math.isfinite(runtime):
                raise ValueError("An experiment returned a non-finite metric.")
            scores.append(fitness)
            runtimes.append(runtime)
            diversity_scores.append(float(result.get("diversity_score", 0.0)))
            unique_counts.append(int(result.get("unique_solutions", 0)))
            feasible_count += int(bool(result["feasible"]))
            raw.append({
                "algorithm": algorithm,
                "parameter": parameter,
                "candidate_value": candidate,
                "seed": seed,
                "fitness": fitness,
                "feasible": bool(result["feasible"]),
                "hard_violations": int(result["hard_violations"]),
                "soft_penalty": float(result["soft_penalty"]),
                "runtime_seconds": runtime,
                "diversity_score": float(result.get("diversity_score", 0.0)),
                "unique_solutions": int(result.get("unique_solutions", 0)),
                "diversity_samples": int(result.get("diversity_samples", 0)),
            })
            completed += 1
            if progress_callback:
                progress_callback(completed / total, candidate, seed, completed, total)

        summary.append({
            "algorithm": algorithm,
            "parameter": parameter,
            "candidate_value": candidate,
            "runs": runs,
            "feasible_runs": feasible_count,
            "feasible_rate": feasible_count / runs,
            "best_fitness": min(scores),
            "mean_fitness": statistics.mean(scores),
            "std_fitness": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "mean_runtime_seconds": statistics.mean(runtimes),
            "mean_diversity_score": statistics.mean(diversity_scores),
            "mean_unique_solutions": statistics.mean(unique_counts),
            "seed_start": seed_start,
            "seed_end": seed_start + runs - 1,
        })

    # Prefer configurations that produce valid schedules consistently.
    winner = min(
        summary,
        key=lambda row: (
            -row["feasible_rate"],
            row["mean_fitness"],
            row["mean_runtime_seconds"],
        ),
    )
    return summary, raw, winner


def append_tuning_results(rows, path=TUNING_RESULTS_FILE):
    """Append results to a dedicated CSV, preserving previous tuning sessions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TUNING_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def append_tuning_runs(rows, path=TUNING_RUNS_FILE):
    """Append every individual run for reproducibility and later analysis."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TUNING_RAW_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
