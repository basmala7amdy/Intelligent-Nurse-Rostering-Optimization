import contextlib
import io
import random
import time

import ant_colony
import baseline
import genetic_algorithm
import particle_swarm_
import simulated_annealing
from fitness_function import evaluate, evaluate_detailed
from problem_model import load_problem

GA_DEFAULTS = {
    name: getattr(genetic_algorithm, name)
    for name in ["POPULATION_SIZE", "GENERATIONS", "CROSSOVER_PROBABILITY",
                 "MUTATION_PROBABILITY", "TOURNAMENT_SIZE", "GREEDY_SEEDS",
                 "REPAIR_PROBABILITY", "REPAIR_ATTEMPTS"]
}


def run_ga(data, parameters, seed):
    """genetic_algorithm.py has no run_algorithm, so we wrap it here."""
    settings = {**GA_DEFAULTS, **{k.upper(): v for k, v in parameters.items()}}
    for name, value in settings.items():
        setattr(genetic_algorithm, name, value)
    genetic_algorithm.data = data
    random.seed(seed)

    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):  # hide its progress prints
        schedule = genetic_algorithm.run_genetic_algorithm()

    return {
        "best_schedule": schedule,
        "best_fitness": evaluate(schedule, data),
        "runtime_seconds": time.perf_counter() - start,
        "history": [],  # the GA does not return its history
    }


def run_module(module):
    def run(data, parameters, seed):
        return module.run_algorithm(data, evaluate, parameters or None, random_seed=seed)
    return run


ALGORITHMS = {
    "Baseline": run_module(baseline),
    "GA": run_ga,
    "SA": run_module(simulated_annealing),
    "ACO": run_module(ant_colony),
    "PSO": run_module(particle_swarm_),
}


def run(name, data=None, parameters=None, seed=None):
    """Run one algorithm and return the same result format for all of them."""
    data = data or load_problem()
    result = ALGORITHMS[name](data, parameters or {}, seed)
    details = evaluate_detailed(result["best_schedule"], data)
    return {
        "algorithm_name": name,
        "seed": seed,
        "best_schedule": result["best_schedule"],
        "best_fitness": details["fitness"],
        "runtime_seconds": result["runtime_seconds"],
        "history": result.get("history", []),
        "feasible": details["feasible"],
        "hard_violations": details["hard_violations"],
        "soft_penalty": details["soft_penalty"],
        "details": details,
    }


if __name__ == "__main__":
    data = load_problem()
    for name in ALGORITHMS:
        r = run(name, data, seed=1)
        print(f"{name:9} fitness={r['best_fitness']:<8} feasible={r['feasible']} "
              f"time={r['runtime_seconds']:.1f}s")