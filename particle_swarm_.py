"""Hybrid discrete Particle Swarm Optimization (PSO + local search) for Instance 2.

Owner: Member 5.

Interface
    run_algorithm(problem_data, fitness_function=None, parameters=None,
                  random_seed=None) -> dict
    Uses the shared schedule format: {employee: ["E", "L", "-", ...]}.
    Lower fitness is better.

How continuous PSO is adapted to discrete shifts
    position   a complete schedule (one row per employee)
    velocity   one value per employee row: the probability that the row moves
    update     v = w*v + c1*r1*[row != pbest row] + c2*r2*[row != gbest row]
               v is limited to v_max
    movement   with probability v the whole row is copied from pbest or gbest,
               chosen in proportion to their pull
    mutation   with probability mutation_rate, a block of 1-3 days in a row is
               set to one shift or to days off, so new patterns are explored

    Whole rows are moved, not single cells, because every hard constraint in
    this instance concerns one employee only. Copying a valid row keeps it
    valid, while mixing single cells usually breaks working/rest sequences.

Local search (the hybrid part)
    After the particles move, local_search_steps small changes are tried on a
    working copy of the best schedule: either two employees exchange a block of
    up to 5 days, or both get a block change. A change is kept if its fitness is
    at most "threshold" worse than the best found so far (record-to-record
    travel), which lets the search leave local optima. The best schedule itself
    is only replaced by a strictly better one, and it guides the swarm.
    Set local_search_steps to 0 to run the PSO without it.

Handling invalid assignments
    Days off and shifts an employee cannot work are never assigned. After every
    move, a row that breaks a hard constraint is repaired by trying random
    block changes and keeping those that do not increase its violations. The
    violations are counted by the shared hard_breakdown(). A row may still be
    invalid after repair_attempts tries; the shared fitness then penalizes it.

Parameters (see DEFAULT_PARAMETERS)
    swarm_size       number of particles
    iterations       maximum number of iterations
    inertia          w, how much of the old velocity is kept
    c1               pull towards the particle's own best
    c2               pull towards the swarm's best
    v_max            maximum probability that a row moves (0..1)
    mutation_rate    probability of a block change per row (0..1)
    repair_attempts  maximum tries to repair one row
    local_search_steps  local search changes tried per iteration
    threshold        how much worse than the best a working schedule may be
    patience         stop after this many iterations without improvement
                     (None = run all iterations)
"""

import random
import time

from fitness_function import evaluate, hard_breakdown
from problem_model import (OFF, allowed_shifts, copy_schedule, employees,
                           load_problem, possible_values, print_schedule)

ALGORITHM_NAME = "Discrete PSO"

DEFAULT_PARAMETERS = {
    "swarm_size": 20,
    "iterations": 500,
    "inertia": 0.3,
    "c1": 0.8,
    "c2": 0.2,
    "v_max": 0.8,
    "mutation_rate": 0.2,
    "repair_attempts": 400,
    "patience": None,
    "local_search_steps": 1500,
    "threshold": 30,
}


def _validate(params):
    unknown = set(params) - set(DEFAULT_PARAMETERS)
    if unknown:
        raise ValueError(f"Unknown PSO parameters: {sorted(unknown)}")
    if params["swarm_size"] < 1 or params["iterations"] < 0:
        raise ValueError("swarm_size must be >= 1 and iterations >= 0")
    for name in ("inertia", "c1", "c2", "repair_attempts",
                 "local_search_steps", "threshold"):
        if params[name] < 0:
            raise ValueError(f"{name} must be >= 0")
    for name in ("v_max", "mutation_rate"):
        if not 0 <= params[name] <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if params["patience"] is not None and params["patience"] < 1:
        raise ValueError("patience must be >= 1 or None")


def run_algorithm(problem_data, fitness_function=None, parameters=None, random_seed=None):
    """Run discrete PSO and return the best schedule found."""
    start = time.perf_counter()
    fitness_function = fitness_function or evaluate
    params = {**DEFAULT_PARAMETERS, **(parameters or {})}
    _validate(params)
    rng = random.Random(random_seed)

    days = problem_data["days"]
    staff = employees(problem_data)
    values = {e: [possible_values(problem_data, e, d) for d in range(days)] for e in staff}
    blocks = {e: [OFF] + allowed_shifts(problem_data, e) for e in staff}
    cache = {}
    evaluations = 0

    def evaluate_schedule(schedule):
        nonlocal evaluations
        evaluations += 1
        return fitness_function(schedule, problem_data)

    def violations(emp, row):
        key = (emp, tuple(row))
        if key not in cache:
            cache[key] = sum(hard_breakdown({emp: row}, problem_data).values())
        return cache[key]

    def change_block(emp, row):
        length = min(rng.choice((1, 1, 2, 3)), days)
        first = rng.randrange(days - length + 1)
        value = rng.choice(blocks[emp])
        for day in range(first, first + length):
            row[day] = value if value in values[emp][day] else OFF

    def repair(emp, row):
        current = violations(emp, row)
        for _ in range(params["repair_attempts"]):
            if current == 0:
                break
            candidate = row[:]
            change_block(emp, candidate)
            score = violations(emp, candidate)
            if score <= current:
                row[:] = candidate
                current = score

    def neighbour(schedule):
        candidate = copy_schedule(schedule)
        first_emp, second_emp = rng.sample(staff, 2)
        if rng.random() < 0.5:
            # Two employees exchange the same block of days.
            length = rng.randint(1, min(5, days))
            first = rng.randrange(days - length + 1)
            for day in range(first, first + length):
                a, b = schedule[first_emp][day], schedule[second_emp][day]
                candidate[first_emp][day] = b if b in values[first_emp][day] else OFF
                candidate[second_emp][day] = a if a in values[second_emp][day] else OFF
        else:
            change_block(first_emp, candidate[first_emp])
            change_block(second_emp, candidate[second_emp])
        repair(first_emp, candidate[first_emp])
        repair(second_emp, candidate[second_emp])
        return candidate

    # --- Initialisation -------------------------------------------------
    swarm = params["swarm_size"]
    positions, velocities, best_positions, best_scores = [], [], [], []
    for _ in range(swarm):
        position = {e: [rng.choice(values[e][d]) for d in range(days)] for e in staff}
        for emp in staff:
            repair(emp, position[emp])
        positions.append(position)
        velocities.append({e: 0.0 for e in staff})
        best_positions.append(copy_schedule(position))
        best_scores.append(evaluate_schedule(position))

    leader = min(range(swarm), key=best_scores.__getitem__)
    global_best = copy_schedule(best_positions[leader])
    global_score = best_scores[leader]

    w, c1, c2 = params["inertia"], params["c1"], params["c2"]
    history = []
    stale = 0
    walker = global_best

    # --- Main loop ------------------------------------------------------
    for _ in range(params["iterations"]):
        improved = False
        for i, position in enumerate(positions):
            for emp in staff:
                row = position[emp]
                pull_personal = c1 * rng.random() * (row != best_positions[i][emp])
                pull_global = c2 * rng.random() * (row != global_best[emp])
                pull = pull_personal + pull_global

                velocity = min(params["v_max"], w * velocities[i][emp] + pull)
                velocities[i][emp] = velocity

                if pull and rng.random() < velocity:
                    if rng.random() * pull < pull_personal:
                        row[:] = best_positions[i][emp]
                    else:
                        row[:] = global_best[emp]

                if rng.random() < params["mutation_rate"]:
                    change_block(emp, row)
                repair(emp, row)

            score = evaluate_schedule(position)
            # "<=" lets particles drift across equally good schedules.
            if score <= best_scores[i]:
                best_scores[i] = score
                best_positions[i] = copy_schedule(position)
                if score < global_score:
                    global_score = score
                    global_best = copy_schedule(position)
                    improved = True

        # Local search that may walk through slightly worse schedules.
        for _ in range(params["local_search_steps"]):
            candidate = neighbour(walker)
            score = evaluate_schedule(candidate)
            if score <= global_score + params["threshold"]:
                walker = candidate
                if score < global_score:
                    improved = True
                    global_score = score
                    global_best = copy_schedule(candidate)

        history.append(global_score)
        stale = 0 if improved else stale + 1
        if params["patience"] is not None and stale >= params["patience"]:
            break

    return {
        "algorithm_name": ALGORITHM_NAME,
        "best_schedule": global_best,
        "best_fitness": global_score,
        "runtime_seconds": time.perf_counter() - start,
        "history": history,
        # Extra run information
        "iterations_run": len(history),
        "evaluations": evaluations,
        "parameters": params,
        "random_seed": random_seed,
    }


if __name__ == "__main__":
    from fitness_function import evaluate_detailed

    data = load_problem()
    result = run_algorithm(data, random_seed=1)
    print_schedule(result["best_schedule"])
    print()
    details = evaluate_detailed(result["best_schedule"], data)
    for key, value in details.items():
        print(key, ":", value)
    print("iterations :", result["iterations_run"])
    print("runtime_seconds :", round(result["runtime_seconds"], 2))
