import math
import random
import time

import numpy as np

from problem_model import OFF, possible_values, load_problem, print_schedule
from fitness_function import evaluate, evaluate_detailed


DEFAULT_PARAMETERS = {
    "initial_temperature": 50.0,
    "cooling_rate": 0.9995,
    "iterations": 16000,
    "min_temperature": 0.01,
    "max_iterations_without_improvement": 12000,
    "restarts": 3,
    "initial_perturbations": 0,
    "max_patterns": 50000,
}


# STEP 0: Generate valid individual schedules
def feasible_patterns(data, emp, slots, rng, limit):
    rules = data["staff"][emp]
    days = data["days"]
    shifts = data["shifts"]

    options = [possible_values(data, emp, day) for day in range(days)]

    for values in options:
        rng.shuffle(values)

    on_requests = {}
    off_requests = {}

    for requests, target in (
        (data["on_requests"], on_requests),
        (data["off_requests"], off_requests),
    ):
        for employee, day, shift, weight in requests:
            if employee == emp:
                target[day, shift] = target.get((day, shift), 0) + weight

    max_length = max(shift["length"] for shift in shifts.values())
    counts = dict.fromkeys(shifts, 0)
    row = []
    patterns = []

    def visit(day, minutes, run, worked_weekends):
        if len(patterns) >= limit:
            return

        if minutes + (days - day) * max_length < rules["min_minutes"]:
            return

        if day == days:
            # Check the employee's minimum working minutes.
            if minutes < rules["min_minutes"]:
                return

            indices = tuple(
                slots[day_index, shift]
                for day_index, shift in enumerate(row)
                if (day_index, shift) in slots
            )

            cost = sum(
                weight
                for (request_day, shift), weight in on_requests.items()
                if row[request_day] != shift
            )

            cost += sum(
                weight
                for (request_day, shift), weight in off_requests.items()
                if row[request_day] == shift
            )

            patterns.append((tuple(row), indices, cost))
            return

        for shift in options[day]:
            working = shift != OFF
            previous = row[-1] if row else OFF
            same = day > 0 and working == (previous != OFF)

            if day > 0 and not same and day - run > 0:
                minimum = (
                    rules["min_consecutive"]
                    if previous != OFF
                    else rules["min_days_off"]
                )

                if run < minimum:
                    continue

            new_run = run + 1 if same else 1
            new_minutes = minutes
            new_weekends = worked_weekends

            if working:
                new_minutes += shifts[shift]["length"]

                if new_minutes > rules["max_minutes"]:
                    continue

                if counts[shift] >= rules["max_shifts"][shift]:
                    continue

                if new_run > rules["max_consecutive"]:
                    continue

                if previous != OFF and shift in shifts[previous]["cannot_follow"]:
                    continue

                if day % 7 in (5, 6):
                    new_weekends = worked_weekends | {day // 7}

                    if len(new_weekends) > rules["max_weekends"]:
                        continue

                counts[shift] += 1

            row.append(shift)
            visit(day + 1, new_minutes, new_run, new_weekends)
            row.pop()

            if working:
                counts[shift] -= 1

    visit(0, 0, 0, set())

    return patterns


# STEP 1: Calculate the acceptance probability
def acceptance_probability(current_fitness, candidate_fitness, temperature):
    delta = candidate_fitness - current_fitness

    if delta <= 0:
        return 1.0

    if temperature <= 0:
        return 0.0

    return math.exp(-delta / temperature)


# STEP 2: Prepare patterns and shared data
def run_algorithm(
    problem_data,
    fitness_function=None,
    parameters=None,
    random_seed=None,
):
    start = time.perf_counter()

    data = problem_data
    evaluator = fitness_function or evaluate

    settings = DEFAULT_PARAMETERS.copy()
    settings.update(parameters or {})

    for key in (
        "initial_temperature",
        "cooling_rate",
        "min_temperature",
    ):
        settings[key] = float(settings[key])

    for key in (
        "iterations",
        "restarts",
        "max_iterations_without_improvement",
        "initial_perturbations",
        "max_patterns",
    ):
        settings[key] = int(settings[key])

    if (
        settings["initial_temperature"] <= 0
        or not 0 < settings["cooling_rate"] < 1
    ):
        raise ValueError("Invalid temperature or cooling rate.")

    if min(
        settings["iterations"],
        settings["restarts"],
        settings["max_patterns"],
    ) < 1:
        raise ValueError(
            "Iterations, restarts and pattern limit must be positive."
        )

    rng = random.Random(random_seed)
    np_rng = np.random.default_rng(random_seed)

    staff = list(data["staff"])
    cover = data["cover"]

    slots = {
        (day, shift): index
        for index, (day, shift, _, _, _) in enumerate(cover)
    }

    pools = [
        feasible_patterns(
            data,
            employee,
            slots,
            rng,
            settings["max_patterns"],
        )
        for employee in staff
    ]

    if not all(pools):
        raise ValueError("No feasible roster for at least one employee.")

    n = len(staff)
    matrices = []
    costs = []

    for pool in pools:
        matrix = np.zeros(
            (len(pool), len(cover)),
            dtype=np.int32,
        )

        for index, pattern in enumerate(pool):
            matrix[index, list(pattern[1])] = 1

        matrices.append(matrix)
        costs.append(
            np.array(
                [pattern[2] for pattern in pool],
                dtype=np.int32,
            )
        )

    def decode(solution):
        return {
            employee: list(pools[index][solution[index]][0])
            for index, employee in enumerate(staff)
        }

    def score(solution):
        return evaluator(decode(solution), data)

    available = sum(matrix.mean(axis=0) for matrix in matrices)

    pressure = np.array(
        [
            int(10 * need / max(0.1, available[index]))
            for index, (_, _, need, _, _) in enumerate(cover)
        ],
        dtype=np.int32,
    )

    # STEP 3: Generate a neighboring solution
    def generate_neighbor(solution, indices, initial=False):
        neighbor = list(solution)
        coverage = [0] * len(cover)
        changing = set(indices)

        for index, gene in enumerate(neighbor):
            if index not in changing:
                for slot in pools[index][gene][1]:
                    coverage[slot] += 1

        rng.shuffle(indices)

        for index in indices:
            values = np.array(
                [
                    under if coverage[j] < need else -over
                    for j, (_, _, need, under, over) in enumerate(cover)
                ],
                dtype=np.int32,
            )

            if rng.random() < 0.4:
                values += np.where(values > 0, pressure, 0)

            scores = matrices[index] @ values - costs[index]

            if not initial and rng.random() < 0.7:
                noise_limit = rng.choice([10, 30, 100, 150, 250])
                scores += np_rng.integers(
                    0,
                    noise_limit,
                    len(pools[index]),
                    dtype=np.int32,
                )

            choices = np.flatnonzero(scores == scores.max())
            gene = int(np_rng.choice(choices))
            neighbor[index] = gene

            for slot in pools[index][gene][1]:
                coverage[slot] += 1

        return tuple(neighbor)

    # STEP 4: Initialize the restarts
    best = None
    best_fitness = float("inf")
    initial_fitness = None
    history = []
    completed = 0

    for restart in range(settings["restarts"]):
        current = generate_neighbor(
            [0] * n,
            list(range(n)),
            initial=True,
        )

        perturbations = (
            settings["initial_perturbations"] if restart else 0
        )

        for _ in range(perturbations):
            current = generate_neighbor(
                current,
                rng.sample(range(n), min(3, n)),
            )

        current_fitness = score(current)

        if initial_fitness is None:
            initial_fitness = current_fitness
            history.append(initial_fitness)

        if current_fitness < best_fitness:
            best = current
            best_fitness = current_fitness

        temperature = settings["initial_temperature"]
        no_improvement = 0

        # STEP 5: Run Simulated Annealing
        for _ in range(settings["iterations"]):
            if temperature < settings["min_temperature"]:
                break

            if (
                settings["max_iterations_without_improvement"] > 0
                and no_improvement
                >= settings["max_iterations_without_improvement"]
            ):
                break

            changes = min(
                n,
                rng.choice([1, 1, 2, 2, 3, 4, 5, 7]),
            )

            candidate = generate_neighbor(
                current,
                rng.sample(range(n), changes),
            )

            candidate_fitness = score(candidate)

            probability = acceptance_probability(
                current_fitness,
                candidate_fitness,
                temperature,
            )

            if probability >= 1 or rng.random() < probability:
                current = candidate
                current_fitness = candidate_fitness

            if current_fitness < best_fitness:
                best = current
                best_fitness = current_fitness
                no_improvement = 0
            else:
                no_improvement += 1

            completed += 1

            if completed % 100 == 0:
                history.append(best_fitness)

            temperature *= settings["cooling_rate"]

    # STEP 6: Return the best result
    history.append(best_fitness)

    return {
        "algorithm_name": "Simulated Annealing (SA)",
        "best_schedule": decode(best),
        "best_fitness": best_fitness,
        "runtime_seconds": time.perf_counter() - start,
        "history": history,
        "initial_fitness": initial_fitness,
        "iterations": completed,
        "parameters": settings.copy(),
    }


if __name__ == "__main__":
    data = load_problem()
    result = run_algorithm(data, random_seed=4)

    print("Algorithm:", result["algorithm_name"])
    print("Initial fitness:", result["initial_fitness"])
    print("Best fitness:", result["best_fitness"])
    print("Runtime:", round(result["runtime_seconds"], 3), "seconds")
    print("Iterations:", result["iterations"])
    print(
        "Details:",
        evaluate_detailed(result["best_schedule"], data),
    )

    print_schedule(result["best_schedule"])
