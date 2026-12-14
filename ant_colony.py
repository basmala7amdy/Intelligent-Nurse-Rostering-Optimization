import random
import time

from problem_model import OFF, empty_schedule, possible_values, load_problem
from fitness_function import evaluate, evaluate_detailed


def run_algorithm(problem_data, fitness_function=None,
                  parameters=None, random_seed=None):

    start = time.perf_counter()
    data = problem_data
    fitness_function = fitness_function or evaluate
    parameters = parameters or {}
    rng = random.Random(random_seed)

    n_ants = parameters.get("n_ants", 30)
    alpha = parameters.get("alpha", 1.0)
    beta = parameters.get("beta", 2.0)
    rho = parameters.get("rho", 0.1)
    iterations = parameters.get("iterations", 300)

    staff = list(data["staff"])
    days = data["days"]

    choices = {
        (emp, day): possible_values(data, emp, day)
        for emp in staff
        for day in range(days)
    }

    pheromone = {
        (emp, day, shift): 1.0
        for (emp, day), values in choices.items()
        for shift in values
    }

    demand = {
        (day, shift): need
        for day, shift, need, _, _ in data["cover"]
    }

    on_requests = {
        (emp, day, shift): weight
        for emp, day, shift, weight in data["on_requests"]
    }

    off_requests = {
        (emp, day, shift): weight
        for emp, day, shift, weight in data["off_requests"]
    }

    best_schedule = None
    best_fitness = float("inf")
    history = []

    for iteration in range(iterations):

        iteration_best = None
        iteration_fitness = float("inf")

        for _ in range(n_ants):

            schedule = empty_schedule(data)
            coverage = {}
            order = staff[:]
            rng.shuffle(order)

            for emp in order:

                rules = data["staff"][emp]
                minutes = 0
                consecutive = 0
                rest_days = 0
                has_worked = False
                counts = {s: 0 for s in data["shifts"]}
                worked_weekends = set()

                for day in range(days):

                    candidates = []
                    weights = []

                    for shift in choices[emp, day]:

                        heuristic = 1.0

                        if shift != OFF:

                            if has_worked and 0 < rest_days < rules["min_days_off"]:
                                continue

                            if consecutive == 0 and day > 0:
                                end = min(days, day + rules["min_consecutive"])

                                if any(
                                    choices[emp, future] == [OFF]
                                    for future in range(day, end)
                                ):
                                    continue

                            length = data["shifts"][shift]["length"]

                            if counts[shift] >= rules["max_shifts"][shift]:
                                continue

                            if minutes + length > rules["max_minutes"]:
                                continue

                            if consecutive >= rules["max_consecutive"]:
                                continue

                            if day > 0:
                                previous = schedule[emp][day - 1]

                                if previous != OFF and shift in data["shifts"][previous]["cannot_follow"]:
                                    continue

                            if day % 7 in (5, 6):
                                if day // 7 not in worked_weekends:
                                    if len(worked_weekends) >= rules["max_weekends"]:
                                        continue

                            remaining = demand.get((day, shift), 0)
                            remaining -= coverage.get((day, shift), 0)

                            heuristic += max(0, remaining) * 3

                            if minutes < rules["min_minutes"]:
                                heuristic += 5

                            if 0 < consecutive < rules["min_consecutive"]:
                                heuristic += 10

                            heuristic += on_requests.get((emp, day, shift), 0)
                            heuristic /= 1 + off_requests.get((emp, day, shift), 0)

                        else:

                            if 0 < consecutive < rules["min_consecutive"]:
                                heuristic *= 0.000001

                            if minutes < rules["min_minutes"]:
                                heuristic *= 0.2

                        tau = pheromone[emp, day, shift]

                        candidates.append(shift)
                        weights.append(tau ** alpha * heuristic ** beta)

                    if (
                        0 < consecutive < rules["min_consecutive"]
                        and day - consecutive > 0
                        and any(s != OFF for s in candidates)
                    ):
                        if OFF in candidates:
                            index = candidates.index(OFF)
                            candidates.pop(index)
                            weights.pop(index)

                    selected = rng.choices(
                        candidates, weights=weights, k=1
                    )[0]

                    schedule[emp][day] = selected

                    if selected == OFF:
                        consecutive = 0
                        rest_days += 1

                    else:
                        rest_days = 0
                        has_worked = True
                        consecutive += 1
                        counts[selected] += 1
                        minutes += data["shifts"][selected]["length"]

                        key = (day, selected)
                        coverage[key] = coverage.get(key, 0) + 1

                        if day % 7 in (5, 6):
                            worked_weekends.add(day // 7)

            fitness = fitness_function(schedule, data)

            if fitness < iteration_fitness:
                iteration_best = schedule
                iteration_fitness = fitness

            if fitness < best_fitness:
                best_schedule = schedule
                best_fitness = fitness

        for key in pheromone:
            pheromone[key] = max(0.01, pheromone[key] * (1 - rho))

        deposit = 1 / (1 + iteration_fitness)

        for emp, row in iteration_best.items():
            for day, shift in enumerate(row):
                pheromone[emp, day, shift] += deposit

        history.append(best_fitness)

    return {
        "algorithm_name": "ACO",
        "best_schedule": best_schedule,
        "best_fitness": best_fitness,
        "runtime_seconds": time.perf_counter() - start,
        "history": history
    }


if __name__ == "__main__":

    data = load_problem()
    result = run_algorithm(data, random_seed=42)

    print("Algorithm:", result["algorithm_name"])
    print("Best Fitness:", result["best_fitness"])
    print("Runtime:", result["runtime_seconds"])

    details = evaluate_detailed(result["best_schedule"], data)

    for key, value in details.items():
        print(key, ":", value)