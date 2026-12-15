import math
import random
import time

from problem_model import OFF, possible_values, load_problem
from fitness_function import evaluate, evaluate_detailed


def feasible_patterns(data, emp, slots, rng, limit):
    rules = data["staff"][emp]
    days, shifts = data["days"], data["shifts"]
    options = [possible_values(data, emp, d) for d in range(days)]

    for values in options:
        rng.shuffle(values)

    on, off = {}, {}
    for requests, target in ((data["on_requests"], on), (data["off_requests"], off)):
        for e, d, s, w in requests:
            if e == emp:
                target[d, s] = target.get((d, s), 0) + w

    max_length = max(s["length"] for s in shifts.values())
    counts = dict.fromkeys(shifts, 0)
    row, patterns = [], []

    def visit(day, minutes, run, worked_weekends):
        if len(patterns) >= limit or minutes + (days - day) * max_length < rules["min_minutes"]:
            return

        if day == days:
            indices = tuple(slots[d, s] for d, s in enumerate(row) if (d, s) in slots)
            cost = sum(w for (d, s), w in on.items() if row[d] != s)
            cost += sum(w for (d, s), w in off.items() if row[d] == s)
            patterns.append((tuple(row), indices, cost, sum(1 << j for j in indices)))
            return

        for shift in options[day]:
            working = shift != OFF
            previous = row[-1] if row else OFF
            same = day > 0 and working == (previous != OFF)

            if day > 0 and not same and day - run > 0:
                minimum = rules["min_consecutive"] if previous != OFF else rules["min_days_off"]
                if run < minimum:
                    continue

            new_run = run + 1 if same else 1
            new_minutes, new_weekends = minutes, worked_weekends

            if working:
                new_minutes += shifts[shift]["length"]
                if new_minutes > rules["max_minutes"] or counts[shift] >= rules["max_shifts"][shift]:
                    continue
                if new_run > rules["max_consecutive"]:
                    continue
                if previous != OFF and shift in shifts[previous]["cannot_follow"]:
                    continue
                if day % 7 in (5, 6):
                    new_weekends |= 1 << (day // 7)
                    if new_weekends.bit_count() > rules["max_weekends"]:
                        continue
                counts[shift] += 1

            row.append(shift)
            visit(day + 1, new_minutes, new_run, new_weekends)
            row.pop()
            if working:
                counts[shift] -= 1

    visit(0, 0, 0, 0)
    return patterns


def run_algorithm(problem_data, fitness_function=None, parameters=None, random_seed=None):
    start = time.perf_counter()
    data = problem_data
    fitness_function = fitness_function or evaluate
    p = parameters or {}
    rng = random.Random(random_seed)

    n_ants = p.get("n_ants", 20)
    iterations = p.get("iterations", 400)
    alpha = p.get("alpha", 1.0)
    beta = p.get("beta", 6.0)
    rho = p.get("rho", 0.15)
    sample_size = p.get("sample_size", 600)
    max_patterns = p.get("max_patterns", 50000)
    archive_size = p.get("archive_size", 12)

    staff, cover = list(data["staff"]), data["cover"]
    slots = {(d, s): i for i, (d, s, _, _, _) in enumerate(cover)}
    patterns = {e: feasible_patterns(data, e, slots, rng, max_patterns) for e in staff}

    if not all(patterns.values()):
        raise ValueError("No feasible roster for at least one employee.")

    pheromone = {e: {} for e in staff}
    best_fitness, best = float("inf"), None
    history, archive = [], []
    archive_keys = set()
    scale = max(1, max((u for _, _, _, u, _ in cover), default=1))

    for _ in range(iterations):
        iteration_best, iteration_fitness = None, float("inf")

        for ant in range(n_ants):
            order = staff[:]
            rng.shuffle(order)
            coverage = [0] * len(cover)
            selected = {}

            if archive and ant % 10 != 0:
                base = best if ant % 3 == 0 else rng.choice(archive)[1]
                changes = rng.choice([1, 2, 2, 3, 3, 4, 5, 7])
                keep = max(0, len(staff) - changes)

                for e in order[:keep]:
                    selected[e] = base[e]
                    for slot in patterns[e][base[e]][1]:
                        coverage[slot] += 1

                order = order[keep:]

            for e in order:
                pool, trail = patterns[e], pheromone[e]
                candidates = set(rng.sample(range(len(pool)), min(sample_size, len(pool))))
                candidates.update(trail)
                candidates.update(sol[e] for _, sol in archive)
                candidates = sorted(candidates)

                masks = {}
                for i, (_, _, need, u, o) in enumerate(cover):
                    value = u if coverage[i] < need else -o
                    masks[value] = masks.get(value, 0) | (1 << i)

                groups = list(masks.items())
                scores = [
                    sum(v * (pool[k][3] & mask).bit_count() for v, mask in groups) - pool[k][2]
                    for k in candidates
                ]

                top = max(scores)
                weights = [
                    trail.get(k, 1.0) ** alpha * math.exp(beta * (score - top) / scale)
                    for k, score in zip(candidates, scores)
                ]

                chosen = rng.choices(candidates, weights=weights, k=1)[0]
                selected[e] = chosen

                for slot in pool[chosen][1]:
                    coverage[slot] += 1

            schedule = {e: list(patterns[e][selected[e]][0]) for e in staff}
            fitness = fitness_function(schedule, data)
            key = tuple(selected[e] for e in staff)

            if key not in archive_keys and (len(archive) < archive_size or fitness < archive[-1][0]):
                archive.append((fitness, selected.copy()))
                archive_keys.add(key)
                archive.sort(key=lambda item: item[0])

                if len(archive) > archive_size:
                    _, removed = archive.pop()
                    archive_keys.remove(tuple(removed[e] for e in staff))

            if fitness < iteration_fitness:
                iteration_fitness, iteration_best = fitness, selected

            if fitness < best_fitness:
                best_fitness, best = fitness, selected.copy()

        for e in staff:
            trail = pheromone[e]

            for k in list(trail):
                trail[k] = 1 + (trail[k] - 1) * (1 - rho)
                if trail[k] < 1.02:
                    del trail[k]

            for sol, amount in ((iteration_best, 0.5), (best, 0.25)):
                k = sol[e]
                trail[k] = min(4.0, trail.get(k, 1.0) + amount)

        history.append(best_fitness)

    return {
        "algorithm_name": "ACO",
        "best_schedule": {e: list(patterns[e][best[e]][0]) for e in staff},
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

    for key, value in evaluate_detailed(result["best_schedule"], data).items():
        print(key, ":", value)
