import random
import time
import numpy as np
from problem_model import OFF, possible_values, load_problem, print_schedule
from fitness_function import evaluate, evaluate_detailed

POPULATION_SIZE = 30
GENERATIONS = 900
CROSSOVER_PROBABILITY = 0.65
MUTATION_PROBABILITY = 1.0
TOURNAMENT_SIZE = 3
MAX_PATTERNS = 50000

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
            patterns.append((tuple(row), indices, cost))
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
    np_rng = np.random.default_rng(random_seed)
    population_size = p.get("population_size", 30)
    generations = p.get("generations", 900)
    crossover_rate = p.get("crossover_probability", 0.65)
    mutation_rate = p.get("mutation_probability", 1.0)
    tournament_size = p.get("tournament_size", 3)
    max_patterns = p.get("max_patterns", 50000)
    staff, cover = list(data["staff"]), data["cover"]
    slots = {(day, shift): i for i, (day, shift, _, _, _) in enumerate(cover)}
    pools = [feasible_patterns(data, emp, slots, rng, max_patterns) for emp in staff]
    if not all(pools):
        raise ValueError("No feasible roster for at least one employee.")
    n = len(staff)
    matrices, costs = [], []
    for pool in pools:
        matrix = np.zeros((len(pool), len(cover)), dtype=np.int32)
        for i, pattern in enumerate(pool):
            matrix[i, list(pattern[1])] = 1
        matrices.append(matrix)
        costs.append(np.array([pattern[2] for pattern in pool], dtype=np.int32))
    available = sum(matrix.mean(axis=0) for matrix in matrices)
    pressure = np.array([
        int(10 * need / max(0.1, available[j]))
        for j, (_, _, need, _, _) in enumerate(cover)
    ], dtype=np.int32)

    def decode(chromosome):
        return {emp: list(pools[i][chromosome[i]][0]) for i, emp in enumerate(staff)}

    def score(chromosome):
        return fitness_function(decode(chromosome), data)

    def coverage_values(coverage):
        return np.array([
            under if coverage[j] < need else -over
            for j, (_, _, need, under, over) in enumerate(cover)
        ], dtype=np.int32)

    def top_candidates(scores, current):
        k = min(100, len(scores))
        noisy = scores * 10 + np_rng.integers(0, 10, len(scores), dtype=np.int32)
        return np.unique(np.append(np.argpartition(noisy, -k)[-k:], current))

    def mutate_pair(chromosome, a, b, coverage):
        values = coverage_values(coverage)
        overlap = np.array([
            under + over if coverage[j] == need - 1 else 0
            for j, (_, _, need, under, over) in enumerate(cover)
        ], dtype=np.int32)
        scores_a = matrices[a] @ values - costs[a]
        scores_b = matrices[b] @ values - costs[b]
        choices_a = top_candidates(scores_a, chromosome[a])
        choices_b = top_candidates(scores_b, chromosome[b])
        combined = (
            scores_a[choices_a, None] + scores_b[choices_b][None, :]
            - (matrices[a][choices_a] * overlap) @ matrices[b][choices_b].T
        )
        best_pairs = np.flatnonzero(combined.ravel() == combined.max())
        x, y = np.unravel_index(np_rng.choice(best_pairs), combined.shape)
        chromosome[a] = int(choices_a[x])
        chromosome[b] = int(choices_b[y])
        return tuple(chromosome)

    def mutate(chromosome, indices, initial=False):
        coverage = [0] * len(cover)
        changing = set(indices)
        for i, gene in enumerate(chromosome):
            if i not in changing:
                for j in pools[i][gene][1]:
                    coverage[j] += 1
        if len(indices) == 2:
            return mutate_pair(chromosome, *indices, coverage)
        rng.shuffle(indices)
        for i in indices:
            values = coverage_values(coverage)
            if rng.random() < 0.4:
                values += np.where(values > 0, pressure, 0)
            scores = matrices[i] @ values - costs[i]
            if not initial and rng.random() < 0.4:
                scores += np_rng.integers(
                    0, rng.choice([10, 30, 100, 150]), len(pools[i]), dtype=np.int32
                )
            choices = np.flatnonzero(scores == scores.max())
            gene = int(np_rng.choice(choices))
            chromosome[i] = gene
            for j in pools[i][gene][1]:
                coverage[j] += 1
        return tuple(chromosome)

    def initialize():
        chromosome = [rng.randrange(len(pool)) for pool in pools]
        return mutate(chromosome, list(range(n)), initial=True)
    population = sorted((score(c), c) for c in (initialize() for _ in range(population_size)))
    best_fitness, best = population[0]
    history = []

    def tournament_selection():
        return min(rng.sample(population, min(tournament_size, len(population))))[1]

    def crossover(parent1, parent2):
        child = list(parent1)
        if rng.random() < crossover_rate:
            for i in rng.sample(range(n), min(n, rng.choice([1, 2, 3, 4]))):
                child[i] = parent2[i]
        return child
    for _ in range(generations):
        for child_index in range(population_size):
            if child_index == 0:
                child = initialize()
            else:
                child = crossover(tournament_selection(), tournament_selection())
                if rng.random() < mutation_rate:
                    changes = min(n, rng.choice([1, 2, 2, 2, 3, 3, 4, 5, 7]))
                    child = mutate(child, rng.sample(range(n), changes))
                else:
                    child = tuple(child)
            fitness = score(child)
            if fitness < best_fitness:
                best_fitness, best = fitness, child
            if child not in {c for _, c in population} and fitness <= population[-1][0]:
                population.append((fitness, child))
                population.sort()
                population.pop()
        history.append(best_fitness)
    return {
        "algorithm_name": "GA",
        "best_schedule": decode(best),
        "best_fitness": best_fitness,
        "runtime_seconds": time.perf_counter() - start,
        "history": history
    }

def run_genetic_algorithm():
    return run_algorithm(load_problem(), random_seed=9)["best_schedule"]

if __name__ == "__main__":
    data = load_problem()
    result = run_algorithm(data, random_seed=9)
    print("Algorithm:", result["algorithm_name"])
    print("Best Fitness:", result["best_fitness"])
    print("Runtime:", result["runtime_seconds"])
    print_schedule(result["best_schedule"])
    for key, value in evaluate_detailed(result["best_schedule"], data).items():
        print(key, ":", value)
