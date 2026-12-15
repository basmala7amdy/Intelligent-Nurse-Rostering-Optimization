
import random

from problem_model import (
    load_problem,
    random_schedule,
    possible_values,
    copy_schedule,
    print_schedule,
    OFF,
)

from fitness_function import evaluate_detailed
from baseline import greedy_schedule, can_work


# =====================================
# LOAD PROBLEM
# =====================================

data = load_problem()


# =====================================
# GA PARAMETERS
# =====================================

POPULATION_SIZE = 100
GENERATIONS = 500

CROSSOVER_PROBABILITY = 0.9
MUTATION_PROBABILITY = 0.01

TOURNAMENT_SIZE = 3
GREEDY_SEEDS = 15

REPAIR_PROBABILITY = 0.3
REPAIR_ATTEMPTS = 30

RANDOM_SEED = None

if RANDOM_SEED is not None:
    random.seed(RANDOM_SEED)


# =====================================
# EVALUATION
# =====================================

def get_score(chromosome):

    details = evaluate_detailed(chromosome, data)

    return (
        details["hard_violations"],
        details["soft_penalty"]
    )


# =====================================
# INITIAL POPULATION
# =====================================

def diversify_schedule(schedule, changes=5):

    child = copy_schedule(schedule)

    nurses = list(child.keys())

    for _ in range(changes):

        nurse = random.choice(nurses)
        day = random.randrange(data["days"])

        values = possible_values(data, nurse, day)

        child[nurse][day] = random.choice(values)

    return child


def create_population():

    population = []

    greedy = greedy_schedule(data)

    population.append(copy_schedule(greedy))

    for _ in range(GREEDY_SEEDS - 1):

        population.append(
            diversify_schedule(greedy, changes=5)
        )

    while len(population) < POPULATION_SIZE:

        population.append(random_schedule(data))

    return population


# =====================================
# TOURNAMENT SELECTION
# =====================================

def tournament_selection(population, scores):

    candidates = random.sample(
        range(len(population)),
        min(TOURNAMENT_SIZE, len(population))
    )

    winner = min(
        candidates,
        key=lambda i: scores[i]
    )

    return population[winner]


# =====================================
# CROSSOVER
# =====================================

def crossover(parent1, parent2):

    child1 = copy_schedule(parent1)
    child2 = copy_schedule(parent2)

    if random.random() < CROSSOVER_PROBABILITY:

        for nurse in parent1:

            if random.random() < 0.5:

                child1[nurse] = parent2[nurse][:]
                child2[nurse] = parent1[nurse][:]

    return child1, child2


# =====================================
# COVERAGE IMPROVEMENT
# =====================================

def improve_coverage(chromosome):

    coverage = list(data["cover"])
    random.shuffle(coverage)

    for day, shift, need, w_under, w_over in coverage:

        working = sum(
            1
            for nurse in chromosome
            if chromosome[nurse][day] == shift
        )

        deficit = need - working

        if deficit <= 0:
            continue

        candidates = []

        for nurse in chromosome:

            if can_work(data, chromosome, nurse, day, shift):

                candidates.append(nurse)

        random.shuffle(candidates)

        candidates.sort(
            key=lambda nurse: sum(
                data["shifts"][s]["length"]
                for s in chromosome[nurse]
                if s != OFF
            )
        )

        for nurse in candidates[:deficit]:

            chromosome[nurse][day] = shift

    return chromosome


# =====================================
# SMART COVERAGE REPAIR
# =====================================

def smart_coverage_repair(
    chromosome,
    max_attempts=REPAIR_ATTEMPTS
):

    best = copy_schedule(chromosome)
    best_score = get_score(best)

    coverage = list(data["cover"])
    random.shuffle(coverage)

    for day, shift, need, w_under, w_over in coverage:

        for _ in range(max_attempts):

            current_working = sum(
                1
                for nurse in best
                if best[nurse][day] == shift
            )

            if current_working >= need:
                break

            candidates = []

            for nurse in best:

                old_shift = best[nurse][day]

                if old_shift == shift:
                    continue

                if day in data["days_off"].get(nurse, []):
                    continue

                if shift not in possible_values(data, nurse, day):
                    continue

                candidate = copy_schedule(best)

                candidate[nurse][day] = shift

                candidate_score = get_score(candidate)

                if candidate_score < best_score:

                    candidates.append(
                        (candidate_score, candidate)
                    )

            if not candidates:
                break

            candidates.sort(
                key=lambda item: item[0]
            )

            best_score, best = candidates[0]

    return best


# =====================================
# MUTATION
# =====================================

def mutation(chromosome):

    # Random gene mutation.
    for nurse in chromosome:

        for day in range(data["days"]):

            if random.random() < MUTATION_PROBABILITY:

                values = possible_values(
                    data,
                    nurse,
                    day
                )

                chromosome[nurse][day] = random.choice(values)

    # Try to improve coverage.
    if random.random() < 0.5:

        chromosome = improve_coverage(chromosome)

    # Apply smart repair occasionally.
    if random.random() < REPAIR_PROBABILITY:

        chromosome = smart_coverage_repair(chromosome)

    return chromosome


# =====================================
# CREATE NEW POPULATION
# =====================================

def create_new_population(
    population,
    scores,
    best
):

    new_population = [
        copy_schedule(best)
    ]

    while len(new_population) < POPULATION_SIZE:

        parent1 = tournament_selection(
            population,
            scores
        )

        parent2 = tournament_selection(
            population,
            scores
        )

        child1, child2 = crossover(
            parent1,
            parent2
        )

        child1 = mutation(child1)
        child2 = mutation(child2)

        new_population.append(child1)

        if len(new_population) < POPULATION_SIZE:

            new_population.append(child2)

    return new_population


# =====================================
# MAIN GENETIC ALGORITHM
# =====================================

def run_genetic_algorithm():

    population = create_population()

    best = None
    best_score = None

    best_feasible = None
    best_feasible_soft = float("inf")

    for generation in range(GENERATIONS):

        scores = [
            get_score(chromosome)
            for chromosome in population
        ]

        # Update best feasible archive.
        for chromosome, score in zip(population, scores):

            hard, soft = score

            if hard == 0 and soft < best_feasible_soft:

                best_feasible = copy_schedule(chromosome)
                best_feasible_soft = soft

        # Find current best solution.
        current_index = min(
            range(len(scores)),
            key=lambda i: scores[i]
        )

        current_best = population[current_index]
        current_score = scores[current_index]

        if best is None or current_score < best_score:

            best = copy_schedule(current_best)
            best_score = current_score

        if generation % 50 == 0:

            print(
                f"Generation: {generation} | "
                f"Hard: {best_score[0]} | "
                f"Soft: {best_score[1]} | "
                f"Best feasible: {best_feasible_soft}"
            )

        # Preserve the best feasible solution.
        elite = (
            best_feasible
            if best_feasible is not None
            else best
        )

        population = create_new_population(
            population,
            scores,
            elite
        )

    if best_feasible is not None:
        return best_feasible

    return best


# =====================================
# COVERAGE REPORT
# =====================================

def print_coverage_report(schedule):

    print("\n========== COVERAGE REPORT ==========")

    total_under = 0
    total_over = 0

    for day, shift, need, w_under, w_over in data["cover"]:

        working = sum(
            1
            for nurse in schedule
            if schedule[nurse][day] == shift
        )

        shortage = max(0, need - working)
        excess = max(0, working - need)

        under_penalty = shortage * w_under
        over_penalty = excess * w_over

        total_under += under_penalty
        total_over += over_penalty

        if shortage > 0 or excess > 0:

            print(
                f"Day {day:2} | Shift {shift} | "
                f"Required: {need} | "
                f"Assigned: {working} | "
                f"Shortage: {shortage} | "
                f"Excess: {excess} | "
                f"Penalty: {under_penalty + over_penalty}"
            )

    print("-------------------------------------")
    print("Total Coverage Under:", total_under)
    print("Total Coverage Over :", total_over)


# =====================================
# FINAL RESULT
# =====================================

if __name__ == "__main__":

    best = run_genetic_algorithm()

    details = evaluate_detailed(best, data)

    print("\n========== FINAL RESULT ==========")

    print_schedule(best)

    print("\nFitness        :", details["fitness"])
    print("Feasible       :", details["feasible"])
    print("Soft penalty   :", details["soft_penalty"])
    print("Hard violations:", details["hard_violations"])

    print("\nSoft Penalty Breakdown:")

    for name, value in details["soft"].items():

        print(f"{name}: {value}")

    print("\nHard Violations Breakdown:")

    for name, value in details["hard"].items():

        print(f"{name}: {value}")

    print_coverage_report(best)
