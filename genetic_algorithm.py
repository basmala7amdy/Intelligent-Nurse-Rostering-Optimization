import random

from problem_model import load_problem, random_schedule, possible_values, copy_schedule, print_schedule
from fitness_function import evaluate, evaluate_detailed
from baseline import greedy_schedule


# ==============================
# LOAD THE PROBLEM
# ==============================

data = load_problem()


# ==============================
# GA PARAMETERS
# ==============================

POPULATION_SIZE = 100
GENERATIONS = 500

CROSSOVER_PROBABILITY = 0.9
MUTATION_PROBABILITY = 0.01


# ==============================
# CREATE ONE CHROMOSOME
# ==============================

def create_chromosome():

    return random_schedule(data)


# ==============================
# CREATE INITIAL POPULATION
# ==============================

def create_population():

    population = []

    for _ in range(POPULATION_SIZE // 5):

        population.append(greedy_schedule(data))

    while len(population) < POPULATION_SIZE:

        population.append(create_chromosome())

    return population


# ==============================
# FITNESS FUNCTION
# ==============================

def fitness(chromosome):

    return evaluate(chromosome, data)


# ==============================
# ROULETTE-WHEEL SELECTION
# ==============================

def roulette_wheel_selection(population, fitness_values):

    worst = max(fitness_values)

    weights = []

    for value in fitness_values:

        weights.append(worst - value + 1)

    selected = random.choices(
        population,
        weights=weights,
        k=2
    )

    return selected


# ==============================
# ONE-POINT CROSSOVER (by day)
# ==============================

def crossover(parent1, parent2):

    if random.random() < CROSSOVER_PROBABILITY:

        point = random.randint(1, data["days"] - 1)

        child1 = {}
        child2 = {}

        for nurse in parent1:

            child1[nurse] = parent1[nurse][:point] + parent2[nurse][point:]
            child2[nurse] = parent2[nurse][:point] + parent1[nurse][point:]

        return child1, child2

    else:

        return copy_schedule(parent1), copy_schedule(parent2)


# ==============================
# MUTATION
# ==============================

def mutation(chromosome):

    for nurse in chromosome:

        for day in range(data["days"]):

            if random.random() < MUTATION_PROBABILITY:

                chromosome[nurse][day] = random.choice(
                    possible_values(data, nurse, day)
                )

    return chromosome


# ==============================
# CREATE NEW POPULATION
# ==============================

def create_new_population(population, fitness_values, best):

    # Elitism: keep the best roster
    new_population = [copy_schedule(best)]

    while len(new_population) < POPULATION_SIZE:

        # Selection
        parents = roulette_wheel_selection(population, fitness_values)

        parent1 = parents[0]
        parent2 = parents[1]

        # Crossover
        child1, child2 = crossover(parent1, parent2)

        # Mutation
        child1 = mutation(child1)
        child2 = mutation(child2)

        # Add children
        new_population.append(child1)

        if len(new_population) < POPULATION_SIZE:

            new_population.append(child2)

    return new_population


# ==============================
# FIND BEST CHROMOSOME
# ==============================

def get_best_chromosome(population, fitness_values):

    best_index = fitness_values.index(min(fitness_values))

    return population[best_index]


# ==============================
# MAIN GENETIC ALGORITHM
# ==============================

population = create_population()

best = None
best_fitness = float("inf")

for generation in range(GENERATIONS):

    fitness_values = [fitness(c) for c in population]

    current_best = get_best_chromosome(population, fitness_values)

    if min(fitness_values) < best_fitness:

        best = copy_schedule(current_best)
        best_fitness = min(fitness_values)

    if generation % 50 == 0:

        print("Generation:", generation, "| Best fitness:", best_fitness)

    population = create_new_population(population, fitness_values, best)


# ==============================
# FINAL RESULT
# ==============================

print("\nFinal Result")

print_schedule(best)

details = evaluate_detailed(best, data)

print("\nFitness        :", details["fitness"])
print("Feasible       :", details["feasible"])
print("Soft penalty   :", details["soft_penalty"])
print("Hard violations:", details["hard_violations"])