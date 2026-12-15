import math
import random
import time

from baseline import greedy_schedule
from fitness_function import evaluate
from problem_model import OFF, copy_schedule, possible_values


DEFAULT_PARAMETERS = {
    "initial_temperature": 15000.0,
    "cooling_rate": 0.9997,
    "iterations": 80000,
    "min_temperature": 0.01,
    "max_iterations_without_improvement": 25000,
    "restarts": 2,
    "initial_perturbations": 0,
}


# STEP 0: Count assigned shifts for each day
def _all_coverage_counts(schedule, data):
    counts = [dict() for _ in range(data["days"])]
    for row in schedule.values():
        for day, shift in enumerate(row):
            if shift != OFF:
                counts[day][shift] = counts[day].get(shift, 0) + 1
    return counts


def _coverage_deficits(schedule, data):
    deficits = []
    counts = _all_coverage_counts(schedule, data)
    for day, shift, need, _under_weight, _over_weight in data["cover"]:
        actual = counts[day].get(shift, 0)
        missing = need - actual
        if missing > 0:
            deficits.extend([(day, shift)] * missing)
    return deficits


def _coverage_surplus(schedule, data):
    surplus = []
    counts = _all_coverage_counts(schedule, data)
    for day, shift, need, _under_weight, _over_weight in data["cover"]:
        actual = counts[day].get(shift, 0)
        extra = actual - need
        if extra > 0:
            surplus.extend([(day, shift)] * extra)
    return surplus


def generate_neighbor(schedule, problem_data, rng=None):
    """Create a nearby schedule using one of the available moves."""
    rng = rng or random.Random()
    neighbor = copy_schedule(schedule)
    employees = list(neighbor)
    days = problem_data["days"]
    if not employees:
        return neighbor

    move = rng.random()

    # STEP 1: Move a shift to another available day
    if move < 0.28:
        emp = rng.choice(employees)
        source_days = [d for d, value in enumerate(neighbor[emp]) if value != OFF]
        target_days = [
            d for d, value in enumerate(neighbor[emp])
            if value == OFF and d not in problem_data["days_off"].get(emp, [])
        ]
        if source_days and target_days:
            source = rng.choice(source_days)
            target = rng.choice(target_days)
            shift = neighbor[emp][source]
            if shift in possible_values(problem_data, emp, target):
                neighbor[emp][source] = OFF
                neighbor[emp][target] = shift
                return neighbor

    # STEP 2: Swap two employees on the same day
    if move < 0.52 and len(employees) > 1:
        day = rng.randrange(days)
        emp1, emp2 = rng.sample(employees, 2)
        value1, value2 = neighbor[emp1][day], neighbor[emp2][day]
        if (value2 in possible_values(problem_data, emp1, day)
                and value1 in possible_values(problem_data, emp2, day)
                and value1 != value2):
            neighbor[emp1][day], neighbor[emp2][day] = value2, value1
            return neighbor

    # STEP 3: Change one employee's assignment
    if move < 0.72:
        emp = rng.choice(employees)
        day = rng.randrange(days)
        choices = [
            value for value in possible_values(problem_data, emp, day)
            if value != neighbor[emp][day]
        ]
        if choices:
            neighbor[emp][day] = rng.choice(choices)
        return neighbor

    # STEP 4: Exchange assignments across two days
    if len(employees) > 1 and days > 1:
        emp1, emp2 = rng.sample(employees, 2)
        day1, day2 = rng.sample(range(days), 2)
        value11, value21 = neighbor[emp1][day1], neighbor[emp2][day1]
        value12, value22 = neighbor[emp1][day2], neighbor[emp2][day2]

        valid = (
            value21 in possible_values(problem_data, emp1, day1)
            and value11 in possible_values(problem_data, emp2, day1)
            and value22 in possible_values(problem_data, emp1, day2)
            and value12 in possible_values(problem_data, emp2, day2)
        )
        if valid:
            neighbor[emp1][day1], neighbor[emp2][day1] = value21, value11
            neighbor[emp1][day2], neighbor[emp2][day2] = value22, value12

    return neighbor

# STEP 4: Decide whether to accept a candidate schedule
def acceptance_probability(current_fitness, candidate_fitness, temperature):
    delta = candidate_fitness - current_fitness
    if delta <= 0:
        return 1.0
    if temperature <= 0:
        return 0.0
    exponent = -delta / temperature
    if exponent < -745:
        return 0.0
    return math.exp(exponent)


def _perturb(schedule, data, rng, count):
    result = copy_schedule(schedule)
    for _ in range(max(0, count)):
        result = generate_neighbor(result, data, rng)
    return result


# STEP 5: Run one Simulated Annealing search
def _single_run(problem_data, evaluator, settings, rng, start_schedule=None):
    temperature = float(settings["initial_temperature"])
    cooling_rate = float(settings["cooling_rate"])
    max_iterations = int(settings["iterations"])
    min_temperature = float(settings["min_temperature"])
    max_no_improvement = int(settings["max_iterations_without_improvement"])

    current = (copy_schedule(start_schedule) if start_schedule is not None
               else greedy_schedule(problem_data))
    current_fitness = evaluator(current, problem_data)
    initial_fitness = current_fitness
    best = copy_schedule(current)
    best_fitness = current_fitness
    history = [best_fitness]
    no_improvement = 0
    completed = 0

    for iteration in range(max_iterations):
        if temperature < min_temperature:
            break
        if max_no_improvement > 0 and no_improvement >= max_no_improvement:
            break

        candidate = generate_neighbor(current, problem_data, rng)
        candidate_fitness = evaluator(candidate, problem_data)

        probability = acceptance_probability(
            current_fitness, candidate_fitness, temperature
        )
        if probability >= 1.0 or rng.random() < probability:
            current = candidate
            current_fitness = candidate_fitness

        if current_fitness < best_fitness:
            best = copy_schedule(current)
            best_fitness = current_fitness
            no_improvement = 0
        else:
            no_improvement += 1

        # STEP 5: Save progress and cool down
        if (iteration + 1) % 100 == 0:
            history.append(best_fitness)
        temperature *= cooling_rate
        completed = iteration + 1

    if not history or history[-1] != best_fitness:
        history.append(best_fitness)

    return {
        "best_schedule": best,
        "best_fitness": best_fitness,
        "initial_fitness": initial_fitness,
        "iterations": completed,
        "history": history,
    }


# STEP 6: Run all restarts and return the best result
def run_algorithm(problem_data, fitness_function=None, parameters=None,
                  random_seed=None):
    """Run Simulated Annealing and return the project's standard result."""
    start_time = time.time()
    rng = random.Random(random_seed)
    settings = DEFAULT_PARAMETERS.copy()
    if parameters:
        settings.update(parameters)

    if float(settings["initial_temperature"]) <= 0:
        raise ValueError("initial_temperature must be greater than zero")
    if not 0 < float(settings["cooling_rate"]) < 1:
        raise ValueError("cooling_rate must be between 0 and 1")
    if int(settings["iterations"]) < 1:
        raise ValueError("iterations must be at least 1")
    if int(settings["restarts"]) < 1:
        raise ValueError("restarts must be at least 1")

    evaluator = fitness_function or evaluate
    best_result = None
    total_iterations = 0
    all_history = []

    for restart in range(int(settings["restarts"])):
        # STEP 6: Start a new search from a greedy schedule
        start_schedule = greedy_schedule(problem_data)
        if restart > 0:
            start_schedule = _perturb(
                start_schedule, problem_data, rng,
                int(settings["initial_perturbations"] or 8 * restart),
            )

        result = _single_run(problem_data, evaluator, settings, rng, start_schedule)
        total_iterations += result["iterations"]
        all_history.extend(result["history"])
        if best_result is None or result["best_fitness"] < best_result["best_fitness"]:
            best_result = result

    return {
        "algorithm_name": "Simulated Annealing (SA)",
        "best_schedule": best_result["best_schedule"],
        "best_fitness": best_result["best_fitness"],
        "runtime_seconds": time.time() - start_time,
        "history": all_history,
        "initial_fitness": best_result["initial_fitness"],
        "iterations": total_iterations,
        "parameters": settings.copy(),
    }


if __name__ == "__main__":
    from problem_model import load_problem, print_schedule
    from fitness_function import evaluate_detailed

    data = load_problem()
    result = run_algorithm(data, random_seed=99)
    print("Algorithm:", result["algorithm_name"])
    print("Initial fitness:", result["initial_fitness"])
    print("Best fitness:", result["best_fitness"])
    print("Runtime:", round(result["runtime_seconds"], 3), "seconds")
    print("Iterations:", result["iterations"])
    print("Details:", evaluate_detailed(result["best_schedule"], data))
    print_schedule(result["best_schedule"])
