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
    """Create a focused or general small change to a schedule.

    Moves are intentionally allowed to temporarily violate non-fixed rules;
    the shared evaluator penalizes these and SA decides whether to accept them.
    Fixed days off and employee shift qualifications are respected.
    """
    rng = rng or random.Random()
    neighbor = copy_schedule(schedule)
    employees = list(neighbor)
    if not employees:
        return neighbor

    move = rng.random()

    # 1) Fill a currently understaffed shift. This directly targets the largest
    # soft penalty in Instance 2 (under-coverage).
    if move < 0.10:
        deficits = _coverage_deficits(neighbor, problem_data)
        if deficits:
            day, shift = rng.choice(deficits)
            candidates = [emp for emp in employees
                          if neighbor[emp][day] == OFF
                          and shift in possible_values(problem_data, emp, day)]
            if candidates:
                emp = rng.choice(candidates)
                neighbor[emp][day] = shift
                return neighbor

    # 2) Remove an assignment from an over-covered shift.
    elif move < 0.12:
        surplus = _coverage_surplus(neighbor, problem_data)
        if surplus:
            day, shift = rng.choice(surplus)
            candidates = [emp for emp in employees if neighbor[emp][day] == shift]
            if candidates:
                emp = rng.choice(candidates)
                neighbor[emp][day] = OFF
                return neighbor

    # 3) Swap two employees on the same day. Coverage is preserved, while
    # assignments can move to employees with more suitable individual rules.
    elif move < 0.32 and len(employees) > 1:
        day = rng.randrange(problem_data["days"])
        emp1, emp2 = rng.sample(employees, 2)
        value1, value2 = neighbor[emp1][day], neighbor[emp2][day]
        if (value2 in possible_values(problem_data, emp1, day)
                and value1 in possible_values(problem_data, emp2, day)
                and value1 != value2):
            neighbor[emp1][day], neighbor[emp2][day] = value2, value1
            return neighbor

    # 4) General assignment change, including turning a shift into a day off.
    emp = rng.choice(employees)
    day = rng.randrange(problem_data["days"])
    choices = [v for v in possible_values(problem_data, emp, day)
               if v != neighbor[emp][day]]
    if choices:
        neighbor[emp][day] = rng.choice(choices)
    return neighbor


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

        # Keep history compact enough for the integration layer/UI.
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


def run_algorithm(problem_data, fitness_function=None, parameters=None,
                  random_seed=None):
    """Run SA and return the common project result format.

    Compatible with: run_algorithm(problem_data, fitness_function,
                                    parameters, random_seed=None)
    """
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
        # Each restart starts from the shared greedy baseline. Later restarts
        # also receive a small random perturbation to explore another region.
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
    result = run_algorithm(data, random_seed=42)
    print("Algorithm:", result["algorithm_name"])
    print("Initial fitness:", result["initial_fitness"])
    print("Best fitness:", result["best_fitness"])
    print("Runtime:", round(result["runtime_seconds"], 3), "seconds")
    print("Iterations:", result["iterations"])
    print("Details:", evaluate_detailed(result["best_schedule"], data))
    print_schedule(result["best_schedule"])
