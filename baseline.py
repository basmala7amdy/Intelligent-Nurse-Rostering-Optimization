import time

from problem_model import OFF, load_problem, empty_schedule, weekends, print_schedule
from fitness_function import evaluate, evaluate_detailed


def minutes_worked(data, row):
    total = 0
    for shift in row:
        if shift != OFF:
            total += data["shifts"][shift]["length"]
    return total


def days_in_a_row_if_added(row, day):
    count = 1
    d = day - 1
    while d >= 0 and row[d] != OFF:
        count += 1
        d -= 1
    d = day + 1
    while d < len(row) and row[d] != OFF:
        count += 1
        d += 1
    return count


def can_work(data, schedule, emp, day, shift):
    row = schedule[emp]
    rules = data["staff"][emp]

    if row[day] != OFF:
        return False
    if day in data["days_off"].get(emp, []):
        return False
    if row.count(shift) >= rules["max_shifts"][shift]:
        return False
    if minutes_worked(data, row) + data["shifts"][shift]["length"] > rules["max_minutes"]:
        return False
    if day > 0 and row[day - 1] != OFF and shift in data["shifts"][row[day - 1]]["cannot_follow"]:
        return False
    if days_in_a_row_if_added(row, day) > rules["max_consecutive"]:
        return False

    for weekend in weekends(data):
        if day in weekend:
            already_this_weekend = any(row[d] != OFF for d in weekend)
            worked = sum(1 for w in weekends(data) if any(row[d] != OFF for d in w))
            if not already_this_weekend and worked >= rules["max_weekends"]:
                return False
    return True


def greedy_schedule(data):
    schedule = empty_schedule(data)
    requested = [(emp, day, shift) for emp, day, shift, weight in data["on_requests"]]

    for day, shift, need, w_under, w_over in data["cover"]:
        for i in range(need):
            candidates = []
            for emp in schedule:
                if can_work(data, schedule, emp, day, shift):
                    candidates.append(emp)
            if not candidates:
                break

            def priority(emp):
                asked = (emp, day, shift) in requested
                return (not asked, minutes_worked(data, schedule[emp]))

            candidates.sort(key=priority)
            schedule[candidates[0]][day] = shift

    return schedule


def run_algorithm(problem_data, fitness_function=None, parameters=None, random_seed=None):
    start = time.time()
    schedule = greedy_schedule(problem_data)
    fitness = evaluate(schedule, problem_data)
    return {
        "algorithm_name": "Baseline (Greedy)",
        "best_schedule": schedule,
        "best_fitness": fitness,
        "runtime_seconds": time.time() - start,
        "history": [fitness],
    }


if __name__ == "__main__":
    data = load_problem()
    result = run_algorithm(data)
    print_schedule(result["best_schedule"])
    print()
    details = evaluate_detailed(result["best_schedule"], data)
    for key, value in details.items():
        print(key, ":", value)
