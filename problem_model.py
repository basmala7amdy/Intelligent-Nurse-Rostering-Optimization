import os
import random

from dataset_parser import parse_instance

OFF = "-"
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "Instance2.txt")


def load_problem(path=DATA_FILE):
    return parse_instance(path)


def employees(data):
    return list(data["staff"])


def allowed_shifts(data, emp):
    result = []
    for shift in data["shifts"]:
        if data["staff"][emp]["max_shifts"][shift] > 0:
            result.append(shift)
    return result


def possible_values(data, emp, day):
    if day in data["days_off"].get(emp, []):
        return [OFF]
    return [OFF] + allowed_shifts(data, emp)


def weekends(data):
    result = []
    for saturday in range(5, data["days"], 7):
        result.append([saturday, saturday + 1])
    return result


def empty_schedule(data):
    schedule = {}
    for emp in employees(data):
        schedule[emp] = [OFF] * data["days"]
    return schedule


def random_schedule(data):
    schedule = {}
    for emp in employees(data):
        schedule[emp] = []
        for day in range(data["days"]):
            schedule[emp].append(random.choice(possible_values(data, emp, day)))
    return schedule


def copy_schedule(schedule):
    return {emp: row[:] for emp, row in schedule.items()}


def print_schedule(schedule):
    names = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]
    days = len(next(iter(schedule.values())))
    print("    " + " ".join(names[d % 7] for d in range(days)))
    for emp, row in schedule.items():
        print(emp.ljust(3), " " + "  ".join(row))
