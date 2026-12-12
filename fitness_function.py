import math

from problem_model import OFF, weekends

HARD_PENALTY = 10000


def soft_breakdown(schedule, data):
    on_requests = 0
    for emp, day, shift, weight in data["on_requests"]:
        if schedule[emp][day] != shift:
            on_requests += weight

    off_requests = 0
    for emp, day, shift, weight in data["off_requests"]:
        if schedule[emp][day] == shift:
            off_requests += weight

    under = 0
    over = 0
    for day, shift, need, w_under, w_over in data["cover"]:
        working = 0
        for emp in schedule:
            if schedule[emp][day] == shift:
                working += 1
        if working < need:
            under += (need - working) * w_under
        if working > need:
            over += (working - need) * w_over

    return {
        "on_requests": on_requests,
        "off_requests": off_requests,
        "cover_under": under,
        "cover_over": over,
    }


def blocks(row, working):
    result = []
    start = None
    for day in range(len(row) + 1):
        inside = day < len(row) and (row[day] != OFF) == working
        if inside and start is None:
            start = day
        if not inside and start is not None:
            result.append((start, day - start))
            start = None
    return result


def hard_breakdown(schedule, data):
    days = data["days"]
    shortest_shift = min(s["length"] for s in data["shifts"].values())
    v = {
        "shift_rotation": 0,
        "max_shifts": 0,
        "max_minutes": 0,
        "min_minutes": 0,
        "max_consecutive": 0,
        "min_consecutive": 0,
        "min_days_off": 0,
        "max_weekends": 0,
        "days_off": 0,
    }

    for emp, row in schedule.items():
        rules = data["staff"][emp]

        for day in range(days - 1):
            today = row[day]
            tomorrow = row[day + 1]
            if today != OFF and tomorrow in data["shifts"][today]["cannot_follow"]:
                v["shift_rotation"] += 1

        for shift in data["shifts"]:
            count = row.count(shift)
            if count > rules["max_shifts"][shift]:
                v["max_shifts"] += count - rules["max_shifts"][shift]

        minutes = 0
        for shift in row:
            if shift != OFF:
                minutes += data["shifts"][shift]["length"]
        if minutes > rules["max_minutes"]:
            v["max_minutes"] += math.ceil((minutes - rules["max_minutes"]) / shortest_shift)
        if minutes < rules["min_minutes"]:
            v["min_minutes"] += math.ceil((rules["min_minutes"] - minutes) / shortest_shift)

        for start, length in blocks(row, working=True):
            if length > rules["max_consecutive"]:
                v["max_consecutive"] += length - rules["max_consecutive"]
            at_edge = start == 0 or start + length == days
            if not at_edge and length < rules["min_consecutive"]:
                v["min_consecutive"] += rules["min_consecutive"] - length

        for start, length in blocks(row, working=False):
            at_edge = start == 0 or start + length == days
            if not at_edge and length < rules["min_days_off"]:
                v["min_days_off"] += rules["min_days_off"] - length

        worked_weekends = 0
        for weekend in weekends(data):
            if any(row[day] != OFF for day in weekend if day < days):
                worked_weekends += 1
        if worked_weekends > rules["max_weekends"]:
            v["max_weekends"] += worked_weekends - rules["max_weekends"]

        for day in data["days_off"].get(emp, []):
            if row[day] != OFF:
                v["days_off"] += 1

    return v


def evaluate(schedule, data):
    soft = sum(soft_breakdown(schedule, data).values())
    hard = sum(hard_breakdown(schedule, data).values())
    return soft + HARD_PENALTY * hard


def evaluate_detailed(schedule, data):
    soft = soft_breakdown(schedule, data)
    hard = hard_breakdown(schedule, data)
    return {
        "fitness": sum(soft.values()) + HARD_PENALTY * sum(hard.values()),
        "feasible": sum(hard.values()) == 0,
        "soft_penalty": sum(soft.values()),
        "hard_violations": sum(hard.values()),
        "soft": soft,
        "hard": hard,
    }
