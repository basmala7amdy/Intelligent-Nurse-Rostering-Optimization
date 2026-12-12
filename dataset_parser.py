import json
import os


def read_sections(path):
    sections = {}
    current = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == "" or line.startswith("#"):
                continue
            if line.startswith("SECTION_"):
                current = line
                sections[current] = []
            else:
                sections[current].append(line.split(","))
    return sections


def parse_instance(path):
    sections = read_sections(path)

    for name in ["SECTION_HORIZON", "SECTION_SHIFTS", "SECTION_STAFF", "SECTION_COVER"]:
        if name not in sections:
            raise ValueError("Missing section: " + name)

    data = {}
    data["days"] = int(sections["SECTION_HORIZON"][0][0])

    data["shifts"] = {}
    for parts in sections["SECTION_SHIFTS"]:
        shift = parts[0]
        length = int(parts[1])
        cannot_follow = []
        if len(parts) > 2 and parts[2] != "":
            cannot_follow = parts[2].split("|")
        data["shifts"][shift] = {"length": length, "cannot_follow": cannot_follow}

    data["staff"] = {}
    for parts in sections["SECTION_STAFF"]:
        max_shifts = {}
        for item in parts[1].split("|"):
            shift, value = item.split("=")
            max_shifts[shift] = int(value)
        data["staff"][parts[0]] = {
            "max_shifts": max_shifts,
            "max_minutes": int(parts[2]),
            "min_minutes": int(parts[3]),
            "max_consecutive": int(parts[4]),
            "min_consecutive": int(parts[5]),
            "min_days_off": int(parts[6]),
            "max_weekends": int(parts[7]),
        }

    data["days_off"] = {}
    for parts in sections.get("SECTION_DAYS_OFF", []):
        data["days_off"][parts[0]] = [int(d) for d in parts[1:]]

    data["on_requests"] = []
    for emp, day, shift, weight in sections.get("SECTION_SHIFT_ON_REQUESTS", []):
        data["on_requests"].append((emp, int(day), shift, int(weight)))

    data["off_requests"] = []
    for emp, day, shift, weight in sections.get("SECTION_SHIFT_OFF_REQUESTS", []):
        data["off_requests"].append((emp, int(day), shift, int(weight)))

    data["cover"] = []
    for day, shift, need, w_under, w_over in sections["SECTION_COVER"]:
        data["cover"].append((int(day), shift, int(need), int(w_under), int(w_over)))

    return data


if __name__ == "__main__":
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    data = parse_instance(os.path.join(folder, "Instance2.txt"))
    with open(os.path.join(folder, "processed_data.json"), "w") as f:
        json.dump(data, f, indent=2)
    print("Days:", data["days"])
    print("Shifts:", list(data["shifts"]))
    print("Employees:", list(data["staff"]))
    print("Saved data/processed_data.json")
