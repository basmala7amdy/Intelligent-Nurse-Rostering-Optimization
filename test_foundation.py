from dataset_parser import parse_instance
from problem_model import load_problem, empty_schedule, copy_schedule, DATA_FILE
from fitness_function import evaluate, evaluate_detailed, HARD_PENALTY
from baseline import run_algorithm as run_baseline

data = load_problem()

BEST_KNOWN = {
    "A": "ELL--LLLLL----",
    "B": "--EEE--EEE--EL",
    "C": "L--EEEE--EEE--",
    "D": "EEEEE---EEE--E",
    "E": "--LLLLL--LLL--",
    "F": "L--LLLL--EEL--",
    "G": "EEEEL--LL---EE",
    "H": "EEL--EEEEL----",
    "I": "-ELLL--EL--EEL",
    "J": "LLLL-----LLLLL",
    "K": "--L-----L---LL",
    "L": "L---------L-LL",
    "M": "-L-E-LL-------",
    "N": "--------E-E-EE",
}


def best_known():
    return {emp: list(row) for emp, row in BEST_KNOWN.items()}


def test_parser():
    d = parse_instance(DATA_FILE)
    assert d["days"] == 14
    assert list(d["shifts"]) == ["E", "L"]
    assert d["shifts"]["L"]["cannot_follow"] == ["E"]
    assert len(d["staff"]) == 14
    assert d["staff"]["D"]["max_shifts"] == {"E": 14, "L": 0}
    assert d["days_off"]["A"] == [3]
    assert len(d["on_requests"]) == 50
    assert len(d["off_requests"]) == 12
    assert len(d["cover"]) == 28


def test_best_known_is_828():
    result = evaluate_detailed(best_known(), data)
    assert result["feasible"]
    assert result["fitness"] == 828


def test_nobody_works():
    result = evaluate_detailed(empty_schedule(data), data)
    total_needed = sum(need for day, shift, need, u, o in data["cover"])
    assert result["soft"]["cover_under"] == 100 * total_needed
    assert not result["feasible"]


def test_day_off():
    s = best_known()
    s["A"][3] = "E"
    assert evaluate_detailed(s, data)["hard"]["days_off"] == 1


def test_late_then_early():
    s = best_known()
    s["J"][3] = "E"
    assert evaluate_detailed(s, data)["hard"]["shift_rotation"] == 1


def test_shift_not_allowed():
    s = best_known()
    s["D"][0] = "L"
    assert evaluate_detailed(s, data)["hard"]["max_shifts"] == 1


def test_one_extra_person():
    s = best_known()
    before = evaluate_detailed(s, data)["soft"]
    s["N"][1] = "E"
    after = evaluate_detailed(s, data)["soft"]
    assert after["cover_over"] == before["cover_over"] + 1
    assert after["on_requests"] == before["on_requests"] - 2


def test_single_day_at_edges():
    s = empty_schedule(data)
    s["A"][0] = "E"
    s["A"][13] = "E"
    assert evaluate_detailed(s, data)["hard"]["min_consecutive"] == 0
    s["A"][7] = "E"
    assert evaluate_detailed(s, data)["hard"]["min_consecutive"] == 1


def test_two_weekends():
    s = best_known()
    s["A"][12] = "L"
    assert evaluate_detailed(s, data)["hard"]["max_weekends"] == 1


def test_hard_is_expensive():
    s = best_known()
    s["A"][3] = "L"
    assert evaluate(s, data) >= HARD_PENALTY


def test_copy_is_separate():
    s = best_known()
    c = copy_schedule(s)
    c["A"][0] = "-"
    assert s["A"][0] == "E"


def test_baseline():
    result = run_baseline(data)
    assert result["best_fitness"] == evaluate(result["best_schedule"], data)
    assert result["best_fitness"] >= 828


if __name__ == "__main__":
    tests = [test_parser, test_best_known_is_828, test_nobody_works, test_day_off,
             test_late_then_early, test_shift_not_allowed, test_one_extra_person,
             test_single_day_at_edges, test_two_weekends, test_hard_is_expensive,
             test_copy_is_separate, test_baseline]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print()
    print("All", len(tests), "tests passed.")
