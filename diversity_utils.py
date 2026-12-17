"""Utilities for measuring solution diversity with normalized Hamming distance."""
from itertools import combinations


def diversity_summary(solutions):
    """Return unique solution count and mean pairwise normalized Hamming distance.

    A value of 0 means identical solutions; 1 means every compared position differs.
    Solutions may be flat tuples/lists or nested employee schedules.
    """
    flattened = []
    for solution in solutions:
        if isinstance(solution, dict):
            values = []
            for employee in sorted(solution):
                row = solution[employee]
                values.extend(row if isinstance(row, (list, tuple)) else [row])
        else:
            values = []
            for item in solution:
                values.extend(item if isinstance(item, (list, tuple)) else [item])
        flattened.append(tuple(values))

    if not flattened:
        return {"diversity_score": 0.0, "unique_solutions": 0, "diversity_samples": 0}

    unique = list(dict.fromkeys(flattened))
    distances = []
    for left, right in combinations(unique, 2):
        length = min(len(left), len(right))
        if not length:
            distances.append(0.0)
        else:
            differences = sum(a != b for a, b in zip(left[:length], right[:length]))
            differences += abs(len(left) - len(right))
            distances.append(differences / max(len(left), len(right)))

    return {
        "diversity_score": sum(distances) / len(distances) if distances else 0.0,
        "unique_solutions": len(unique),
        "diversity_samples": len(flattened),
    }
