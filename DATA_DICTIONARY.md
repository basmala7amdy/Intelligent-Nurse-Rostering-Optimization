# Data Dictionary – Instance 2 (Member 1)

**Source:** Nurse Rostering Problem benchmark, Instance 2
https://www.schedulingbenchmarks.org/nrp/data/Instance2.txt
The original file is kept unchanged in `data/Instance2.txt`.

**Size:** 14 days (2 weeks, starting Monday) · 14 employees (A–N) · 2 shift types (E, L)
**Best known solution:** 828 (proven optimal). Lower is better.

## File sections

| Section | Line example | Meaning |
|---|---|---|
| SECTION_HORIZON | `14` | Number of days. Day 0 is a Monday, so days 5,6 and 12,13 are weekends. |
| SECTION_SHIFTS | `L,480,E` | Shift ID, length in minutes, shifts that may **not** be worked the next day. Here: after L you cannot work E. |
| SECTION_STAFF | `A,E=14\|L=14,4320,3360,5,2,2,1` | Employee ID, max shifts of each type, max total minutes, min total minutes, max consecutive working days, min consecutive working days, min consecutive days off, max weekends worked. |
| SECTION_DAYS_OFF | `A,3` | Employee A must not work on day 3. |
| SECTION_SHIFT_ON_REQUESTS | `A,5,L,1` | A would like shift L on day 5; penalty 1 if not given. |
| SECTION_SHIFT_OFF_REQUESTS | `G,3,E,2` | G would like **not** to work E on day 3; penalty 2 if given. |
| SECTION_COVER | `0,E,4,100,1` | Day 0, shift E needs 4 people. Penalty 100 per missing person, 1 per extra person. |

## Employee groups in Instance 2

| Employees | Allowed shifts | Minutes (min–max) | Shifts (min–max) | Min consecutive work / off |
|---|---|---|---|---|
| A, B, C, F, G, H, I, J | E and L | 3360–4320 | 7–9 | 2 / 2 |
| D | E only | 3360–4320 | 7–9 | 2 / 2 |
| E | L only | 3360–4320 | 7–9 | 2 / 2 |
| K, L | L only | 1200–2160 | 3–4 | 1 / 1 |
| M, N | E and L | 1200–2160 | 3–4 | 1 / 1 |

All employees: max 5 consecutive working days, max 1 weekend.

## Schedule representation

A schedule is a dictionary: employee name -> list of 14 values.
`"-"` = off, `"E"` = early shift, `"L"` = late shift.

```python
schedule["A"] = ["E", "E", "-", "-", "L", "L", "L", "-", "-", "E", "E", "-", "-", "-"]
schedule["A"][3]   # what A does on day 3
```

## Constraints

**Hard** (must hold; each unit of violation costs 10,000 in our fitness):
one shift per day (built into the representation) · L cannot be followed by E · max shifts per type · max minutes · min minutes · max consecutive working days · min consecutive working days · min consecutive days off · max weekends · fixed days off.

Benchmark rule: runs of work or rest that touch the first or last day are not counted as "too short".

**Soft** (official objective): unmet shift-on requests, violated shift-off requests, under/over cover.

## Fitness

`fitness = soft_penalty + 10,000 × hard_violations`. Lower is better.
A schedule is feasible when `hard_violations = 0`; then fitness equals the benchmark objective.
Verified: the best known schedule in `test_foundation.py` scores exactly 828.

## How the other members use it

```python
from problem_model import load_problem, random_schedule, possible_values, copy_schedule, print_schedule
from fitness_function import evaluate, evaluate_detailed

data = load_problem()
schedule = random_schedule(data)
print(evaluate(schedule, data))
print_schedule(schedule)
possible_values(data, "A", 3)
```
