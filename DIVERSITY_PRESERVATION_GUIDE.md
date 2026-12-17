# Diversity Preservation

The project now reports a diversity diagnostic for every run. It uses normalized
Hamming distance between unique candidate schedules (or algorithm-specific
search states): 0 means identical candidates and values closer to 1 mean more
different assignments. This metric is separate from fitness.

## What is measured
- GA: final population chromosomes.
- SA: distinct accepted states across its restarts.
- ACO: schedules retained in its solution archive.
- PSO: final particle positions.

The Schedule tab displays the diversity score, number of unique solutions, and
number of sampled solutions. Automatic Parameter Tuning also records per-run
diversity and reports the mean diversity for each tested parameter value.

## Interpretation
A higher score indicates broader variation among sampled candidates, but it
does not automatically mean better schedules. Always interpret it together
with feasible-run rate, fitness, and runtime. The implementation measures
diversity; it does not force an adaptive diversity intervention.
