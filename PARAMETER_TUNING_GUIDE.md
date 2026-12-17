# Automatic Parameter Tuning

The Streamlit application now includes a **Parameter Tuning** tab.

## How to use it

1. Start the app with `streamlit run app.py`.
2. Open the **Parameter Tuning** tab.
3. Select GA, SA, ACO, or PSO.
4. Select one parameter and at least two candidate values.
5. Choose the number of runs per candidate and a starting seed.
6. Press **Run Automatic Tuning** and wait for all experiments to finish.
7. Review the result table and the recommended value.

## Experimental method

This implementation uses one-parameter-at-a-time tuning. It changes one selected
parameter while keeping the other algorithm settings at the project's recorded
defaults. Every candidate uses the same seed sequence, which makes the comparison
more controlled.

The recommendation is selected using this priority:

1. Highest feasible-run rate.
2. Lowest mean fitness.
3. Lowest mean runtime if the first two are tied.

Lower fitness is better. A feasible schedule has zero hard violations.

## Output files

- `tuning_results.csv`: one summary row per tested candidate.
- `tuning_runs.csv`: every individual run, including its seed and metrics.
- The original `runs.csv` and `summary.csv` benchmark files are not modified.

The selected value is a recommendation among the tested candidates, not proof of
a global optimum. For the final project comparison, rerun the chosen settings
with the same number of seeds and computational budget for every algorithm.

## Notes

- Tuning can take time, especially for high iteration counts or large populations.
- Start with 3 runs per candidate for exploration; use more runs to confirm the
  selected setting.
- Tune one parameter at a time. Interactions between parameters may require a
  later combined experiment.
- The candidate values shown in the UI are proposed test values, not measured
  results.
