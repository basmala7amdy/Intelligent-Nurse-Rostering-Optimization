from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import integration
from experiment_runner import (
    DEFAULT_PARAMETERS, TARGET_RUNS,
    read_runs, checked_runs, summarize_runs, missing_seeds
)
from problem_model import load_problem
from parameter_tuning import (
    TUNING_CANDIDATES, run_parameter_tuning, append_tuning_results,
    append_tuning_runs
)

RUNS_FILE = Path(__file__).resolve().parent / "runs.csv"
BEST_KNOWN = 828

NAMES = {
    "PSO": "Particle Swarm",
    "ACO": "Ant Colony",
    "SA": "Simulated Annealing",
    "GA": "Genetic Algorithm",
    "Baseline": "Greedy Baseline"
}

COLORS = {
    "PSO": "#14b8a6",
    "ACO": "#8b5cf6",
    "SA": "#f59e0b",
    "GA": "#ec4899",
    "Baseline": "#94a3b8"
}

PARAMETERS = {
    "PSO": [
        ("swarm_size", "Swarm size", 20),
        ("iterations", "Iterations", 500),
        ("inertia", "Inertia", 0.3),
        ("c1", "Personal pull (c1)", 0.8),
        ("c2", "Global pull (c2)", 0.2)
    ],
    "ACO": [
        ("n_ants", "Number of ants", 20),
        ("iterations", "Iterations", 400),
        ("rho", "Evaporation rate", 0.15)
    ],
    "SA": [
        ("initial_temperature", "Initial temperature", DEFAULT_PARAMETERS["SA"]["initial_temperature"]),
        ("cooling_rate", "Cooling rate", DEFAULT_PARAMETERS["SA"]["cooling_rate"]),
        ("iterations", "Iterations", DEFAULT_PARAMETERS["SA"]["iterations"])
    ],
    "GA": [
        ("population_size", "Population size", DEFAULT_PARAMETERS["GA"]["population_size"]),
        ("generations", "Generations", DEFAULT_PARAMETERS["GA"]["generations"]),
        ("mutation_probability", "Mutation probability", DEFAULT_PARAMETERS["GA"]["mutation_probability"])
    ],
    "Baseline": []
}

STYLE = """<style>
.block-container{padding-top:2.5rem;max-width:1250px}
.hero{background:linear-gradient(120deg,#0f766e,#2563eb 55%,#7c3aed);border-radius:22px;padding:30px 34px;color:#fff;margin-bottom:18px;box-shadow:0 14px 34px rgba(37,99,235,.28)}
.hero h1{color:#fff;margin:0;padding:0;font-size:2.3rem}
.hero p{margin:6px 0 0;opacity:.9}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:8px 0 18px}
.card{background:rgba(128,128,128,.10);border:1px solid rgba(128,128,128,.22);border-radius:16px;padding:16px 18px}
.card small{display:block;opacity:.65;text-transform:uppercase;letter-spacing:.06em;font-size:.72rem}
.card b{display:block;font-size:1.9rem;line-height:1.3}
.card span{font-size:.8rem;opacity:.7}
.badge{display:inline-block;border-radius:999px;padding:6px 16px;font-weight:600;margin-bottom:12px}
.ok{background:rgba(16,185,129,.18);color:#10b981}
.bad{background:rgba(239,68,68,.18);color:#ef4444}
.wrap{overflow-x:auto;margin-bottom:8px}
table.roster{border-collapse:separate;border-spacing:4px;width:100%;text-align:center;font-size:.85rem}
.roster th,.roster td{border:none;padding:7px 4px;min-width:36px;border-radius:8px}
.roster .E{background:#fbbf24;color:#3b2500;font-weight:700}
.roster .L{background:#6366f1;color:#fff;font-weight:700}
.roster .off{background:rgba(128,128,128,.12);opacity:.55}
.roster .wk{border-bottom:3px solid #14b8a6}
.roster .short{background:rgba(239,68,68,.22);color:#ef4444;font-weight:700}
.roster .full{background:rgba(16,185,129,.16);color:#10b981}
.roster .over{background:rgba(245,158,11,.2);color:#f59e0b}
.roster .name{font-weight:700;white-space:nowrap}
.legend{opacity:.75;font-size:.82rem;margin-bottom:16px}
</style>"""


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def cards(items):
    html('<div class="cards">' + "".join(
        f'<div class="card"><small>{title}</small>'
        f'<b>{value}</b><span>{note}</span></div>'
        for title, value, note in items
    ) + "</div>")


def day_labels(days):
    names = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]
    return [f"{names[d % 7]} {d + 1}" for d in range(days)]


def roster_table(schedule, data):
    days = data["days"]
    weekend = ["wk" if d % 7 >= 5 else "" for d in range(days)]

    head = "".join(
        f'<th class="{weekend[d]}">{label}</th>'
        for d, label in enumerate(day_labels(days))
    )

    body = ""

    for emp, row in schedule.items():
        cells = "".join(
            f'<td class="{"off" if s == "-" else s}">'
            f'{"·" if s == "-" else s}</td>'
            for s in row
        )

        body += (
            f'<tr><td class="name">{emp}</td>'
            f'{cells}<td>{sum(s != "-" for s in row)}</td></tr>'
        )

    for day_shift in data["shifts"]:
        need = {
            d: n for d, s, n, _, _ in data["cover"]
            if s == day_shift
        }

        cells = ""

        for d in range(days):
            have = sum(
                row[d] == day_shift
                for row in schedule.values()
            )

            required = need.get(d, 0)

            kind = (
                "short" if have < required
                else "over" if have > required
                else "full"
            )

            cells += f'<td class="{kind}">{have}/{required}</td>'

        body += (
            f'<tr><td class="name">Cover {day_shift}</td>'
            f'{cells}<td></td></tr>'
        )

    return (
        f'<div class="wrap"><table class="roster">'
        f'<tr><th>Nurse</th>{head}<th>Shifts</th></tr>'
        f'{body}</table></div>'
        '<div class="legend">'
        'E = early shift · L = late shift · dot = day off · '
        'underlined days = weekend · '
        'cover rows show assigned / required '
        '(red: short, green: exact, orange: extra)'
        '</div>'
    )


def bar_chart(frame, column, title, decimals=1):
    base = alt.Chart(frame).encode(
        y=alt.Y(
            "algorithm:N",
            sort=alt.SortField(column, order="ascending"),
            title=None
        ),
        x=alt.X(f"{column}:Q", title=None),
        tooltip=["algorithm", column]
    )

    bars = base.mark_bar(
        cornerRadiusEnd=8,
        size=30
    ).encode(
        color=alt.Color(
            "algorithm:N",
            legend=None,
            scale=alt.Scale(
                domain=list(COLORS),
                range=list(COLORS.values())
            )
        )
    )

    labels = base.mark_text(
        align="left",
        dx=6,
        color="#94a3b8"
    ).encode(
        text=alt.Text(
            f"{column}:Q",
            format=f".{decimals}f"
        )
    )

    return (bars + labels).properties(
        title=title,
        height=260
    )


st.set_page_config(
    page_title="Nurse Rostering",
    page_icon="🩺",
    layout="wide"
)

html(STYLE)
data = load_problem()

with st.sidebar:
    st.header("⚙️ Run settings")

    name = st.selectbox(
        "Algorithm",
        list(PARAMETERS),
        format_func=NAMES.get
    )

    seed = st.number_input(
        "Random seed",
        min_value=0,
        value=1,
        step=1
    )

    parameters = DEFAULT_PARAMETERS[name].copy()

    for key, label, default in PARAMETERS[name]:

        if isinstance(default, int):
            parameters[key] = st.number_input(
                label,
                min_value=1,
                value=default,
                step=1,
                key=name + key
            )

        elif key == "initial_temperature":
            parameters[key] = st.number_input(
                label,
                min_value=0.01,
                value=default,
                format="%.4f",
                key=name + key
            )

        elif key == "cooling_rate":
            parameters[key] = st.number_input(
                label,
                min_value=0.0001,
                max_value=0.9999,
                value=default,
                step=0.0001,
                format="%.4f",
                key=name + key
            )

        elif key in ("mutation_probability", "rho"):
            parameters[key] = st.number_input(
                label,
                min_value=0.0,
                max_value=1.0,
                value=default,
                step=0.01,
                format="%.4f",
                key=name + key
            )

        else:
            parameters[key] = st.number_input(
                label,
                value=default,
                format="%.4f",
                key=name + key
            )

    clicked = st.button(
        "▶ Generate schedule",
        type="primary"
    )


html(
    '<div class="hero">'
    '<h1>🩺 Intelligent Nurse Rostering</h1>'
    '<p>Four optimization algorithms and a greedy baseline, '
    'compared on benchmark Instance 2. '
    'Lower fitness is better.</p></div>'
)

cards([
    ("Instance", "2", "schedulingbenchmarks.org"),
    ("Nurses", len(data["staff"]), "A to N"),
    ("Planning horizon", f"{data['days']} days", "2 weeks"),
    ("Shift types", len(data["shifts"]), "Early and Late"),
    ("Best known", BEST_KNOWN, "benchmark reference")
])

run_tab, compare_tab, tuning_tab, about_tab = st.tabs([
    "🗓️ Schedule",
    "📊 Comparison",
    "🎛️ Parameter Tuning",
    "ℹ️ About the data"
])


with run_tab:

    if clicked:
        try:
            with st.spinner(f"Running {NAMES[name]}..."):
                st.session_state["result"] = integration.run(
                    name,
                    data,
                    parameters,
                    int(seed)
                )

        except Exception as error:
            st.session_state.pop("result", None)
            st.error(f"Run failed: {error}")

    result = st.session_state.get("result")

    if not result:
        st.info(
            "Choose an algorithm in the sidebar, "
            "then press Generate schedule."
        )

    else:
        algorithm = result["algorithm_name"]

        st.subheader(
            f"{NAMES[algorithm]} · seed {result['seed']}"
        )

        badge = (
            ("ok", "✔ Feasible schedule")
            if result["feasible"]
            else ("bad", "✖ Hard rules are broken")
        )

        html(
            f'<span class="badge {badge[0]}">'
            f'{badge[1]}</span>'
        )

        gap = (
            (result["best_fitness"] - BEST_KNOWN)
            / BEST_KNOWN * 100
        )

        cards([
            (
                "Fitness",
                result["best_fitness"],
                f"{gap:.1f}% above best known"
            ),
            (
                "Soft penalty",
                result["soft_penalty"],
                "requests and cover"
            ),
            (
                "Hard violations",
                result["hard_violations"],
                "must be zero"
            ),
            (
                "Runtime",
                f"{result['runtime_seconds']:.1f}s",
                "this run"
            )
        ])

        st.markdown("#### Search diversity")
        diversity_left, diversity_middle, diversity_right = st.columns(3)
        diversity_left.metric("Diversity score", f"{result.get('diversity_score', 0.0):.3f}")
        diversity_middle.metric("Unique solutions", result.get("unique_solutions", 0))
        diversity_right.metric("Solutions sampled", result.get("diversity_samples", 0))
        st.caption("Diversity is the mean normalized Hamming distance between unique solutions sampled by the algorithm. Higher values indicate more varied schedules; it is a diagnostic, not a fitness score.")

        html(roster_table(result["best_schedule"], data))

        table = pd.DataFrame.from_dict(
            result["best_schedule"],
            orient="index",
            columns=day_labels(data["days"])
        )

        st.download_button(
            "⬇ Download schedule (CSV)",
            table.to_csv(),
            f"schedule_{algorithm}.csv",
            "text/csv"
        )

        left, right = st.columns(2)

        for column, title, kind in (
            (left, "Soft penalty breakdown", "soft"),
            (right, "Hard violations breakdown", "hard")
        ):
            column.markdown(f"#### {title}")

            column.dataframe(
                pd.DataFrame(
                    [
                        (k.replace("_", " ").title(), v)
                        for k, v in result["details"][kind].items()
                    ],
                    columns=["Rule", "Value"]
                ),
                hide_index=True
            )

        if len(result["history"]) > 1:
            st.markdown(
                "#### Convergence (best fitness during the search)"
            )

            history = pd.DataFrame({
                "step": range(1, len(result["history"]) + 1),
                "fitness": result["history"]
            })

            st.altair_chart(
                alt.Chart(history).mark_line(
                    color=COLORS[algorithm],
                    strokeWidth=3
                ).encode(
                    x=alt.X("step:Q", title="Recorded step"),
                    y=alt.Y(
                        "fitness:Q",
                        scale=alt.Scale(type="log"),
                        title="Fitness (log scale)"
                    )
                )
            )


with compare_tab:

    st.caption(
        "Saved benchmark experiments. "
        "Target: 30 independent runs per algorithm. "
        "Original algorithm versions and settings were not recorded."
    )

    try:
        rows, invalid, duplicates = checked_runs(
            read_runs(RUNS_FILE)
        )

    except (OSError, ValueError) as error:
        st.error(f"Cannot read results: {error}")
        rows, invalid, duplicates = [], 0, 0

    if invalid or duplicates:
        st.warning(
            f"Ignored {invalid} invalid records "
            f"and {duplicates} duplicate seeds."
        )

    missing = missing_seeds(rows)
    complete = not any(missing.values())

    if not complete:
        st.warning("Some saved experiments are missing.")

        st.dataframe(
            pd.DataFrame([
                {
                    "Algorithm": alg,
                    "Completed": f"{TARGET_RUNS - len(seeds)}/{TARGET_RUNS}",
                    "Missing seeds": ", ".join(map(str, seeds)) or "None"
                }
                for alg, seeds in missing.items()
            ]),
            hide_index=True
        )

    if not rows:
        st.error(
            "No saved results found. "
            "Place runs.csv next to app.py."
        )

    else:
        summary = pd.DataFrame(summarize_runs(rows))

        smart = summary[
            summary["algorithm"] != "Baseline"
        ]

        if not smart.empty:
            top = smart.loc[smart["mean"].idxmin()]

            fast = smart.loc[
                smart["mean_runtime_seconds"].idxmin()
            ]

            cards([
                (
                    "🏆 Best average" if complete else "Observed lowest mean",
                    top["algorithm"],
                    f"mean {top['mean']:.2f}"
                ),
                (
                    "🎯 Best single result",
                    f"{smart['best'].min():.0f}",
                    f"best known {BEST_KNOWN}"
                ),
                (
                    "⚡ Fastest" if complete else "Observed fastest",
                    fast["algorithm"],
                    f"{fast['mean_runtime_seconds']:.1f}s per run"
                ),
                (
                    "🔁 Runs",
                    int(summary["runs"].sum()),
                    "saved experiments"
                )
            ])

        st.markdown("#### Summary table")

        st.dataframe(
            summary.rename(columns={
                "algorithm": "Algorithm",
                "runs": "Runs",
                "feasible_runs": "Feasible",
                "best": "Best",
                "mean": "Mean",
                "std": "Std dev",
                "mean_runtime_seconds": "Mean runtime (s)"
            }),
            hide_index=True
        )

        if not smart.empty:
            left, right = st.columns(2)

            with left:
                st.altair_chart(
                    bar_chart(
                        smart,
                        "mean",
                        "Mean fitness (lower is better)"
                    )
                )

                if smart["std"].notna().any():
                    st.altair_chart(
                        bar_chart(
                            smart.dropna(subset=["std"]),
                            "std",
                            "Standard deviation (lower is more stable)"
                        )
                    )

            with right:
                st.altair_chart(
                    bar_chart(
                        smart,
                        "best",
                        "Best fitness",
                        0
                    )
                )

                st.altair_chart(
                    bar_chart(
                        smart,
                        "mean_runtime_seconds",
                        "Mean runtime in seconds"
                    )
                )

            st.caption(
                "The baseline is excluded from the main charts "
                "because its values are on a different scale. "
                "It is included in the summary table."
            )

        st.altair_chart(
            bar_chart(
                summary,
                "feasible_runs",
                "Feasible runs",
                0
            )
        )

        with st.expander("All individual runs"):
            st.dataframe(
                pd.DataFrame(rows).drop(columns="schedule"),
                hide_index=True
            )


with tuning_tab:
    st.subheader("Automatic Parameter Tuning")
    st.write(
        "The app tests several values for one parameter while keeping the "
        "other settings fixed. Every candidate uses the same random seeds, "
        "so the comparison is fair. Original benchmark results are not changed."
    )

    tuning_algorithm = st.selectbox(
        "Algorithm to tune",
        ["GA", "SA", "ACO", "PSO"],
        format_func=NAMES.get,
        key="tuning_algorithm",
    )
    available_parameters = TUNING_CANDIDATES[tuning_algorithm]
    tuning_parameter = st.selectbox(
        "Parameter to tune",
        list(available_parameters),
        format_func=lambda key: key.replace("_", " ").title(),
        key=f"tuning_parameter_{tuning_algorithm}",
    )
    candidate_defaults = available_parameters[tuning_parameter]
    selected_candidates = st.multiselect(
        "Candidate values to test",
        options=candidate_defaults,
        default=candidate_defaults,
        key=f"tuning_candidates_{tuning_algorithm}_{tuning_parameter}",
        help="Choose at least two values to compare. These are proposed test values, not pre-measured results.",
    )

    tune_left, tune_middle, tune_right = st.columns(3)
    with tune_left:
        tuning_runs = st.number_input(
            "Runs per candidate", min_value=1, max_value=10, value=3, step=1,
            help="Use the same seed set for every candidate. More runs give a more reliable comparison.",
        )
    with tune_middle:
        seed_start = st.number_input(
            "Starting random seed", min_value=0, value=101, step=1,
        )
    with tune_right:
        st.metric("Configurations", len(selected_candidates))

    st.info(
        "Selection rule: highest feasible-run rate first, then lowest mean "
        "fitness, then lowest mean runtime. Tune one parameter at a time."
    )

    run_tuning = st.button(
        "▶ Run Automatic Tuning",
        type="primary",
        disabled=len(selected_candidates) < 2,
        key="run_automatic_tuning",
    )
    if len(selected_candidates) < 2:
        st.caption("Select at least two candidate values to start a comparison.")

    if run_tuning:
        progress = st.progress(0.0)
        status = st.empty()

        def update_tuning_progress(fraction, candidate, seed_value, done, total):
            progress.progress(min(float(fraction), 1.0))
            status.caption(
                f"Testing {tuning_parameter} = {candidate} · "
                f"seed {seed_value} · experiment {done}/{total}"
            )

        try:
            with st.spinner("Running controlled experiments. This may take some time..."):
                tuning_summary, tuning_raw, tuning_winner = run_parameter_tuning(
                    data=data,
                    algorithm=tuning_algorithm,
                    parameter=tuning_parameter,
                    candidate_values=selected_candidates,
                    runs=int(tuning_runs),
                    seed_start=int(seed_start),
                    base_parameters=DEFAULT_PARAMETERS[tuning_algorithm].copy(),
                    progress_callback=update_tuning_progress,
                )
            append_tuning_results(tuning_summary)
            append_tuning_runs(tuning_raw)
            st.session_state["parameter_tuning_summary"] = tuning_summary
            st.session_state["parameter_tuning_raw"] = tuning_raw
            st.session_state["parameter_tuning_winner"] = tuning_winner
            st.session_state["parameter_tuning_context"] = (
                tuning_algorithm, tuning_parameter
            )
            status.success("Tuning experiments completed and saved to tuning_results.csv and tuning_runs.csv.")
        except Exception as error:
            status.empty()
            st.error(f"Automatic tuning failed: {error}")

    saved_context = st.session_state.get("parameter_tuning_context")
    if saved_context == (tuning_algorithm, tuning_parameter):
        tuning_summary = st.session_state["parameter_tuning_summary"]
        tuning_winner = st.session_state["parameter_tuning_winner"]
        st.markdown("#### Tuning results")
        display_summary = pd.DataFrame(tuning_summary).rename(columns={
            "candidate_value": "Candidate value",
            "feasible_runs": "Feasible runs",
            "feasible_rate": "Feasible rate",
            "best_fitness": "Best fitness",
            "mean_fitness": "Mean fitness",
            "std_fitness": "Std deviation",
            "mean_runtime_seconds": "Mean runtime (s)",
            "mean_diversity_score": "Mean diversity",
            "mean_unique_solutions": "Mean unique solutions",
            "seed_start": "First seed",
            "seed_end": "Last seed",
        })
        st.dataframe(display_summary, hide_index=True, use_container_width=True)
        st.success(
            f"Recommended setting: {tuning_parameter} = "
            f"{tuning_winner['candidate_value']} · "
            f"Feasible: {tuning_winner['feasible_runs']}/"
            f"{tuning_winner['runs']} · Mean fitness: "
            f"{tuning_winner['mean_fitness']:.2f}"
        )
        st.caption(
            "This recommendation is based only on the tested values and seeds. "
            "For the final benchmark, rerun the selected settings with the same "
            "larger seed count for every algorithm."
        )
        raw_frame = pd.DataFrame(st.session_state["parameter_tuning_raw"])
        st.download_button(
            "⬇ Download individual tuning runs (CSV)",
            raw_frame.to_csv(index=False),
            f"tuning_{tuning_algorithm}_{tuning_parameter}.csv",
            "text/csv",
        )
    else:
        st.caption("Run a tuning experiment to see the comparison and recommended value here.")


with about_tab:

    st.markdown("#### Staff rules")

    st.dataframe(
        pd.DataFrame([
            {
                "Nurse": emp,
                "Shifts allowed": ", ".join(
                    s for s, m in r["max_shifts"].items()
                    if m > 0
                ),
                "Min minutes": r["min_minutes"],
                "Max minutes": r["max_minutes"],
                "Max days in a row": r["max_consecutive"],
                "Max weekends": r["max_weekends"],
                "Fixed days off": ", ".join(
                    str(d + 1)
                    for d in data["days_off"].get(emp, [])
                )
            }
            for emp, r in data["staff"].items()
        ]),
        hide_index=True
    )

    st.markdown(
        "**Fitness** = soft penalty + 10,000 × hard violations. "
        "A schedule is feasible when hard violations are zero."
    )