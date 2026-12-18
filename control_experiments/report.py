"""Assess the frozen policies and construct the comparisons in the report."""
import csv
import json
from pathlib import Path

import numpy as np

from .analysis import FIELDS, paired, summarize, write_csv
from .cost_matching import LABELS
from .disturbances import CONDITIONS
from .study import ROOT, identity, write_json
from .task_feature_study import run_task_trial


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


CONFIGS = ROOT / "configs"
REFERENCE = ROOT / "reference"
REPRESENTATIVES = ("amplitude_cost_350", "stage_cost_500")
AUXILIARY = tuple(f"{feature}_{budget}" for feature in ("query_value", "innovation_activity")
                  for budget in (350, 500))


def traffic_reference(label, condition):
    return f"matched_startup_{label}_{condition}"


def assessment_labels(frozen, condition):
    grid = [label for label in frozen["labels"] if label.startswith(("fixed_", "startup_"))]
    families = (*LABELS, *AUXILIARY)
    return [*grid, *families, *(traffic_reference(label, condition) for label in families)]


def assess_traffic(study, frozen):
    for condition in CONDITIONS:
        labels = assessment_labels(frozen, condition)
        study.execute([frozen["labels"][name] for name in labels], 64,
                      f"Paired assessment: {condition}", cohort="assessment", conditions=(condition,))


def apply_holm(rows):
    def raw(row):
        test = row["control_cost"]
        return test["p_value"] if test["pairs"] == 64 else 1.0

    if len(rows) != 54:
        raise ValueError("The registered correction requires 54 comparisons.")
    adjusted = 0.0
    for rank, row in enumerate(sorted(rows, key=raw)):
        adjusted = max(adjusted, min(1.0, (len(rows) - rank) * raw(row)))
        row["control_cost"]["primary_holm_p"] = adjusted if row["control_cost"]["pairs"] == 64 else None


def summarize_traffic(study, frozen):
    summary, comparisons, trials, components = {}, [], [], []
    for condition in CONDITIONS:
        series = {label: study.rows(frozen["labels"][label], 64, condition, cohort="assessment")
                  for label in assessment_labels(frozen, condition)}
        summary[condition] = {}
        for label, rows in series.items():
            if any(label == name or label == traffic_reference(name, condition) for name in AUXILIARY):
                continue
            summary[condition][label] = summarize(rows)
            for row in rows:
                trials.append(dict(label=label, condition=condition, trial=row["task"]["trial"],
                                   seed=row["task"]["seed"], **{key: row.get(key) for key in
                                   ("outcome", "failure_reason", "forcing_sha256", "recovered",
                                    "recovery_seconds", *FIELDS)}))
        for label in (*LABELS, *AUXILIARY):
            reference = traffic_reference(label, condition)
            rows, fixed = series[label], series[reference]
            if any(a["forcing_sha256"] != b["forcing_sha256"] for a, b in zip(rows, fixed)):
                raise ValueError(f"Disturbances differ for {label} and {reference}")
            fields = FIELDS if label in LABELS else ("control_cost",)
            comparisons.append(dict(label=label, condition=condition, reference=reference,
                                    **{key: paired(rows, fixed, key) for key in fields}))
        for budget in (350, 500):
            label = f"amplitude_cost_{budget}"
            for feature in ("amplitude_uniform", "stage_cost"):
                reference = f"{feature}_{budget}"
                cost = paired(series[label], series[reference], "control_cost")
                traffic = paired(series[label], series[reference], "sensor_controller_transmissions")
                components.append(dict(label=label, condition=condition, reference=reference,
                                       cost_change_percent=cost["percent"], cost_interval=cost["bootstrap_percent95"],
                                       saving_percent=-traffic["percent"],
                                       saving_interval=[-v for v in reversed(traffic["bootstrap_percent95"])]))
    apply_holm(comparisons)
    retained = [row for row in comparisons if row["label"] in LABELS]
    flat = []
    for row in retained:
        cost = row["control_cost"]
        count = row["sensor_controller_transmissions"]
        flat.append(dict(label=row["label"], condition=row["condition"], reference=row["reference"],
                         fixed_hz=frozen["labels"][row["reference"]]["frequency"],
                         cost_change_percent=cost["percent"], cost_interval=cost["bootstrap_percent95"],
                         p_holm=cost["primary_holm_p"], transmission_mismatch_percent=count["percent"],
                         pairs=cost["pairs"]))
    write_csv(study.directory / "traffic_matched_summary.csv", flat)
    write_csv(study.directory / "component_comparisons.csv", components)
    write_csv(study.directory / "assessment_trials.csv", trials)
    write_json(study.directory / "traffic_matched_comparisons.json", retained)
    write_json(study.directory / "sampling_summary.json", summary)
    recovery = []
    for label in (*REPRESENTATIVES, "fixed_25"):
        cell = summary["recovery"][label]
        recovery.append(dict(label=label, recovered=cell["recovered"],
                             messages=cell["means"]["sensor_controller_transmissions"],
                             seconds=cell["means"]["recovery_censored_seconds"]))
        if label in REPRESENTATIVES:
            row = next(r for r in retained if r["label"] == label and r["condition"] == "recovery")
            reference = row["reference"]
            comparison = row["recovery_censored_seconds"]
            recovery[-1].update(difference_seconds=comparison["difference"], interval=comparison["t95"])
            fixed = summary["recovery"][reference]
            recovery.append(dict(label=reference, recovered=fixed["recovered"],
                                 messages=fixed["means"]["sensor_controller_transmissions"],
                                 seconds=fixed["means"]["recovery_censored_seconds"]))
    write_csv(study.directory / "recovery_summary.csv", recovery)


def save_figure_traces(study, frozen):
    directory = study.directory / "traces"
    directory.mkdir(exist_ok=True)
    metadata = {}
    seed = study.seeds["assessment"][0]
    for condition in CONDITIONS:
        labels = [REPRESENTATIVES[0]]
        if condition == "recovery":
            labels.extend([REPRESENTATIVES[1], "fixed_25"])
        for label in labels:
            trial = run_task_trial(frozen["labels"][label], seed, condition, study.scales,
                                   record=True, diagnostic_scales=study.old_scales)
            task = study.task(frozen["labels"][label], condition, 0, cohort="assessment")
            saved = study.cache.get(identity(task))
            if saved is not None:
                np.testing.assert_allclose(trial["metrics"]["control_cost"], saved["control_cost"], rtol=1e-10)
            np.savez_compressed(directory / f"{label}_{condition}.npz", **trial["trace"])
        metadata[condition] = dict(trial=1, seed=seed, labels=labels)
    write_json(directory / "metadata.json", dict(conditions=metadata))


def draw_figures(study, frozen):
    from figures import frontier, plot_disturbances, plot_report_recovery

    save_figure_traces(study, frozen)
    output = study.directory / "figures"
    output.mkdir(exist_ok=True)
    with frontier.plt.rc_context():
        plot_disturbances.draw(study.directory, output)
    with frontier.plt.rc_context():
        plot_report_recovery.draw(study.directory, output)
    summary = study.directory / "sampling_summary.json"
    if summary.is_file():
        with frontier.plt.rc_context({"font.size": 9, "axes.spines.top": False,
                                     "axes.spines.right": False, "svg.fonttype": "none"}):
            frontier.frontier(output, read_json(summary))


def smoke_check(study, frozen):
    # One genuine simulation per reference row, including the forecast feature.
    checks = read_json(REFERENCE / "first_trials.json")
    for condition in CONDITIONS:
        policies = [frozen["labels"][case["label"]] for case in checks if case["condition"] == condition]
        study.execute(policies, 1, f"First trial: {condition}", cohort="assessment", conditions=(condition,))
    actual = []
    for case in checks:
        seed = study.seeds["assessment"][0]
        if case["seed"] != seed:
            raise ValueError("The first assessment seed differs from the reference.")
        label, condition = case["label"], case["condition"]
        trial = study.rows(frozen["labels"][label], 1, condition, cohort="assessment")[0]
        for key in ("outcome", "forcing_sha256", "measurement_attempts", "rate_instructions"):
            if trial[key] != case[key]:
                raise ValueError(f"{condition}/{label}: {key} differs from the reference")
        np.testing.assert_allclose(trial["control_cost"], case["control_cost"], rtol=1e-8, atol=1e-10)
        actual.append(dict(label=label, condition=condition, control_cost=trial["control_cost"],
                           measurements=trial["measurement_attempts"], instructions=trial["rate_instructions"]))
    write_csv(study.directory / "smoke.csv", actual)
    print(f"Passed {len(actual)} first-trial checks.", flush=True)


def verify_summary(directory):
    def indexed(filename):
        with filename.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        index = {(row["label"], row["condition"]): row for row in rows}
        if len(index) != 42 or len(rows) != 42:
            raise ValueError(f"Expected 42 unique comparisons in {filename}")
        return index

    expected = indexed(REFERENCE / "reported_comparisons.csv")
    for filename, fields in [
            ("traffic_matched_summary.csv", ("cost_change_percent", "transmission_mismatch_percent", "p_holm")),
            ("cost_matched_summary.csv", ("saving_percent", "assessment_J_mismatch_percent"))]:
        actual = indexed(directory / filename)
        if actual.keys() != expected.keys():
            raise ValueError(f"Policy or condition mismatch in {filename}")
        for key, row in actual.items():
            for field in fields:
                np.testing.assert_allclose(float(row[field]), float(expected[key][field]), rtol=1e-7, atol=1e-9,
                                           err_msg=f"{key}: {field}")
    print("Verified all 42 traffic matches and all 42 cost matches against the report archive.")
