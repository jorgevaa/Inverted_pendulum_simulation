"""Reproduce the semantic sampling experiment on the inverted pendulum."""
import argparse
import os
from pathlib import Path
import shutil

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

from control_experiments import cost_matching
from control_experiments.report import (
    CONFIGS, assess_traffic, draw_figures, read_json, smoke_check, summarize_traffic, verify_summary,
)
from control_experiments.study import ROOT, Study, tune, write_json
from control_experiments.task_feature_study import (
    TaskFeatureStudy, baseline_pilot, pilot_resolution, tune_task_features,
)


def check_selection(actual, filename):
    expected = read_json(CONFIGS / filename)
    for key in ("scales", "labels"):
        if actual[key] != expected[key]:
            raise ValueError(f"Development {key} differ from {filename}. Inspect the saved development run.")


def develop(directory, workers):
    first = Study(directory / "amplitude_and_cost", workers)
    original = read_json(CONFIGS / "frozen_sampling.json")
    candidates = first.directory / "coarse_candidates.json"
    if not candidates.exists():
        shutil.copyfile(CONFIGS / "search_candidates.json", candidates)
    fixed = [config for label, config in original["labels"].items() if label.startswith("fixed_")]
    first.execute(fixed, 8, "Fixed-rate pilot", cohort="pilot")
    check_selection(tune(first), "frozen_sampling.json")

    extension = TaskFeatureStudy(directory / "task_region", workers)
    baseline_pilot(extension)
    pilot_resolution(extension)
    candidates = extension.directory / "coarse_candidates.json"
    if not candidates.exists():
        shutil.copyfile(CONFIGS / "task_feature_search_candidates.json", candidates)
    check_selection(tune_task_features(extension), "frozen_task_features.json")


def frozen_study(directory, workers):
    study = TaskFeatureStudy(directory, workers)
    frozen = read_json(CONFIGS / "frozen_task_features.json")
    if frozen["numerical_sources"] != study.hashes:
        raise ValueError("The numerical code differs from the frozen assessment.")
    study.scales = frozen["scales"]
    write_json(directory / "frozen_sampling.json", frozen)
    return study, frozen


def assess(study, frozen):
    assess_traffic(study, frozen)
    summarize_traffic(study, frozen)
    cost_matching.save_protocol(study, frozen)
    shutil.copyfile(CONFIGS / "frozen_cost_references.json", study.directory / "frozen_cost_references.json")
    references = cost_matching.calibrate_references(study, frozen)
    cost_matching.assess_references(study, references)
    cost_matching.analyze_references(study, references)
    verify_summary(study.directory)
    draw_figures(study, frozen)
    from control_experiments.benchmark import benchmark
    benchmark(study, frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "assess", "figures", "timing", "develop", "calibrate", "verify"))
    parser.add_argument("--workers", type=int, default=4, help="parallel simulation workers (default: 4)")
    parser.add_argument("--output", type=Path, help="result directory; reruns reuse completed trials")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    group = args.command if args.command in ("smoke", "develop", "calibrate") else "assessment"
    directory = (args.output or ROOT / "results" / group).resolve()
    if args.command == "verify":
        verify_summary(directory)
        return
    if args.command == "develop":
        develop(directory, args.workers)
        write_json(directory / "status.json", dict(stage="develop", status="complete"))
        return
    study, frozen = frozen_study(directory, args.workers)
    if args.command == "smoke":
        smoke_check(study, frozen)
    elif args.command == "figures":
        draw_figures(study, frozen)
    elif args.command == "timing":
        from control_experiments.benchmark import benchmark
        benchmark(study, frozen)
    elif args.command == "calibrate":
        # Calibration reconstructs the development curve in its own output directory.
        if (directory / "traffic_matched_summary.csv").exists():
            parser.error("Use a separate --output directory for development calibration.")
        cost_matching.save_protocol(study, frozen)
        study.execute([frozen["labels"][label] for label in cost_matching.LABELS], 24,
                      "Development cost targets")
        starting_rates = read_json(CONFIGS / "cost_calibration_starting_rates.json")
        for condition, rates in starting_rates.items():
            study.execute([dict(kind="fixed_startup", frequency=rate) for rate in rates], 24,
                          f"Previously screened development rates: {condition}", conditions=(condition,))
        references = cost_matching.calibrate_references(study, frozen)
        expected = read_json(CONFIGS / "frozen_cost_references.json")
        if references["cases"] != expected["cases"]:
            raise ValueError("Recalibrated references differ from the saved development cases.")
    else:
        assess(study, frozen)
    write_json(directory / "status.json", dict(stage=args.command, status="complete"))
    print(f"Results: {directory}", flush=True)


if __name__ == "__main__":
    main()
