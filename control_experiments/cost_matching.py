"""Development-calibrated fixed references for frozen Experiment 1 policies."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
from .analysis import FIELDS, paired, summarize, write_csv
from .disturbances import CONDITIONS
from .study import ROOT, write_json
from .task_feature_study import extension_hashes

FEATURES = ('amplitude_uniform', 'amplitude_recent', 'stage_cost',
            'task_exceedance', 'violation_duration', 'predicted_violation',
            'amplitude_cost')
LABELS = tuple(f'{feature}_{budget}' for feature in FEATURES for budget in (350, 500))
TOLERANCE = .01
REFINEMENT_ROUNDS = 8


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative_error(value, target):
    return abs(value / target - 1.)


def efficient_curve(curve):
    """Keep fixed schedules not beaten at equal or lower development traffic."""
    valid = sorted((point for point in curve if point['failures'] == 0),
                   key=lambda point: (point['transmissions'], point['cost'], point['frequency']))
    frontier, lowest_cost = [], float('inf')
    for point in valid:
        if point['cost'] < lowest_cost - 1e-12:
            frontier.append(point)
            lowest_cost = point['cost']
    return frontier


def closest_reference(curve, target):
    """Match cost, breaking numerical ties by the lower transmission count."""
    valid = efficient_curve(curve)
    if not valid:
        raise RuntimeError('No failure-free fixed reference is available.')
    return min(valid, key=lambda point: (relative_error(point['cost'], target),
                                         point['transmissions'], point['frequency']))


def propose_frequency(curve, target):
    """Interpolate a measured development bracket without assuming monotonicity."""
    measured = sorted(curve, key=lambda point: point['frequency'])
    curve = sorted(efficient_curve(curve), key=lambda point: point['frequency'])
    closest = closest_reference(curve, target)
    if relative_error(closest['cost'], target) <= TOLERANCE:
        return None
    brackets = [(left, right) for left, right in zip(curve, curve[1:])
                if left['failures'] == right['failures'] == 0
                and (left['cost'] - target) * (right['cost'] - target) < 0]
    if not brackets:
        return None
    # Use the local measured crossing nearest the closest existing result.
    left, right = min(brackets, key=lambda pair: (
        min(relative_error(point['cost'], target) for point in pair),
        pair[1]['frequency'] - pair[0]['frequency']))
    fraction = (target - left['cost']) / (right['cost'] - left['cost'])
    # Avoid repeatedly sampling an almost identical rounded calendar.
    fraction = float(np.clip(fraction, .1, .9))
    frequency = left['frequency'] + fraction * (right['frequency'] - left['frequency'])
    frequency = round(float(frequency), 9)
    if not any(abs(point['frequency'] - frequency) < 1e-7 for point in measured):
        return frequency
    # A tested but inefficient point can lie inside an efficient bracket.
    # Split an unsampled interval rather than proposing that same point again.
    rates = sorted({point['frequency'] for point in measured
                    if left['frequency'] <= point['frequency'] <= right['frequency']})
    gaps = [(low, high) for low, high in zip(rates, rates[1:]) if high - low > 1e-6]
    if not gaps:
        return None
    low, high = min(gaps, key=lambda gap: (abs((gap[0] + gap[1]) / 2 - frequency),
                                          -(gap[1] - gap[0])))
    return round(float((low + high) / 2), 9)


def development_curve(study, condition, rates):
    curve = []
    for rate in sorted(rates):
        config = dict(kind='fixed_startup', frequency=rate)
        rows = study.rows(config, 24, condition)
        summary = summarize(rows)
        curve.append(dict(frequency=config['frequency'], policy=config,
                          cost=summary['means']['control_cost'],
                          failures=summary['failures'],
                          transmissions=summary['means']['sensor_controller_transmissions']))
    return curve


def save_protocol(study, frozen):
    protocol = dict(version='experiment_1_fixed_cost_v2', features=list(FEATURES),
        labels=list(LABELS), conditions=list(CONDITIONS),
        adaptive_config_sha256=file_hash(ROOT / 'configs/frozen_task_features.json'),
        numerical_sources=study.hashes, seeds=study.seeds,
        development_trials=24, assessment_trials=64,
        reference_kind='fixed_startup', initialization='25 Hz for 350 ms, then a preloaded constant rate.',
        criterion='Closest full-horizon development mean J, separately for every frozen adaptive policy and condition. No feature or adaptive-policy retuning.',
        development_cost_tolerance_fraction=TOLERANCE, maximum_refinement_rounds=REFINEMENT_ROUNDS,
        initial_frequencies_hz=frozen['protocol']['base']['fixed_rates_hz'],
        refinement='Measured development brackets, safeguarded linear interpolation. Nonmonotone crossings allowed. All proposals use development outcomes only.',
        selection='Exclude development references beaten in cost at equal or lower transmission count. Among remaining failure-free references choose minimum absolute relative development cost mismatch, then lower transmission count.',
        failures='No reference with a development failure can be selected. Assessment failures are reported and invalidate a full-cohort matched-performance interpretation.',
        uncertainty='Individual 95% paired-bootstrap intervals, 10000 resamples of complete assessment trials. Conditional on the frozen development-selected references.',
        interpretation='Supplementary analysis added after the original assessment. Not part of the original 54-test primary family. Assessment cost mismatch must remain visible.',
        communication='Reports plus rate instructions at equal unit cost, full horizon. Fixed references require no runtime rate instructions.')
    path = study.directory / 'cost_matching_protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise RuntimeError('Cost-matching protocol changed. Use another output directory.')
    write_json(path, protocol)


def calibrate_references(study, frozen):
    freeze_path = study.directory / 'frozen_cost_references.json'
    if freeze_path.exists():
        document = json.loads(freeze_path.read_text())
        if document['numerical_sources'] != study.hashes:
            raise RuntimeError('Frozen cost references use different numerical sources.')
        if document['adaptive_config_sha256'] != file_hash(ROOT/'configs/frozen_task_features.json'):
            raise RuntimeError('Frozen cost references belong to different adaptive configurations.')
        if len(document['cases']) != 42 or any(case['adaptive_policy'] != frozen['labels'][case['label']]
                                               for case in document['cases']):
            raise RuntimeError('Frozen cost reference cases do not match the feature study.')
        return document
    targets = {}
    for condition in CONDITIONS:
        targets[condition] = {}
        for label in LABELS:
            rows = study.rows(frozen['labels'][label], 24, condition)
            assert all(row['outcome'] == 'completed' for row in rows)
            targets[condition][label] = float(np.mean([row['control_cost'] for row in rows]))
    write_json(study.directory / 'development_cost_targets.json', targets)
    rates = frozen['protocol']['base']['fixed_rates_hz']
    study.execute([dict(kind='fixed_startup', frequency=float(rate)) for rate in rates],
                  24, 'Fixed-cost development grid')
    # Rebuild the original sequence of candidate sets even when resuming a
    # checkpoint that already holds outcomes from a later refinement round.
    starting = json.loads((ROOT / 'configs/cost_calibration_starting_rates.json').read_text())
    active = {condition: set(starting[condition]).union(map(float, rates)) for condition in CONDITIONS}
    for iteration in range(1, REFINEMENT_ROUNDS + 1):
        tasks = []
        for condition in CONDITIONS:
            curve = development_curve(study, condition, active[condition])
            for target in targets[condition].values():
                frequency = propose_frequency(curve, target)
                if frequency is not None:
                    active[condition].add(frequency)
                    config = dict(kind='fixed_startup', frequency=frequency)
                    tasks.extend(study.task(config, condition, index) for index in range(24))
        if not tasks:
            break
        study.execute_tasks(tasks, f'Fixed-cost development refinement {iteration}')
        progress = []
        for condition in CONDITIONS:
            curve = development_curve(study, condition, active[condition])
            for label, target in targets[condition].items():
                point = closest_reference(curve, target)
                progress.append(dict(condition=condition, label=label,
                    mismatch_percent=100 * (point['cost'] / target - 1.)))
        write_json(study.directory / 'calibration_progress.json',
                   dict(round=iteration, comparisons=progress))
        within = sum(abs(row['mismatch_percent']) <= 100 * TOLERANCE for row in progress)
        print(f'Development cost matches within 1%: {within}/{len(progress)}', flush=True)
    cases = []
    for condition in CONDITIONS:
        curve = development_curve(study, condition, active[condition])
        for label, target in targets[condition].items():
            point = closest_reference(curve, target)
            cases.append(dict(label=label, condition=condition,
                adaptive_policy=frozen['labels'][label], reference_policy=point['policy'],
                adaptive_development_cost=target, reference_development_cost=point['cost'],
                reference_development_transmissions=point['transmissions'],
                development_mismatch_percent=100 * (point['cost'] / target - 1.),
                within_tolerance=relative_error(point['cost'], target) <= TOLERANCE))
        write_json(study.directory / f'development_curve_{condition}.json', curve)
    document = dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
                    numerical_sources=study.hashes,
                    adaptive_config_sha256=file_hash(ROOT / 'configs/frozen_task_features.json'),
                    assessment_used_for_selection=False, cases=cases)
    write_json(freeze_path, document)
    print('Fixed-cost references frozen using development outcomes only.', flush=True)
    return document


def assess_references(study, frozen_references):
    start = study.directory / 'cost_match_assessment_start.json'
    if not start.exists():
        write_json(start, dict(started_utc=datetime.now(timezone.utc).isoformat(),
                              reference_freeze_sha256=file_hash(study.directory / 'frozen_cost_references.json')))
    for condition in CONDITIONS:
        policies = [case['reference_policy'] for case in frozen_references['cases']
                    if case['condition'] == condition]
        study.execute(policies, 64, f'Fixed-cost paired assessment: {condition}',
                      cohort='assessment', conditions=(condition,))


def analyze_references(study, frozen_references):
    comparisons, records = [], []
    for case in frozen_references['cases']:
        condition = case['condition']
        adaptive = study.rows(case['adaptive_policy'], 64, condition, cohort='assessment')
        reference = study.rows(case['reference_policy'], 64, condition, cohort='assessment')
        assert all(left['forcing_sha256'] == right['forcing_sha256']
                   for left, right in zip(adaptive, reference))
        adaptive_summary, reference_summary = summarize(adaptive), summarize(reference)
        metrics = {field: paired(adaptive, reference, field) for field in FIELDS}
        communication = metrics['sensor_controller_transmissions']
        savings = dict(percent=-communication['percent'],
                       bootstrap_percent95=[-value for value in reversed(communication['bootstrap_percent95'])])
        comparison = dict(**case, adaptive=adaptive_summary, reference=reference_summary,
                          metrics=metrics, communication_saving=savings,
                          full_cohort_cost_comparison_valid=adaptive_summary['failures'] == reference_summary['failures'] == 0)
        comparisons.append(comparison)
        for role, rows in (('adaptive', adaptive), ('fixed_reference', reference)):
            for row in rows:
                records.append(dict(label=case['label'], condition=condition, role=role,
                    trial=row['task']['trial'], seed=row['task']['seed'], policy=row['task']['policy'],
                    **{field: row.get(field) for field in
                       ('outcome', 'failure_reason', 'duration', 'forcing_sha256', *FIELDS)}))
        print(f"{case['label']:26s} {condition:8s}: N saving {savings['percent']:+6.2f}%, "
              f"assessment J mismatch {metrics['control_cost']['percent']:+6.2f}%", flush=True)
    write_json(study.directory / 'cost_matched_comparisons.json', comparisons)
    write_csv(study.directory / 'cost_matched_trials.csv', records)
    flat = [dict(label=row['label'], condition=row['condition'],
                 reference_frequency_hz=row['reference_policy']['frequency'],
                 development_J_mismatch_percent=100*(row['adaptive_development_cost']/row['reference_development_cost']-1),
                 adaptive_J=row['adaptive']['means']['control_cost'],
                 fixed_J=row['reference']['means']['control_cost'],
                 assessment_J_mismatch_percent=row['metrics']['control_cost']['percent'],
                 J_mismatch_interval=row['metrics']['control_cost']['bootstrap_percent95'],
                 adaptive_reports=row['adaptive']['means']['measurement_attempts'],
                 adaptive_instructions=row['adaptive']['means']['rate_instructions'],
                 adaptive_total=row['adaptive']['means']['sensor_controller_transmissions'],
                 fixed_total=row['reference']['means']['sensor_controller_transmissions'],
                 saving_percent=row['communication_saving']['percent'],
                 saving_interval=row['communication_saving']['bootstrap_percent95'],
                 failures_adaptive=row['adaptive']['failures'], failures_fixed=row['reference']['failures'])
            for row in comparisons]
    write_csv(study.directory / 'cost_matched_summary.csv', flat)
    write_json(study.directory / 'cost_matching_complete.json', dict(
        completed_utc=datetime.now(timezone.utc).isoformat(), comparisons=len(comparisons),
        development_within_one_percent=sum(row['within_tolerance'] for row in comparisons),
        assessment_cost_mismatch_range_percent=[min(row['metrics']['control_cost']['percent'] for row in comparisons),
                                                 max(row['metrics']['control_cost']['percent'] for row in comparisons)],
        assessment_reference_failures=sum(row['reference']['failures'] for row in comparisons),
        numerical_sources_unchanged=study.hashes == extension_hashes()))
    return comparisons
