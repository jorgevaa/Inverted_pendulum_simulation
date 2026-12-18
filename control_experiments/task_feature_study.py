"""Independent development and fresh paired assessment of task-region features."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import itertools
import json
from unittest.mock import patch
import numpy as np
from scipy.stats import qmc
from . import simulation, study as original_study
from .study import (Study, ROOT, write_json, identity, unique, BUDGETS,
                    startup_reference_frequency, numerical_hashes)
from .model import KalmanEstimate
from .policies import SamplingClock
from .task_features import (TaskSamplingPolicy, TaskFeature, TASK_FEATURES,
                            FORECAST_HORIZONS, FORECAST_PATHS, FORECAST_SEED,
                            predicted_violation, future_acquisitions)
from .disturbances import CONDITIONS

EXTENSION_VERSION = 'task_region_features_v1'
ASSESSMENT_ENTROPY = 20261119031
LEGACY_FEATURES = ('amplitude_uniform', 'amplitude_recent', 'stage_cost',
                   'amplitude_cost', 'query_value', 'innovation_activity')
NUMERICAL_EXTENSION_FILES = ('task_features.py', 'task_feature_study.py')


def extension_hashes():
    return {**numerical_hashes(), **{
        name: hashlib.sha256((ROOT/'control_experiments'/name).read_bytes()).hexdigest()
        for name in NUMERICAL_EXTENSION_FILES}}


def extension_protocol():
    base = json.loads((ROOT/'configs/protocol.json').read_text())
    return dict(base=base, version=EXTENSION_VERSION,
        task_region=dict(position_tolerance_m=.02, angle_tolerance_rad=.01,
                         source='Existing operational recovery region, fixed before development.'),
        features=list(TASK_FEATURES), forecast_horizons_ticks=list(FORECAST_HORIZONS),
        forecast_paths=FORECAST_PATHS, forecast_seed=FORECAST_SEED,
        risk_definition='Any future region crossing on the controller grid under the currently installed measurement calendar; joint belief rollouts, fixed saturated estimated-state LQR, nominal white-force noise.',
        risk_model_limits='Linear prediction with the physical Kalman covariance. Hidden future pulses are never supplied. This is a performance-region probability, not an instability guarantee.',
        duration_definition='Elapsed time since estimated entry into an ongoing outside-region episode; zero at entry and reset on reentry.',
        scaling='Old feature scales retained. New 95th-percentile scales pooled over 24 fixed25 development traces per condition after 350 ms; risk calibration uses a 100 ms horizon.',
        search=dict(sobol_candidates=256, supplementary_candidates=134,
                    screening_trials=4, confirmation_trials=12,
                    local_leaders_per_feature_budget=2, local_candidates_per_leader=64,
                    local_trials=8, final_development_trials=24,
                    threshold_log10_bounds=[-4.,.9], hysteresis_fraction_bounds=[0.,.75],
                    dwell_ticks=[0,10,20,25,50,100], supplementary='Six predeclared controls plus 128 development-quantile configurations.',
                    local_risk_horizon='Reconsidered across 5, 10 and 20 ticks.'),
        assessment='64 new bundles, shared by every new feature, every frozen legacy feature and every reference. Original assessment bundles are not reused.',
        legacy_policy_tuning='Previously frozen policies and feature scales retained without retuning.',
        primary_comparisons='All nine feature families, two budgets and three conditions versus their own development-count-matched common-startup reference: 54 Holm-adjusted cost tests. Representative selections are subsets of those tests.',
        secondary_comparisons='Fixed25, strict-periodic traffic matches, pairwise new-versus-legacy and reference-grid diagnostics are exploratory.',
        diagnostic='Same old fixed amplitude/cost representation, .5/.5 weights and original scales, .35--20 seconds.',
        numerical_resolution='Pilot compares 256-path and 2048-path forecasts on preselected beliefs. Separate risk calibration uses fixed25 assessment trajectories, with no policy retuning.')


def extension_seeds():
    old = json.loads((ROOT/'configs/seeds.json').read_text())
    fresh = [[int(value) for value in child.generate_state(4)] for child in
             np.random.SeedSequence(ASSESSMENT_ENTROPY).spawn(64)]
    forbidden = set(map(tuple, itertools.chain.from_iterable(old.values())))
    forbidden.update(map(tuple, json.loads((ROOT/'configs/excluded_assessment_seeds.json').read_text())))
    assert not forbidden.intersection(map(tuple, fresh))
    return dict(pilot=old['pilot'], development=old['development'], assessment=fresh)


def run_task_trial(config, seed, condition, scales=None, **kwargs):
    with patch.object(simulation, 'SamplingPolicy', TaskSamplingPolicy):
        return simulation.run_trial(config, seed, condition, scales, **kwargs)


def extension_worker(task):
    result = run_task_trial(task['policy'], task['seed'], task['condition'], task['scales'],
        channel=task['channel'], diagnostic_scales=task['diagnostic_scales'] if task['cohort']=='assessment' else None)
    return dict(key=identity(task), task=task, extension_version=EXTENSION_VERSION,
                **result['metrics'])


class TaskFeatureStudy(Study):
    """Reuse the tested scheduler and objective without modifying legacy sources."""
    def __init__(self, directory, workers=4):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.seeds = extension_seeds()
        self.hashes = extension_hashes()
        original = json.loads((ROOT/'configs/frozen_sampling.json').read_text())
        assert numerical_hashes() == original['numerical_sources'], 'Legacy numerical sources changed.'
        self.old_scales = original['scales']
        self.scales = dict(self.old_scales)
        scale_path = self.directory/'feature_scales.json'
        if scale_path.exists():
            self.scales = json.loads(scale_path.read_text())['scales']
        provenance = dict(protocol=extension_protocol(), seeds=self.seeds,
                          numerical_sources=self.hashes,
                          original_frozen_sha256=hashlib.sha256((ROOT/'configs/frozen_sampling.json').read_bytes()).hexdigest())
        manifest = self.directory/'provenance.json'
        if manifest.exists() and json.loads(manifest.read_text()) != provenance:
            raise RuntimeError('Use a new output directory after source or protocol changes.')
        write_json(manifest, provenance)
        self.cache = {}
        checkpoint = self.directory/'checkpoint.jsonl'
        if checkpoint.exists():
            with checkpoint.open(encoding='utf-8') as stream:
                for line in stream:
                    row = json.loads(line)
                    self.cache[row['key']] = row

    def task(self, policy, condition, index, cohort='development', channel='lossless'):
        scales = self.scales if policy['kind'] in ('B','B_task') else {}
        return dict(policy=policy, condition=condition, trial=index+1,
                    seed=self.seeds[cohort][index], cohort=cohort, channel=channel,
                    scales=scales, diagnostic_scales=self.old_scales,
                    study_version=EXTENSION_VERSION)

    def execute_tasks(self, tasks, stage):
        with patch.object(original_study, 'worker', extension_worker), \
             patch.object(original_study, 'numerical_hashes', extension_hashes_for_guard):
            super().execute_tasks(tasks, stage)


def extension_hashes_for_guard():
    # The guard must call the original function rather than its patched name.
    return extension_hashes()


def baseline_pilot(study):
    rates = extension_protocol()['base']['fixed_rates_hz']
    fixed = [dict(kind='fixed', frequency=float(rate)) for rate in rates]
    study.execute(fixed, 8, 'Fixed-rate pilot', cohort='pilot')
    pilot_configs = [dict(kind='B_task', feature=name, boundaries=boundaries,
                         hysteresis=[.25]*3, dwell=25, horizon=10)
        for name, boundaries in zip(TASK_FEATURES, ([.1,.5,2.], [.05,.15,.5], [.05,.3,.8]))]
    natural = {**study.old_scales, **dict.fromkeys(TASK_FEATURES, 1.)}
    previous = study.scales
    study.scales = natural
    try:
        study.execute(pilot_configs, 8, 'New-feature pilot', cohort='pilot')
        rows = []
        for config in fixed+pilot_configs:
            for condition in CONDITIONS:
                outcomes = study.rows(config, 8, condition, cohort='pilot')
                completed = [row for row in outcomes if row['control_cost'] is not None]
                rows.append(dict(policy=config, condition=condition, trials=8,
                    failures=len(outcomes)-len(completed),
                    mean_control_cost=float(np.mean([row['control_cost'] for row in completed])) if completed else None,
                    mean_transmissions=float(np.mean([row['sensor_controller_transmissions'] for row in outcomes]))))
        write_json(study.directory/'pilot_summary.json', rows)
    finally:
        study.scales = previous


def replay_beliefs(trace):
    observer = KalmanEstimate()
    clock = SamplingClock(4.)
    for step in range(len(trace['estimate'])):
        if step:
            observer.predict(float(trace['applied_force'][step-1]))
        if trace['attempt'][step]:
            assert clock.due(step)
            clock.acquire(step)
            observer.correct(trace['measurement'][step])
        if step % 100 == 0:
            np.testing.assert_allclose(observer.state_estimate, trace['estimate'][step], rtol=0, atol=1e-13)
        yield step, observer, clock


def pilot_resolution(study):
    path = study.directory/'risk_resolution_pilot.json'
    if path.exists():
        return
    records = []
    for condition in CONDITIONS:
        result = run_task_trial(dict(kind='fixed', frequency=25.), study.seeds['pilot'][0], condition, record=True)
        selected = set(np.linspace(35, 1950, 24, dtype=int))
        for step, observer, clock in replay_beliefs(result['trace']):
            if step not in selected:
                continue
            for horizon in FORECAST_HORIZONS:
                due = future_acquisitions(clock, step, horizon)
                arguments = (observer.state_estimate, observer.error_covariance,
                             result['trace']['applied_force'][step], due)
                coarse = predicted_violation(*arguments)
                fine = predicted_violation(*arguments, paths=2048)
                records.append(dict(condition=condition, tick=int(step), horizon=int(horizon),
                                    risk=coarse, reference_risk=fine,
                                    absolute_difference=abs(coarse-fine)))
    errors = np.array([row['absolute_difference'] for row in records])
    check = dict(paths=FORECAST_PATHS, reference_paths=2048, cases=len(records),
                 mean_absolute_difference=float(errors.mean()), maximum_absolute_difference=float(errors.max()),
                 passed=bool(errors.mean() <= .03 and errors.max() <= .12), records=records)
    write_json(path, check)
    if not check['passed']:
        raise RuntimeError('Risk numerical resolution requires review before development.')


def calibrate_task_features(study):
    path = study.directory/'feature_scales.json'
    if path.exists():
        return json.loads(path.read_text())
    samples = {name: [] for name in TASK_FEATURES}
    for condition in CONDITIONS:
        for index, seed in enumerate(study.seeds['development']):
            trace = run_task_trial(dict(kind='fixed', frequency=25.), seed, condition, record=True)['trace']
            features = None
            for step, observer, clock in replay_beliefs(trace):
                if features is None:
                    features = [TaskFeature(name, clock, horizon=10) for name in TASK_FEATURES]
                for feature in features:
                    value = feature.update(step*.01, observer.state_estimate,
                                           observer.error_covariance, trace['applied_force'][step])[feature.name]
                    if step >= 35:
                        samples[feature.name].append(value)
            if (index+1) % 8 == 0:
                print(f'Feature calibration: {condition} {index+1}/24', flush=True)
    new_scales = {name: float(max(np.quantile(values, .95), 1e-12)) for name, values in samples.items()}
    study.scales = {**study.old_scales, **new_scales}
    normalized_quantiles = {name: np.quantile(np.asarray(values)/new_scales[name],
                            np.linspace(0, 1, 101)).tolist() for name, values in samples.items()}
    document = dict(scales=study.scales, interval_seconds=[.35,20.], trials_per_condition=24,
                    quantile=.95, risk_horizon_ticks=10,
                    normalized_quantiles=normalized_quantiles)
    write_json(path, document)
    return document


def config_from_point(feature, point):
    boundaries = np.sort(10**(-4+4.9*point[:3]))
    downward = np.maximum.accumulate(boundaries*(1-.75*point[3:6]))
    config = dict(kind='B_task', feature=feature, boundaries=boundaries.tolist(),
                  hysteresis=(1-downward/boundaries).tolist(),
                  dwell=(0,10,20,25,50,100)[min(5,int(point[6]*6))])
    if feature == 'predicted_violation':
        config['horizon'] = FORECAST_HORIZONS[min(2,int(point[7]*3))]
    return config


def task_candidates(calibration):
    candidates = {}
    controls = ((.0001,.0002,.0003),(.01,.1,.5),(.05,.2,.6),
                (.2,.6,1.2),(.6,1.2,2.4),(2.,4.,8.))
    for index, feature in enumerate(TASK_FEATURES):
        points = qmc.Sobol(8, scramble=True, seed=8710+index).random_base2(8)
        configs = [config_from_point(feature, point) for point in points]
        for boundaries in controls:
            configs.append(dict(kind='B_task', feature=feature, boundaries=list(boundaries),
                                hysteresis=[.25]*3, dwell=25,
                                **({'horizon':10} if feature=='predicted_violation' else {})))
        extra = qmc.Sobol(8, scramble=True, seed=8740+index).random_base2(7)
        quantiles = calibration['normalized_quantiles'][feature]
        for point in extra:
            config = config_from_point(feature, point)
            values = np.interp(np.sort(point[:3]), np.linspace(0,1,101), quantiles)
            values = np.maximum(values, .001) * 2**(point[3:6]-.5)
            values.sort()
            values = np.maximum.accumulate(values + np.arange(3)*.0001)
            down = np.maximum.accumulate(values*(1-np.array(config['hysteresis'])))
            config.update(boundaries=values.tolist(), hysteresis=(1-down/values).tolist())
            configs.append(config)
        candidates[feature] = unique(configs)
    return candidates


def local_task_candidates(config):
    points = qmc.Sobol(8, scramble=True, seed=int(identity(config)[:8],16)).random_base2(6)
    choices = [config]
    for point in points:
        candidate = dict(config)
        boundaries = np.sort(np.array(config['boundaries'])*2**(2*(point[:3]-.5)))
        fractions = np.clip(np.array(config['hysteresis'])+(point[3:6]-.5)*.4,0,.85)
        down = np.maximum.accumulate(boundaries*(1-fractions))
        candidate.update(boundaries=boundaries.tolist(), hysteresis=(1-down/boundaries).tolist(),
                         dwell=(0,10,20,25,50,100)[min(5,int(point[6]*6))])
        if config['feature'] == 'predicted_violation':
            candidate['horizon'] = FORECAST_HORIZONS[min(2,int(point[7]*3))]
        choices.append(candidate)
    return unique(choices)


def tune_task_features(study):
    calibration = calibrate_task_features(study)
    old = json.loads((ROOT/'configs/frozen_sampling.json').read_text())
    legacy = {f'{name}_{int(budget)}': old['labels'][f'{name}_{int(budget)}']
              for name in LEGACY_FEATURES for budget in BUDGETS}
    study.execute([dict(kind='fixed',frequency=25.), *legacy.values()],24,
                  'Common development references and frozen legacy policies')
    path = study.directory/'coarse_candidates.json'
    coarse = json.loads(path.read_text()) if path.exists() else task_candidates(calibration)
    write_json(path, coarse)
    study.execute([config for configs in coarse.values() for config in configs],4,
                  'Broad independent feature search')
    shortlist = {name:unique([row['policy'] for budget in BUDGETS
                  for row in study.rank(configs,4,budget)[:8]]) for name,configs in coarse.items()}
    write_json(study.directory/'shortlist.json',shortlist)
    study.execute([config for configs in shortlist.values() for config in configs],12,
                  'Development confirmation')
    local = {name:unique([candidate for budget in BUDGETS
             for leader in study.rank(configs,12,budget)[:2]
             for candidate in local_task_candidates(leader['policy'])])
             for name,configs in shortlist.items()}
    write_json(study.directory/'local_candidates.json',local)
    study.execute([config for configs in local.values() for config in configs],8,
                  'Local threshold and switching refinement')
    finalists = {name:unique([row['policy'] for budget in BUDGETS
                  for row in study.rank(configs,8,budget)[:4]] +
                  [study.rank(shortlist[name],12,budget)[0]['policy'] for budget in BUDGETS])
                  for name,configs in local.items()}
    write_json(study.directory/'final_candidates.json',finalists)
    study.execute([config for configs in finalists.values() for config in configs],24,
                  'Full development selection')
    winners = {name:{str(int(budget)):study.rank(configs,24,budget)[0] for budget in BUDGETS}
               for name,configs in finalists.items()}
    labels = {**legacy, **{f'{name}_{budget}':row['policy']
              for name,budgets in winners.items() for budget,row in budgets.items()}}
    for budget in BUDGETS:
        eligible = [labels[f'{name}_{int(budget)}'] for name in
                    (*original_study.B_FEATURES,*TASK_FEATURES)]
        labels[f'B_selected_{int(budget)}'] = study.rank(eligible,24,budget)[0]['policy']
        labels[f'C_selected_{int(budget)}'] = old['labels'][f'C_selected_{int(budget)}']
    rates = extension_protocol()['base']['fixed_rates_hz']
    for rate in rates:
        labels[f'fixed_{rate:g}'] = dict(kind='fixed',frequency=float(rate))
        labels[f'startup_{rate:g}'] = dict(kind='fixed_startup',frequency=float(rate))
    for label, config in list(labels.items()):
        if config['kind'].startswith('fixed'):
            continue
        for condition in CONDITIONS:
            traffic = float(np.mean([row['sensor_controller_transmissions']
                            for row in study.rows(config,24,condition)]))
            labels[f'matched_{label}_{condition}'] = dict(kind='fixed',frequency=traffic/20)
            labels[f'matched_startup_{label}_{condition}'] = dict(kind='fixed_startup',
                frequency=startup_reference_frequency(traffic))
    frozen = dict(version=EXTENSION_VERSION, labels=labels, selections=winners,
        scales=study.scales, old_scales=study.old_scales, numerical_sources=study.hashes,
        frozen_utc=datetime.now(timezone.utc).isoformat(), assessment_started=False,
        objective='N_reports + N_rate_instructions', budgets_transmissions=list(BUDGETS),
        primary_feature_families=[*LEGACY_FEATURES,*TASK_FEATURES], protocol=extension_protocol())
    freeze = study.directory/'frozen_sampling.json'
    if freeze.exists():
        previous = json.loads(freeze.read_text())
        frozen['frozen_utc'] = previous['frozen_utc']
        if frozen != previous:
            raise RuntimeError('A frozen configuration changed.')
    write_json(freeze,frozen)
    print('New feature configurations frozen before fresh assessment.',flush=True)
    return frozen


def assess_task_features(study,frozen):
    main = [config for label,config in frozen['labels'].items() if not label.startswith('matched_')]
    study.execute(main,64,'Fresh paired assessment of all feature families',cohort='assessment')
    for condition in CONDITIONS:
        references = [config for label,config in frozen['labels'].items()
                      if label.startswith('matched_') and label.endswith('_'+condition)]
        study.execute(references,64,f'Frozen communication matches: {condition}',
                      cohort='assessment',conditions=(condition,))
    write_json(study.directory/'sampling_complete.json',dict(complete=True,trials_per_condition=64,
                                                          conditions=list(CONDITIONS)))
