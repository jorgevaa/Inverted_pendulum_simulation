"""Checkpointed development search and frozen, paired assessment."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import itertools
import json
import time
import numpy as np
from scipy.stats import qmc
from .simulation import run_trial
from .features import SemanticFeatures

ROOT = Path(__file__).resolve().parents[1]
from .disturbances import CONDITIONS
B_FEATURES = (*SemanticFeatures.names, 'amplitude_cost')
C_FEATURES = ('query_value', 'innovation_activity')
NUMERICAL_FILES = ('plant.py', 'model.py', 'motion_features.py', 'features.py',
    'forecasting.py', 'policies.py', 'simulation.py', 'disturbances.py')
BUDGETS = (350., 500.)


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def numerical_hashes():
    return {name: hashlib.sha256((ROOT/'control_experiments'/name).read_bytes()).hexdigest() for name in NUMERICAL_FILES}


def seed_manifest():
    path = ROOT/'configs/seeds.json'
    if path.exists():
        return json.loads(path.read_text())
    cohorts = {name: [[int(value) for value in child.generate_state(4)] for child in np.random.SeedSequence(entropy).spawn(count)]
        for name, entropy, count in [('pilot', 20261118001, 8), ('development', 20261118002, 24), ('assessment', 20261118005, 64)]}
    assert not set(map(tuple, cohorts['development'])) & set(map(tuple, cohorts['assessment']))
    write_json(path, cohorts)
    return cohorts


def worker(task):
    result = run_trial(task['policy'], task['seed'], task['condition'], task['scales'],
        channel=task['channel'], diagnostic_scales=task.get('diagnostic_scales') if task['cohort']=='assessment' else None)
    return dict(key=identity(task), task=task, source_epoch=2, **result['metrics'])


class Study:
    def __init__(self, directory, workers=4):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.seeds = seed_manifest()
        self.hashes = numerical_hashes()
        self.scales = json.loads((self.directory/'feature_scales.json').read_text())['scales'] if (self.directory/'feature_scales.json').exists() else {}
        manifest = dict(protocol=json.loads((ROOT/'configs/protocol.json').read_text()), seeds=self.seeds, numerical_sources=self.hashes)
        path = self.directory/'provenance.json'
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise RuntimeError('The numerical sources or protocol differ from this result directory.')
        write_json(path, manifest)
        self.cache = {}
        checkpoint = self.directory/'checkpoint.jsonl'
        if checkpoint.exists():
            for line in checkpoint.read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                self.cache[row['key']] = row

    def task(self, policy, condition, index, cohort='development', channel='lossless'):
        return dict(policy=policy, condition=condition, trial=index+1, seed=self.seeds[cohort][index],
            cohort=cohort, channel=channel, scales=self.scales if policy['kind'] == 'B' else {},
            diagnostic_scales=self.scales)

    def execute(self, policies, count, stage, cohort='development', channels=('lossless',), conditions=CONDITIONS):
        tasks = [self.task(policy, condition, index, cohort, channel)
            for policy, condition, index, channel in itertools.product(unique(policies), conditions, range(count), channels)]
        self.execute_tasks(tasks, stage)

    def execute_tasks(self, tasks, stage):
        todo = {identity(task): task for task in tasks if identity(task) not in self.cache}
        if not todo:
            return
        print(f'{stage}: {len(todo)} new trials', flush=True)
        status = dict(stage=stage, completed=0, total=len(todo), status='running', started_utc=datetime.now(timezone.utc).isoformat())
        write_json(self.directory/'status.json', status)
        started = time.perf_counter()
        with (self.directory/'checkpoint.jsonl').open('a', encoding='utf-8') as checkpoint:
            with ProcessPoolExecutor(max_workers=self.workers) as pool:
                futures = [pool.submit(worker, task) for task in todo.values()]
                for index, future in enumerate(as_completed(futures), 1):
                    row = future.result()
                    self.cache[row['key']] = row
                    checkpoint.write(json.dumps(row, allow_nan=False)+'\n')
                    checkpoint.flush()
                    if index % 48 == 0 or index == len(todo):
                        status.update(completed=index, elapsed_seconds=time.perf_counter()-started)
                        write_json(self.directory/'status.json', status)
                        print(f'{stage}: {index}/{len(todo)}, {status["elapsed_seconds"]:.1f} s', flush=True)
        assert self.hashes == numerical_hashes(), 'Numerical code changed during execution.'

    def rows(self, policy, count, condition, cohort='development', channel='lossless'):
        return [self.cache[identity(self.task(policy, condition, index, cohort, channel))] for index in range(count)]

    def rank(self, policies, count, budget):
        records = []
        baseline = {'kind': 'fixed', 'frequency': 25.}
        for policy in unique(policies):
            costs = []
            traffic = []
            failures = 0
            condition_results = {}
            for condition in CONDITIONS:
                rows = self.rows(policy, count, condition)
                reference = self.rows(baseline, count, condition)
                failures += sum(row['outcome'] != 'completed' for row in rows)
                ratio = None if any(row['control_cost'] is None for row in rows) else float(np.mean([row['control_cost'] for row in rows])/np.mean([row['control_cost'] for row in reference]))
                messages = float(np.mean([row['sensor_controller_transmissions'] for row in rows]))
                traffic.append(messages)
                if ratio is not None:
                    costs.append(ratio)
                condition_results[condition] = dict(J_ratio=ratio, transmissions=messages)
            mean_transmissions = float(np.mean(traffic))
            violation = max(0., mean_transmissions/budget-1)
            records.append(dict(policy=policy, trials=count, mean_J_ratio=float(np.mean(costs)) if len(costs) == 3 else None,
                mean_transmissions=mean_transmissions, failures=failures, feasible=failures == 0 and violation < 1e-12,
                budget=budget, violation=violation, conditions=condition_results))
        return sorted(records, key=lambda row: (not row['feasible'], row['failures'], row['violation'],
            row['mean_J_ratio'] if row['mean_J_ratio'] is not None else float('inf'), row['mean_transmissions']))


def unique(policies):
    return list({identity(policy): policy for policy in policies}.values())


def startup_reference_frequency(transmissions):
    """Match a development transmission budget with a preloaded, state-independent calendar."""
    from .policies import SamplingClock
    desired_count = int(round(transmissions))

    def count(frequency):
        clock = SamplingClock(4.)
        reports = 0
        for step in range(2000):
            if clock.due(step):
                clock.acquire(step)
                reports += 1
            if step == 35:
                clock.change(100/frequency,step)
        return reports

    def boundary(reports):
        lower, upper = 1., 100.
        for _ in range(45):
            middle = (lower+upper)/2
            if count(middle) < reports:
                lower = middle
            else:
                upper = middle
        return (lower+upper)/2

    # Avoid an arbitrary fractional-clock phase when a natural rate already
    # supplies the requested count with the shared initialization calendar.
    grid = json.loads((ROOT/'configs/protocol.json').read_text())['fixed_rates_hz']
    candidates = [float(rate) for rate in grid if count(float(rate)) == desired_count]
    if candidates:
        return min(candidates,key=lambda rate:abs(rate-transmissions/20))
    return (boundary(desired_count)+boundary(desired_count+1))/2


def calibrate(study):
    path = study.directory/'feature_scales.json'
    if path.exists():
        return
    samples = {name: [] for name in SemanticFeatures.names}
    seed = study.seeds['development']
    for condition in CONDITIONS:
        for trial_seed in seed:
            trace = run_trial({'kind': 'fixed', 'frequency': 25.}, trial_seed, condition, record=True)['trace']
            extractor = SemanticFeatures(SemanticFeatures.names)
            for step in range(2000):
                if step:
                    extractor.predict(trace['applied_force'][step-1])
                if trace['success'][step]:
                    extractor.receive(trace['measurement'][step])
                raw = extractor.update(step*.01, np.asarray(trace['estimate'][step]),
                    np.diag(trace['covariance_diagonal'][step]), trace['applied_force'][step])
                if step >= 35:
                    for name in samples:
                        samples[name].append(raw[name])
    scales = {name: float(max(np.quantile(values, .95), 1e-12)) for name, values in samples.items()}
    write_json(path, dict(scales=scales, trials_per_condition=24, conditions=list(CONDITIONS),
        interval_seconds=[.35, 20.], quantile=.95, diagnostic_only=False,
        normalization_uses_development_only=True,
        description='Features replay only actually received fixed25 observations and known inputs. Fixed policies do not require these feature calculations online.'))
    study.scales = scales
    print('Feature scales calibrated on development traces.', flush=True)


def threshold_config(feature, point):
    lower, upper = (-4., .9) if feature != 'innovation_activity' else (.001, np.log10(64))
    boundaries = 10**np.sort(lower+(upper-lower)*point[:3])
    fractions = .75*point[3:6]
    downward = np.maximum.accumulate(boundaries*(1-fractions))
    fractions = 1-downward/boundaries
    dwell = (0, 10, 20, 25, 50, 100)[min(5, int(point[6]*6))]
    config = dict(kind='C_activity' if feature == 'innovation_activity' else 'B',
        boundaries=boundaries.tolist(), hysteresis=fractions.tolist(), dwell=dwell)
    if config['kind'] == 'B':
        config['feature'] = feature
        if feature == 'amplitude_cost':
            config['weight'] = (.25, .5, .75)[min(2, int(point[7]*3))]
    else:
        config.update(tau=(.05,.2,.8)[min(2,int(point[7]*3))], adaptation=.5)
    return config


def candidate_search():
    saved = ROOT/'configs/search_candidates.json'
    if saved.exists():
        return json.loads(saved.read_text())
    candidates = {}
    for index, feature in enumerate((*B_FEATURES, 'innovation_activity')):
        points = qmc.Sobol(8, scramble=True, seed=1710+index).random_base2(8)
        configs = [threshold_config(feature, point) for point in points]
        # Explicit broad controls supplement the space-filling search.
        for boundaries in ((.0001,.0002,.0003),(.01,.1,.5),(.05,.2,.6),(.2,.6,1.2),(.6,1.2,2.4),(2.,4.,8.)):
            config = dict(kind='B', feature=feature, boundaries=list(boundaries), hysteresis=[.25]*3, dwell=25)
            if feature == 'innovation_activity':
                config = dict(kind='C_activity', boundaries=[1+10*x for x in boundaries], hysteresis=[.25]*3, dwell=25, tau=.2, adaptation=.5)
            configs.append(config)
        candidates[feature] = unique(configs)
    points = qmc.Sobol(7, scramble=True, seed=1750).random_base2(8)
    candidates['query_value'] = [dict(kind='C_query', threshold=float(10**(-7+6*point[0])),
        tau=(.05,.2,.8)[min(2,int(point[1]*3))], adaptation=(.1,.5)[int(point[2]*2)],
        dwell=(0,10,25,50,100)[min(4,int(point[3]*5))], log_hysteresis=(0.,.15,.3,.5)[min(3,int(point[4]*4))],
        horizon=(10,20,30)[min(2,int(point[5]*3))]) for point in points]
    return candidates


def local_search(config):
    points = qmc.Sobol(8, scramble=True, seed=int(identity(config)[:8], 16)).random_base2(6)
    choices = [config]
    for point in points:
        candidate = dict(config)
        if config['kind'] in ('B', 'C_activity'):
            boundaries = np.array(config['boundaries'])*2**(2*(point[:3]-.5))
            boundaries.sort()
            fractions = np.clip(np.array(config['hysteresis'])+(point[3:6]-.5)*.4, 0., .85)
            down = np.maximum.accumulate(boundaries*(1-fractions))
            candidate.update(boundaries=boundaries.tolist(), hysteresis=(1-down/boundaries).tolist())
            if config.get('feature') == 'amplitude_cost':
                candidate['weight'] = (.25,.5,.75)[min(2,int(point[7]*3))]
        else:
            parameter = 'threshold'
            candidate[parameter] = float(config[parameter]*2**(2*(point[0]-.5)))
        candidate['dwell'] = (0,10,20,25,50,100)[min(5,int(point[6]*6))]
        choices.append(candidate)
    return unique(choices)


def tune(study):
    calibrate(study)
    baseline = {'kind': 'fixed', 'frequency': 25.}
    study.execute([baseline], 24, 'Development fixed25 references')
    coarse_path = study.directory/'coarse_candidates.json'
    if coarse_path.exists():
        coarse = json.loads(coarse_path.read_text())
    else:
        coarse = candidate_search()
        for row in study.cache.values():
            task = row['task']
            policy = task['policy']
            if task['cohort'] != 'development' or task['channel'] != 'lossless':
                continue
            feature = policy.get('feature') if policy['kind'] == 'B' else {'C_activity':'innovation_activity','C_query':'query_value'}.get(policy['kind'])
            if feature in coarse:
                coarse[feature].append(policy)
        coarse = {name: unique(configs) for name, configs in coarse.items()}
    write_json(study.directory/'reuse_screen.json', dict(candidates={name:len(configs) for name,configs in coarse.items()}, objective='equal transmission counts'))
    write_json(study.directory/'coarse_candidates.json', coarse)
    study.execute([policy for family in coarse.values() for policy in family], 4, 'Broad per-feature search')
    shortlist = {feature: unique([row['policy'] for budget in BUDGETS for row in study.rank(configs,4,budget)[:8]]) for feature, configs in coarse.items()}
    study.execute([policy for family in shortlist.values() for policy in family], 12, 'Development confirmation')
    local = {feature: unique([policy for budget in BUDGETS for best in study.rank(configs,12,budget)[:2] for policy in local_search(best['policy'])])
        for feature, configs in shortlist.items()}
    write_json(study.directory/'local_candidates.json', local)
    study.execute([policy for family in local.values() for policy in family], 8, 'Fine threshold and switching search')
    finalists = {feature: unique([row['policy'] for budget in BUDGETS for row in study.rank(configs,8,budget)[:4]]) for feature, configs in local.items()}
    # Keep the previously confirmed leaders eligible for full confirmation.
    # A new eight-trial screen should not discard a strong twelve-trial result.
    for feature, configs in shortlist.items():
        incumbents = [study.rank(configs,12,budget)[0]['policy'] for budget in BUDGETS]
        finalists[feature] = unique(finalists[feature]+incumbents)
    write_json(study.directory/'final_candidates.json',finalists)
    study.execute([policy for family in finalists.values() for policy in family],24,'Full development selection')
    winners = {feature: {str(int(budget)): study.rank(configs,24,budget)[0] for budget in BUDGETS} for feature, configs in finalists.items()}
    labels = {feature+'_'+budget: row['policy'] for feature, budgets in winners.items() for budget, row in budgets.items()}
    for family, names in (('B', B_FEATURES), ('C', C_FEATURES)):
        for budget in BUDGETS:
            best = min((winners[name][str(int(budget))] for name in names), key=lambda row:(not row['feasible'],row['violation'],row['mean_J_ratio']))
            labels[family+'_selected_'+str(int(budget))] = best['policy']
    fixed_rates = json.loads((ROOT/'configs/protocol.json').read_text())['fixed_rates_hz']
    labels.update({f'fixed_{rate:g}': {'kind':'fixed','frequency':float(rate)} for rate in fixed_rates})
    # References are fixed from DEVELOPMENT communication, not assessment J.
    for label, policy in list(labels.items()):
        if policy['kind'] == 'fixed':
            continue
        for condition in CONDITIONS:
            rows = study.rows(policy,24,condition)
            frequency = float(np.mean([row['sensor_controller_transmissions'] for row in rows])/20)
            labels['matched_'+label+'_'+condition] = {'kind':'fixed','frequency':frequency}
            labels['matched_startup_'+label+'_'+condition] = {'kind':'fixed_startup',
                'frequency':startup_reference_frequency(float(np.mean([row['sensor_controller_transmissions'] for row in rows])))}
    labels.update({f'startup_{rate:g}': {'kind':'fixed_startup','frequency':float(rate)} for rate in fixed_rates})
    frozen = dict(labels=labels, selections=winners, scales=study.scales, numerical_sources=study.hashes,
        frozen_utc=datetime.now(timezone.utc).isoformat(), tuning_conditions=list(CONDITIONS), assessment_started=False, objective='N_reports + N_rate_instructions', budgets_transmissions=list(BUDGETS), decision_timing=dict(B='100 Hz', C='after acquisitions'),
        selection_method='Two twelve-trial leaders per feature/budget receive local refinement. Four local finalists plus confirmed incumbents receive all 24 development trials. Equal-count pooled budgets and no development failures.')
    path = study.directory/'frozen_sampling.json'
    if path.exists():
        previous = json.loads(path.read_text())
        frozen['frozen_utc'] = previous['frozen_utc']
        assert frozen == previous
    write_json(path, frozen)
    print('Sampling configurations frozen before assessment.', flush=True)
    return frozen
