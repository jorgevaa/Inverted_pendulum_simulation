"""Serial per-decision timing on the first pulse trial."""
import os
import json
import platform
import sys
from importlib.metadata import version
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from . import simulation
from .analysis import write_csv
from .cost_matching import LABELS
from .study import write_json
from .task_features import TaskSamplingPolicy
from .task_feature_study import run_task_trial


def benchmark(study,frozen):
    path=study.directory/'runtime_summary.json'
    if path.exists():
        if not (study.directory/'runtime_summary.csv').exists():
            results = json.loads(path.read_text(encoding='utf-8'))['results']
            write_csv(study.directory/'runtime_summary.csv',
                      [dict(label=label, **row) for label, row in results.items()])
        return
    results={}
    write_json(study.directory/'status.json',dict(stage='Serial execution-time benchmark',
               completed=0,total=len(LABELS),status='running'))
    for label in LABELS:
        config=frozen['labels'][label]
        run_task_trial(config,study.seeds['assessment'][0],'pulses',study.scales)
        decision_times=[]
        totals=[]
        for repeat in range(3):
            instances=[]
            def factory(*args,**kwargs):
                policy=TaskSamplingPolicy(*args,**kwargs)
                policy.auxiliary_ns=0
                for method_name in ('predict','receive','guard'):
                    method=getattr(policy,method_name)
                    def measured(*args,_method=method,**kwargs):
                        started=perf_counter_ns()
                        result=_method(*args,**kwargs)
                        policy.auxiliary_ns += perf_counter_ns()-started
                        return result
                    setattr(policy,method_name,measured)
                instances.append(policy)
                return policy
            with patch.object(simulation,'SamplingPolicy',factory):
                result=simulation.run_trial(config,study.seeds['assessment'][0],'pulses',
                                             study.scales,timing=True)
            samples=result['timing_ns']['sampling']
            decision_times.extend(samples)
            totals.append((sum(samples)/1e6,instances[0].auxiliary_ns/1e6,len(samples)))
        decisions=float(np.mean([row[0] for row in totals]))
        auxiliary=float(np.mean([row[1] for row in totals]))
        results[label]=dict(decision_median_us=float(np.median(decision_times)/1e3),
            decision_p95_us=float(np.quantile(decision_times,.95)/1e3),
            decision_calls=totals[0][2],decision_total_ms=decisions,
            resource_auxiliary_total_ms=auxiliary,resource_total_ms=decisions+auxiliary)
        print(f'Execution benchmark: {label}',flush=True)
        write_json(study.directory/'status.json',dict(stage='Serial execution-time benchmark',
                   completed=len(results),total=len(LABELS),status='running'))
    for label, row in results.items():
        budget = label.rsplit('_', 1)[1]
        baseline = results[f'amplitude_uniform_{budget}']['decision_median_us']
        row['relative_median'] = row['decision_median_us'] / baseline
    write_csv(study.directory/'runtime_summary.csv',[dict(label=label,**row) for label,row in results.items()])
    write_json(path,dict(repetitions=3,condition='pulses',trial=1,
        protocol='Serial, worker processes finished, caches warmed, original timing convention.',
        host=dict(platform=platform.platform(),processor=platform.processor(),logical_processors=os.cpu_count(),
                  python=sys.version.split()[0],numpy=version('numpy'),scipy=version('scipy')),
        results=results))
