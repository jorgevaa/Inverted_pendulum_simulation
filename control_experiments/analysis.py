"""Paired trial statistics and CSV export."""
import csv
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

FIELDS = ('control_cost','state_cost','input_cost','theta_rms','position_rms',
    'angle_estimation_rms','position_estimation_rms','peak_angle','peak_position',
    'saturation_seconds','measurement_attempts','rate_instructions',
    'sensor_controller_transmissions','mean_common_distance','recovery_cost',
    'recovery_censored_seconds')


def mean(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return float(np.mean(values)) if values else None


def summarize(rows):
    return dict(trials=len(rows), failures=sum(row['outcome']!='completed' for row in rows),
        recovered=sum(row.get('recovered',False) for row in rows),
        means={name:mean(rows,name) for name in FIELDS})


@lru_cache(maxsize=8)
def bootstrap_indices(count):
    return np.random.default_rng(184239).integers(0,count,(10000,count))


def paired(rows, reference, field):
    assert [row['task']['seed'] for row in rows] == [row['task']['seed'] for row in reference]
    values=np.asarray([(row[field], ref[field]) for row,ref in zip(rows,reference)
        if row.get(field) is not None and ref.get(field) is not None])
    if not len(values):
        return dict(pairs=0,total_pairs=len(rows),difference=None,percent=None,t95=None,bootstrap_percent95=None,p_value=None)
    actual,baseline=values.T
    differences=actual-baseline
    center=float(differences.mean())
    standard_error=float(differences.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else 0.
    half=float(student_t.ppf(.975,len(values)-1)*standard_error) if len(values)>1 else 0.
    p=float(2*student_t.sf(abs(center/standard_error),len(values)-1)) if standard_error else (1. if center==0 else 0.)
    indices=bootstrap_indices(len(values))
    denominator=baseline[indices].mean(axis=1)
    boot=100*(actual[indices].mean(axis=1)/denominator-1) if np.all(denominator>0) else None
    return dict(pairs=len(values),total_pairs=len(rows),difference=center,t95=[center-half,center+half],
        percent=float(100*(actual.mean()/baseline.mean()-1)) if baseline.mean()>0 else None,
        bootstrap_percent95=np.quantile(boot,[.025,.975]).tolist() if boot is not None else None,p_value=p)


def write_csv(path, records):
    if not records:
        return
    columns=list(dict.fromkeys(name for row in records for name in row))
    with Path(path).open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        for row in records:
            writer.writerow({name:json.dumps(value,sort_keys=True) if isinstance(value,(list,dict)) else value for name,value in row.items()})
