"""Illustrate one pulse in each allowed interval using the saved assessment seeds."""
import hashlib
from pathlib import Path
from control_experiments import disturbances
from control_experiments.disturbances import generate_forcing as forcing
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def added_intervals(force, background, interval):
    extra = force - background
    active = np.abs(extra) > 1e-10
    edges = np.diff(np.r_[False, active, False].astype(int))
    return [dict(start_seconds=float(start * interval),
                 end_seconds=float(end * interval),
                 added_force_N=float(extra[start]))
            for start, end in zip(np.flatnonzero(edges == 1),
                                  np.flatnonzero(edges == -1))]


def draw(results, output):
    generator_path = Path(disturbances.__file__)
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((results / 'traces' / 'metadata.json').read_text())
    manifest_path = results / 'provenance.json'
    manifest = json.loads(manifest_path.read_text())
    protocol = manifest['protocol']
    interval = protocol.get('base', protocol)['clock_seconds']
    conditions = ('nominal', 'pulses', 'recovery')
    titles = ('(a) Nominal noise', '(b) Random pulses', '(c) Recovery push')
    forces, backgrounds, provenance = {}, {}, {}
    for condition in conditions:
        selected = metadata['conditions'][condition]
        if selected['trial'] != 1:
            raise ValueError('Illustrations must use the first assessment trial.')
        path = results / 'traces' / f'amplitude_cost_350_{condition}.npz'
        with np.load(path) as trace:
            forces[condition] = trace['disturbance'].copy()
        backgrounds[condition] = forcing('nominal', tuple(selected['seed'])).copy()
        np.testing.assert_array_equal(forces[condition],
                                      forcing(condition, tuple(selected['seed'])))
        provenance[condition] = dict(trial=selected['trial'], seed=selected['seed'],
            source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    slots = protocol.get('base', protocol)['disturbance']['pulse_slots_seconds']
    for trial, seed in enumerate(manifest['seeds']['assessment'], start=1):
        pulse_force = forcing('pulses', tuple(seed))
        background = forcing('nominal', tuple(seed))
        pulses = added_intervals(pulse_force, background, interval)
        if len(pulses) == 3 and all(
                start <= pulse['start_seconds'] < pulse['end_seconds'] <= end
                for (start, end), pulse in zip(slots, pulses)):
            forces['pulses'] = pulse_force.copy()
            backgrounds['pulses'] = background.copy()
            provenance['pulses'] = dict(trial=trial, seed=seed,
                source=str(manifest_path),
                sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                reconstruction='Original disturbance generator and saved assessment seed.')
            break
    else:
        raise ValueError('No assessment trial has a pulse in each allowed interval.')
    for condition in conditions:
        provenance[condition]['added_intervals'] = added_intervals(
            forces[condition], backgrounds[condition], interval)
        provenance[condition]['force_sha256'] = disturbances.forcing_hash(forces[condition])
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    figure, axes = plt.subplots(3, 1, figsize=(7.6, 5.2), sharex=True, sharey=True,
                                layout='constrained')
    for axis, condition, title in zip(axes, conditions, titles):
        force = forces[condition]
        time = np.arange(len(force) + 1) * interval
        extra = force - backgrounds[condition]
        active = np.abs(extra) > 1e-10
        edges = np.diff(np.r_[False, active, False].astype(int))
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            axis.axvspan(start * interval, end * interval, color='#B66B35',
                         alpha=.14, linewidth=0)
        axis.axhline(0, color='black', alpha=.15, linewidth=.6)
        axis.step(time, np.r_[force, force[-1]], where='post', color='#315F8A',
                  linewidth=.5, alpha=.85, label='Total external force')
        if condition != 'nominal':
            axis.step(time, np.r_[extra, extra[-1]], where='post',
                      color='#B66B35', linestyle='--', linewidth=1.2,
                      label='Added pulse or push')
        axis.set(title=title, ylabel=r'$d(t)$ (N)', xlim=(0, 20), ylim=(-1.15, 1.15),
                 yticks=(-1, 0, 1))
        axis.set_xticks(np.arange(0, 21, 2))
        axis.grid(axis='x', alpha=.15)
    axes[-1].set_xlabel('Time (s)')
    handles, labels = axes[-1].get_legend_handles_labels()
    handles.append(Patch(facecolor='#B66B35', alpha=.14))
    labels.append('Disturbance interval')
    figure.legend(handles, labels, loc='outside upper center', ncol=3,
                  frameon=False, fontsize=9)
    for extension in ('png', 'svg'):
        figure.savefig(output / f'disturbance_profiles.{extension}', dpi=220)
    plt.close(figure)
    selection = ('Nominal and recovery: first assessment trial. Random pulses: first '
                 'assessment trial with a pulse in each allowed interval, selected '
                 'without using control outcomes.')
    (output / 'disturbance_profiles_metadata.json').write_bytes(
        (json.dumps(dict(selection=selection, controller_interval=interval,
                         pulse_slots_seconds=slots, generator_source=str(generator_path),
                         generator_sha256=hashlib.sha256(generator_path.read_bytes()).hexdigest(),
                         profiles=provenance), indent=2) + '\n').encode('utf-8'))
    print(f"Saved disturbance profiles with random-pulse assessment trial {provenance['pulses']['trial']}.")
