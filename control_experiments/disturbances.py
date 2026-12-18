"""Clock-indexed disturbances, hidden from every resource policy."""
from functools import lru_cache
import hashlib
import numpy as np

CONDITIONS = ('nominal', 'pulses', 'recovery')
RECOVERY_START = 500
RECOVERY_END = 550
RECOVERY_FORCE = .8


@lru_cache(maxsize=2048)
def generate_forcing(condition, seed):
    force = .1 * np.random.default_rng(seed[1]).normal(size=2000)
    generator = np.random.default_rng(np.random.SeedSequence(seed[2]))
    if condition == 'nominal':
        return force
    if condition == 'pulses':
        count = int(generator.integers(1, 4))
        for slot in sorted(generator.choice(3, size=count, replace=False)):
            first, last = ((400, 900), (900, 1400), (1400, 1900))[slot]
            duration = int(generator.integers(30, 151))
            start = int(generator.integers(first, last-duration+1))
            force[start:start+duration] += float(generator.uniform(.1, .4)*generator.choice([-1, 1]))
        return force
    if condition == 'recovery':
        sign = float(generator.choice([-1, 1]))
        force[RECOVERY_START:RECOVERY_END] += sign*RECOVERY_FORCE
        return force
    raise ValueError(f'Unknown disturbance condition: {condition}')


def forcing_hash(values):
    return hashlib.sha256(np.asarray(values, dtype='<f8').tobytes()).hexdigest()


def recovery_metrics(states, complete):
    """First post-push 0.5 s residence inside |p|<=2 cm, |theta|<=0.01 rad.

    Uses true states on the 10 ms evaluation grid, never policy information.
    A later departure is allowed, so this is an operational recovery measure,
    not a deterministic settling or invariance guarantee.
    """
    states = np.asarray(states)
    segment = states[RECOVERY_END:]
    if len(segment) == 0:
        return dict(recovered=False, recovery_seconds=None, recovery_censored_seconds=14.5,
            recovery_peak_position=None, recovery_peak_angle=None)
    inside = (np.abs(segment[:, 0]) <= .02) & (np.abs(segment[:, 2]) <= .01)
    residence = np.convolve(inside.astype(int), np.ones(50, dtype=int), mode='valid') if len(inside) >= 50 else np.empty(0)
    entries = np.flatnonzero(residence == 50)
    recovered = bool(complete and len(entries))
    return dict(recovered=recovered, recovery_seconds=float(entries[0]*.01) if recovered else None,
        recovery_censored_seconds=float(entries[0]*.01) if recovered else 14.5,
        recovery_peak_position=float(np.max(np.abs(segment[:, 0]))),
        recovery_peak_angle=float(np.max(np.abs(segment[:, 2]))))
