"""Task-region features and a causal, joint-trajectory risk forecast."""
from functools import lru_cache
import math
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from .model import CLOCK, make_model, gain_and_posterior
from .policies import SamplingPolicy


POSITION_TOLERANCE = .02
ANGLE_TOLERANCE = .01
TASK_FEATURES = ('task_exceedance', 'violation_duration', 'predicted_violation')
FORECAST_HORIZONS = (5, 10, 20)
FORECAST_PATHS = 256
FORECAST_SEED = 8619031


def exceedance(mean):
    """Maximum relative position/angle exceedance, zero in the task region."""
    return max(0., abs(float(mean[0])) / POSITION_TOLERANCE - 1.,
               abs(float(mean[2])) / ANGLE_TOLERANCE - 1.)


@lru_cache(maxsize=24)
def forecast_draws(horizon, paths=FORECAST_PATHS, seed=FORECAST_SEED):
    """Fixed scrambled Sobol normal draws preserve joint path dependence.

    These draws belong to the forecasting algorithm, never to the physical
    disturbance or measurement-noise streams. They remain fixed in all trials.
    """
    if paths < 2 or paths & (paths - 1):
        raise ValueError('Forecast path count must be a power of two.')
    uniforms = qmc.Sobol(4 + 3 * horizon, scramble=True, seed=seed).random_base2(
        int(math.log2(paths)))
    normals = ndtri(np.clip(uniforms, 1e-12, 1-1e-12))
    initial = normals[:, :4].copy()
    process = normals[:, 4:4+horizon].copy()
    measurement = normals[:, 4+horizon:].reshape(paths, horizon, 2).copy()
    for array in (initial, process, measurement):
        array.flags.writeable = False
    return initial, process, measurement


def future_acquisitions(clock, step, horizon):
    """Future reports if the currently installed calendar is left unchanged."""
    exact = clock.exact_next
    deadline = clock.next
    due = np.zeros(horizon, dtype=bool)
    for offset in range(1, horizon + 1):
        tick = step + offset
        if deadline == tick:
            due[offset-1] = True
            exact += clock.period
            deadline = max(tick+1, int(math.ceil(exact-1e-10)))
    return due


def predicted_violation(mean, covariance, applied_force, acquisitions, *,
                        paths=FORECAST_PATHS, seed=FORECAST_SEED,
                        position_tolerance=POSITION_TOLERANCE,
                        angle_tolerance=ANGLE_TOLERANCE):
    """Probability of any future task-region crossing on the 10 ms grid.

    True-state particles begin in the controller's Gaussian state belief.
    Controller estimates initially equal the available posterior mean.
    Each trajectory propagates its own future measurements, Kalman corrections,
    estimated-state LQR commands and force saturation. The predictor is linear,
    uses nominal white-force uncertainty, and cannot anticipate hidden pulses.
    The actual simulated plant and actual controller are never modified here.
    """
    acquisitions = np.asarray(acquisitions, dtype=bool)
    horizon = len(acquisitions)
    if horizon < 1:
        raise ValueError('A nonempty forecast horizon is required.')
    model = make_model()
    initial, process_draws, measurement_draws = forecast_draws(horizon, paths, seed)
    covariance = np.asarray(covariance, dtype=float)
    symmetric = (covariance + covariance.T) / 2
    try:
        root = np.linalg.cholesky(symmetric + 1e-15*np.eye(4))
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(symmetric)
        if np.min(values) < -1e-10:
            raise ValueError('Invalid state-belief covariance.')
        root = vectors * np.sqrt(np.maximum(values, 0.))
    actual = np.asarray(mean)[None, :] + initial @ root.T
    estimates = np.broadcast_to(mean, (paths, 4)).copy()
    p = symmetric.copy()
    force = np.full(paths, float(applied_force))
    crossed = np.zeros(paths, dtype=bool)
    b = model.b
    gain_vector = model.gain.ravel()
    for offset, acquired in enumerate(acquisitions):
        actual = actual @ model.a.T + (force + .1*process_draws[:, offset])[:, None]*b
        estimates = estimates @ model.a.T + force[:, None]*b
        p = model.a @ p @ model.a.T + model.process
        crossed |= ((np.abs(actual[:, 0]) > position_tolerance) |
                    (np.abs(actual[:, 2]) > angle_tolerance))
        if np.all(crossed):
            return 1.
        if acquired:
            gain, p = gain_and_posterior(p, model.measurement)
            observations = actual[:, (0, 2)] + measurement_draws[:, offset]*model.noise_stds
            residual = observations - estimates[:, (0, 2)]
            estimates += residual @ gain.T
        force = np.clip(-(estimates @ gain_vector), -model.force_limit, model.force_limit)
    return float(np.mean(crossed))


class TaskFeature:
    """Controller-side feature interface compatible with the standing policy."""
    def __init__(self, name, clock, horizon=10):
        if name not in TASK_FEATURES:
            raise ValueError(name)
        self.selected = (name,)
        self.name = name
        self.clock = clock
        self.horizon = int(horizon)
        self.entry = None
        self.last_time = None

    def predict(self, applied_force):
        pass

    def receive(self, measurement):
        pass

    def update(self, time, mean, covariance, applied_force):
        if self.last_time is not None and time <= self.last_time:
            raise ValueError('Feature times must increase.')
        self.last_time = time
        if self.name == 'task_exceedance':
            value = exceedance(mean)
        elif self.name == 'violation_duration':
            outside = exceedance(mean) > 0.
            if not outside:
                self.entry = None
                value = 0.
            else:
                if self.entry is None:
                    self.entry = time
                value = time-self.entry
        else:
            step = int(round(time/CLOCK))
            acquisitions = future_acquisitions(self.clock, step, self.horizon)
            value = predicted_violation(mean, covariance, applied_force, acquisitions)
        return {self.name: float(value)}


class TaskSamplingPolicy(SamplingPolicy):
    """Reuse the existing rate switching, dwell and instruction accounting."""
    def __init__(self, config, scales):
        if config['kind'] != 'B_task':
            super().__init__(config, scales)
            return
        # Initialize the shared clock without constructing an unrelated feature.
        super().__init__({'kind': 'fixed_startup', 'frequency': 25.}, scales)
        self.config = config
        self.kind = 'B'
        name = config['feature']
        self.feature = TaskFeature(name, self.clock, config.get('horizon', 10))
        self.scales = np.array([scales[name]])
        self.weights = np.ones(1)
