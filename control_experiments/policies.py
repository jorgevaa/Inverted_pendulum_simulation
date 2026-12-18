"""Standing sampling policies and actuator-command scheduling."""
import math
import numpy as np
from .model import make_model
from .features import SemanticFeatures
from .forecasting import (MeasurementBelief, Parameters, prospective_gap)

NORMAL_RATES = (15., 20., 25., 50.)


class SamplingClock:
    """Fractional periods use a cumulative ceil-rounded acquisition calendar."""
    def __init__(self, period):
        if not np.isfinite(period) or period < 1:
            raise ValueError('Sampling period must be at least one control tick.')
        self.period = float(period)
        self.exact_next = 0.
        self.next = 0
        self.last = None

    def due(self, step):
        return self.next == step

    def acquire(self, step):
        self.last = step
        self.exact_next += self.period
        self.next = max(step+1, int(math.ceil(self.exact_next-1e-10)))

    def change(self, period, step):
        self.period = float(period)
        deadline = float(self.last)+self.period
        # A rate change can arrive after its nominal deadline. Start a fresh
        # phase at the first available slot instead of catching up old slots.
        self.exact_next = float(step+1) if math.ceil(deadline-1e-10) <= step else deadline
        self.next = max(step+1, int(math.ceil(self.exact_next-1e-10)))


class SamplingPolicy:
    def __init__(self, config, scales):
        self.config = config
        self.kind = config['kind']
        self.clock = SamplingClock(100/config['frequency']) if self.kind == 'fixed' else SamplingClock(4.)
        self.instructions = []
        self.last_instruction = 0
        self.score = np.nan
        self.raw_features = {}
        self.feature = None
        self.belief = None
        if self.kind == 'B':
            names = ('amplitude_uniform', 'stage_cost') if config['feature'] == 'amplitude_cost' else (config['feature'],)
            self.feature = SemanticFeatures(names)
            self.scales = np.array([scales[name] for name in names])
            weight = config.get('weight', .5)
            self.weights = np.array([weight, 1-weight]) if len(names) == 2 else np.ones(1)
        elif self.kind.startswith('C_'):
            model = make_model()
            initial_covariance = np.diag(np.array([.05, .2, .1, .5])**2)
            self.belief = MeasurementBelief(Parameters(config.get('tau', .2), .05, config.get('adaptation', .5)), np.zeros(4), initial_covariance)

    def predict(self, applied_force):
        if self.feature is not None:
            self.feature.predict(applied_force)
        if self.belief is not None:
            self.belief.predict(applied_force)

    def receive(self, step, measurement):
        if self.feature is not None:
            self.feature.receive(measurement)
        if self.belief is not None:
            self.belief.receive(step, measurement)

    def change(self, period, step, reason, override=False):
        if abs(period-self.clock.period) < 1e-10:
            return
        if not override and step-self.last_instruction < self.config.get('dwell', 25):
            return
        previous = self.clock.period
        self.clock.change(period, step)
        self.last_instruction = step
        self.instructions.append((step, previous, float(period), reason))

    def guard(self, step, last_success):
        if self.kind.startswith('fixed') or step < 35 or self.clock.due(step):
            return
        age = step if last_success is None else step-last_success
        if age < 20 or self.clock.period <= 1.+1e-10:
            return
        previous = self.clock.period
        earliest = max(step, int(math.ceil(self.clock.last+1.-1e-10)))
        self.clock.period = 1.
        self.clock.exact_next = float(earliest)
        self.clock.next = earliest
        self.last_instruction = step
        self.instructions.append((step, previous, 1., 'silence_guard'))

    def select(self, step, acquired, last_success, observer, controller, applied_force):
        if self.kind == 'fixed':
            return
        if self.kind == 'fixed_startup':
            if step == 35:
                self.clock.change(100/self.config['frequency'],step)
            return
        if self.kind == 'B':
            self.raw_features = self.feature.update(step*.01, observer.state_estimate, observer.error_covariance, applied_force)
            normalized = np.array([self.raw_features[name] for name in self.feature.selected])/self.scales
            self.score = float(np.sqrt(self.weights @ normalized**2))
        if step < 35:
            return
        if self.kind == 'B' or self.kind == 'C_activity':
            if self.kind == 'C_activity':
                if not acquired:
                    return
                self.score = float(self.belief.inflation)
            boundaries = np.array(self.config['boundaries'])
            downward = boundaries*(1-np.array(self.config['hysteresis']))
            index = int(np.argmin(abs(100/np.array(NORMAL_RATES)-self.clock.period)))
            while index < 3 and self.score >= boundaries[index]:
                index += 1
            while index > 0 and self.score < downward[index-1]:
                index -= 1
            self.change(100/NORMAL_RATES[index], step, 'semantic')
        elif acquired and self.kind == 'C_query':
            age = None if last_success is None else step-last_success
            gap = prospective_gap(observer, self.belief, controller, 5., self.config['threshold'], 2, 20, age,
                self.config.get('horizon', 10), 5)
            periods = 100/np.array(NORMAL_RATES)
            target = float(periods[np.argmin(abs(np.log(periods/gap)))])
            self.score = float(gap)
            if abs(math.log(target/self.clock.period)) > self.config.get('log_hysteresis', .15):
                self.change(target, step, 'semantic')
