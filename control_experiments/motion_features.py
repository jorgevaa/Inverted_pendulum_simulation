"""Causal time-window features of the controller angle estimate."""
from collections import deque
from dataclasses import asdict, dataclass
from math import hypot, isfinite, sqrt
import numpy as np


@dataclass(frozen=True)
class FeatureSettings:
    window: float = 0.25
    trend_window: float = 0.1
    amplitude_scale: float = 0.01
    growth_scale: float = 0.02
    growth_weight: float = 1.0
    weighting: str = 'rectangular'
    time_constant: float = 0.05
    amplitude_weight: float = 1.0

    def __post_init__(self):
        if self.weighting not in ('rectangular', 'exponential'):
            raise ValueError('Feature weighting must be rectangular or exponential.')
        if any((not isfinite(value) or value <= 0 for name, value in asdict(self).items() if name not in ('amplitude_weight', 'growth_weight', 'weighting'))):
            raise ValueError('Feature windows and scales must be finite and positive.')
        if any((not isfinite(value) or value < 0 for value in (self.amplitude_weight, self.growth_weight))):
            raise ValueError('Feature weights must be finite and nonnegative.')
        if self.amplitude_weight == self.growth_weight == 0:
            raise ValueError('At least one feature weight must be positive.')


@dataclass(frozen=True)
class MotionFeatures:
    amplitude: float
    growth: float
    deviation: float
    ready: bool


class PoleMotionFeatures:
    """Time-window RMS angle and a backward difference of that magnitude.

    Squared angle is integrated by a causal trapezoidal approximation, optionally
    weighted by exp((sample_time - time) / time_constant) within the window. Growth
    compares A(t) with A(t-trend_window); startup uses available history only.
    Nonnegative amplitude/growth weights select A-only, positive-G-only or their
    Euclidean combination without changing the underlying A/G calculation.
    Full-window readiness is separate from the numerical startup values.
    """

    def __init__(self, settings=None):
        self.settings = settings or FeatureSettings()
        self.angle_energy = deque()
        self.amplitudes = deque()
        self.first_time = None
        self.last_time = None

    @staticmethod
    def _trim(points, left):
        while len(points) > 1 and points[1][0] <= left:
            points.popleft()

    def update(self, time, estimated_angle):
        if not isfinite(time) or time < 0 or (not isfinite(estimated_angle)):
            raise ValueError('Feature time and angle must be finite; time must be nonnegative.')
        if self.last_time is not None and time <= self.last_time:
            raise ValueError('Feature times must be strictly increasing.')
        if self.first_time is None:
            self.first_time = time
        self.last_time = time
        self.angle_energy.append((time, estimated_angle ** 2))
        left = max(self.first_time, time - self.settings.window)
        self._trim(self.angle_energy, left)
        times, energy = np.asarray(self.angle_energy).T
        if time == left:
            amplitude = abs(estimated_angle)
        else:
            boundary = float(np.interp(left, times, energy))
            selected = times > left
            values = np.r_[boundary, energy[selected]]
            stamps = np.r_[left, times[selected]]
            if self.settings.weighting == 'exponential':
                weights = np.exp((stamps - time) / self.settings.time_constant)
                integral = np.trapezoid(values * weights, stamps)
                normalisation = np.trapezoid(weights, stamps)
            else:
                integral = np.trapezoid(values, stamps)
                normalisation = time - left
            amplitude = sqrt(max(0.0, float(integral / normalisation)))
        self.amplitudes.append((time, amplitude))
        trend_left = max(self.first_time, time - self.settings.trend_window)
        self._trim(self.amplitudes, trend_left)
        times, values = np.asarray(self.amplitudes).T
        previous = float(np.interp(trend_left, times, values))
        growth = (amplitude - previous) / (time - trend_left) if time > trend_left else 0.0
        deviation = hypot(self.settings.amplitude_weight * amplitude / self.settings.amplitude_scale, self.settings.growth_weight * max(0.0, growth) / self.settings.growth_scale)
        ready = time - self.first_time + 1e-12 >= self.settings.window + self.settings.trend_window
        return MotionFeatures(amplitude, growth, deviation, ready)
