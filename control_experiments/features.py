"""Task-relevant semantic features computed from controller information."""
import numpy as np
from .model import CLOCK, SETTINGS
from .motion_features import FeatureSettings, PoleMotionFeatures


class SemanticFeatures:
    names = ('amplitude_uniform', 'amplitude_recent', 'stage_cost')

    def __init__(self, names):
        self.selected = tuple(names)
        if any(name not in self.names for name in self.selected):
            raise ValueError('Unknown semantic feature.')
        self.uniform = PoleMotionFeatures(FeatureSettings(growth_weight=0.)) if 'amplitude_uniform' in names else None
        self.recent = PoleMotionFeatures(FeatureSettings(weighting='exponential', growth_weight=0.)) if 'amplitude_recent' in names else None
        self.stage_average = None

    def predict(self, applied_force):
        pass

    def receive(self, measurement):
        pass

    def update(self, time, mean, covariance, applied_force):
        values = {}
        if self.uniform is not None:
            values['amplitude_uniform'] = self.uniform.update(time, float(mean[2])).amplitude
        if self.recent is not None:
            values['amplitude_recent'] = self.recent.update(time, float(mean[2])).amplitude
        if 'stage_cost' in self.selected:
            instant = float(np.array(SETTINGS.state_cost_weights) @ (mean**2 + np.diag(covariance))
                + SETTINGS.force_cost_weight * applied_force**2)
            retention = np.exp(-CLOCK / .05)
            self.stage_average = instant if self.stage_average is None else retention*self.stage_average + (1-retention)*instant
            values['stage_cost'] = self.stage_average
        return values
