"""Linear-Gaussian forecasts used only for resource decisions.

The physical plant remains nonlinear and force limited. Forecast branches
share future reference observations, not an executed reporting backbone.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy.linalg import solve_discrete_are
from .model import SETTINGS, make_model, gain_and_posterior

@dataclass(frozen=True)
class Parameters:
    correlation_time: float = 0.2
    force_std: float = 0.2
    adaptation_time: float = 0.5

@lru_cache(maxsize=64)
def matrices(correlation_time):
    model = make_model()
    a, b, k = (model.a, model.b, model.gain)
    rho = math.exp(-0.01 / correlation_time)
    augmented = np.zeros((5, 5))
    augmented[:4, :4] = a
    augmented[:4, 4] = b
    augmented[4, 4] = rho
    transition = np.zeros((9, 9))
    transition[:4, :4] = a
    transition[:4, 4:8] = -b[:, None] @ k
    transition[:4, 8] = b
    transition[4:8, 4:8] = a - b[:, None] @ k
    transition[8, 8] = rho
    stage = np.zeros((9, 9))
    stage[:4, :4] = 0.01 * model.q
    stage[4:8, 4:8] = 0.01 * SETTINGS.force_cost_weight * k.T @ k
    terminal = np.zeros((9, 9))
    terminal[:4, :4] = 0.01 * solve_discrete_are(a, b[:, None], model.q, np.array([[SETTINGS.force_cost_weight]]))
    costs = {0: terminal}
    for h in range(1, 11):
        costs[h] = stage + transition.T @ costs[h - 1] @ transition
    return (model, augmented, rho, costs)

class DisturbanceBelief:

    def __init__(self, parameters, initial_mean, initial_covariance):
        self.parameters = parameters
        self.model, self.transition, self.rho, self.costs = matrices(parameters.correlation_time)
        self.mean = np.r_[initial_mean, 0.0]
        self.covariance = np.zeros((5, 5))
        self.covariance[:4, :4] = initial_covariance
        self.covariance[4, 4] = parameters.force_std ** 2
        self.inflation = 1.0
        self.last_received = None
        self.last_nis = None

    def predict(self, applied_force):
        self.mean = self.transition @ self.mean
        self.mean[:4] += self.model.b * applied_force
        noise = np.zeros((5, 5))
        noise[:4, :4] = self.model.process * self.inflation
        noise[4, 4] = self.parameters.force_std ** 2 * (1 - self.rho ** 2) * self.inflation
        self.covariance = self.transition @ self.covariance @ self.transition.T + noise
        self.covariance = (self.covariance + self.covariance.T) / 2

    def receive(self, step, measurement):
        observation = np.column_stack((self.model.observation, np.zeros(2)))
        innovation = np.asarray(measurement) - observation @ self.mean
        projection = self.covariance @ observation.T
        projected = observation @ projection + self.model.measurement
        gain = np.linalg.solve(projected, projection.T).T
        nis = max(0.0, float(innovation @ np.linalg.solve(projected, innovation)) / 2)
        self.mean += gain @ innovation
        transform = np.eye(5)
        transform -= gain @ observation
        self.covariance = transform @ self.covariance @ transform.T + gain @ self.model.measurement @ gain.T
        self.covariance = (self.covariance + self.covariance.T) / 2
        elapsed = 0.01 if self.last_received is None else 0.01 * (step - self.last_received)
        weight = -math.expm1(-elapsed / self.parameters.adaptation_time)
        self.inflation = float(np.clip((1 - weight) * self.inflation + weight * nis, 1.0, 100.0))
        self.last_received = step
        self.last_nis = nis

@lru_cache(maxsize=64)
def setup(tau, force_std):
    model, augmented, rho, _ = matrices(tau)
    a, b, k = (model.a, model.b[:, None], model.gain)
    f = np.zeros((9, 9))
    f[:4, :4] = a
    f[:4, 4:8] = -b @ k
    f[:4, 8] = model.b
    f[4:8, 4:8] = a - b @ k
    f[8, 8] = rho
    q = np.zeros((9, 9))
    q[:4, :4] = 0.01 * model.q
    q[4:8, 4:8] = 0.01 * SETTINGS.force_cost_weight * k.T @ k
    terminal = np.zeros((9, 9))
    terminal[:4, :4] = 0.01 * solve_discrete_are(a, b, model.q, np.array([[SETTINGS.force_cost_weight]]))
    w = np.zeros((9, 9))
    w[:4, :4] = model.process
    w[8, 8] = force_std ** 2 * (1 - rho ** 2)
    return (model, f, q, terminal, w)

def joint_belief(aux_mean, aux_covariance, controller_mean):
    mean = np.r_[aux_mean[:4], controller_mean, aux_mean[4]]
    covariance = np.zeros((9, 9))
    indices = [0, 1, 2, 3, 8]
    covariance[np.ix_(indices, indices)] = aux_covariance
    return (mean, covariance)

@lru_cache(maxsize=512)
def block(tau, std, length):
    model, f, q, terminal, w = setup(tau, std)
    fp = np.eye(9)
    g = np.zeros((9, 9))
    ws = np.zeros((9, 9))
    constant = 0.0
    ap = np.eye(4)
    pn = np.zeros((4, 4))
    for _ in range(length):
        g += fp.T @ q @ fp
        constant += float(np.sum(q * ws.T))
        ws = f @ ws @ f.T + w
        fp = f @ fp
        pn = model.a @ pn @ model.a.T + model.process
        ap = model.a @ ap
    return (fp, g, ws, constant, ap, pn)

def observe(moment, p, measurement, probability=1.0):
    gain, posterior = gain_and_posterior(p, measurement)
    shape = p.shape[:-2]
    u = np.broadcast_to(np.eye(9), shape + (9, 9)).copy()
    correction = gain @ make_model().observation
    u[..., 4:8, :4] = correction
    u[..., 4:8, 4:8] -= correction
    noise = np.zeros(shape + (9, 9))
    noise[..., 4:8, 4:8] = gain @ measurement @ np.swapaxes(gain, -1, -2)
    corrected = u @ moment @ np.swapaxes(u, -1, -2) + noise
    return ((1 - probability) * moment + probability * corrected, (1 - probability) * p + probability * posterior)

def propagate(moment, p, tau, std, length, inflation):
    fp, g, ws, c, ap, pn = block(tau, std, length)
    cost = np.einsum('ij,...ji->...', g, moment) + inflation * c
    return (fp @ moment @ fp.T + inflation * ws, ap @ p @ ap.T + pn, cost)

def value(aux_mean, aux_cov, inflation, controller_mean, controller_cov, tau=0.05, std=0.05, horizon=10, reference=5):
    model, _, _, terminal, _ = setup(tau, std)
    mean, cov = joint_belief(aux_mean, aux_cov, controller_mean)
    moment = np.repeat((cov + np.outer(mean, mean))[None, :, :], 2, axis=0)
    p = np.repeat(controller_cov[None, :, :], 2, axis=0)
    moment[1], p[1] = observe(moment[1], p[1], model.measurement)
    costs = np.zeros(2)
    time = 0
    while time < horizon:
        if time:
            moment, p = observe(moment, p, model.measurement)
        n = min(reference, horizon - time)
        moment, p, cost = propagate(moment, p, tau, std, n, inflation)
        costs += cost
        time += n
    costs += np.einsum('ij,bji->b', terminal, moment)
    return float(costs[0] - costs[1])

class MeasurementBelief(DisturbanceBelief):

    def score(self, mean, covariance, horizon=10, reference=5):
        p = self.parameters
        return value(self.mean, self.covariance, self.inflation, mean, covariance, p.correlation_time, p.force_std, horizon, reference)

    def copy(self):
        out = object.__new__(MeasurementBelief)
        out.__dict__ = self.__dict__.copy()
        out.mean = self.mean.copy()
        out.covariance = self.covariance.copy()
        return out

def prospective_gap(observer, belief, controller, limit, threshold, minimum, maximum, age, horizon=10, reference=5, nominal=False):
    """Predict the next measurement request using no future measurements/truth.

    Between acquisitions, the physical estimator, commands and auxiliary belief
    evolve deterministically from currently available information. Planning is
    therefore equivalent to repeated causal checks with fixed actuation.
    """
    mean = observer.state_estimate.copy()
    p = observer.error_covariance.copy()
    aux = None if nominal else belief.copy()
    for gap in range(1, maximum + 1):
        u = float(np.clip(controller.compute_force(mean, np.empty(0)), -limit, limit))
        mean = observer.state_matrix @ mean + observer.input_matrix[:, 0] * u
        p = observer.state_matrix @ p @ observer.state_matrix.T + observer.process_noise_covariance
        if aux is not None:
            aux.predict(u)
        if gap < minimum:
            continue
        if age is None or age + gap >= maximum:
            return gap
        if aux is None:
            ac = np.zeros((5, 5))
            ac[:4, :4] = p
            s = value(np.r_[mean, 0.0], ac, 1.0, mean, p, std=0.0, horizon=horizon, reference=reference)
        else:
            s = aux.score(mean, p, horizon, reference)
        if s > threshold:
            return gap
    return maximum
