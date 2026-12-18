"""Nonlinear-plant settings and the common output-feedback LQR controller."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete
from .plant import CartPole


@dataclass(frozen=True)
class PhysicalSettings:
    cart_mass: float = 1.0
    pendulum_mass: float = 0.2
    pendulum_length: float = 0.6
    cart_damping: float = 0.1
    pivot_damping: float = 0.001
    gravity: float = 9.81
    maximum_force: float = 5.0
    state_cost_weights: tuple = (25.0, 4.0, 100.0, 1.0)
    force_cost_weight: float = 1.0
    initial_estimator_standard_deviations: tuple = (0.05, 0.2, 0.1, 0.5)

    def plant_parameters(self):
        return dict(cart_mass=self.cart_mass, pendulum_mass=self.pendulum_mass,
            center_of_mass_distance=self.pendulum_length / 2,
            pendulum_inertia=self.pendulum_mass * self.pendulum_length**2 / 12,
            cart_damping=self.cart_damping, pivot_damping=self.pivot_damping,
            gravity=self.gravity)


SETTINGS = PhysicalSettings()
CLOCK = 0.01
INTEGRATION_STEP = 0.001


@dataclass
class LinearModel:
    a: np.ndarray
    b: np.ndarray
    gain: np.ndarray
    q: np.ndarray
    process: np.ndarray
    measurement: np.ndarray
    noise_stds: np.ndarray
    force_limit: float
    observation: np.ndarray


@lru_cache(maxsize=1)
def make_model():
    plant = CartPole(**SETTINGS.plant_parameters())
    a, b = plant.linearize()
    a, b, _, _, _ = cont2discrete((a, b, np.eye(4), np.zeros((4, 1))), CLOCK)
    q = np.diag(SETTINGS.state_cost_weights)
    riccati = solve_discrete_are(a, b, q, np.array([[SETTINGS.force_cost_weight]]))
    gain = np.linalg.solve(SETTINGS.force_cost_weight + b.T @ riccati @ b, b.T @ riccati @ a)
    noise = np.array([.002, .002])
    return LinearModel(a, b[:, 0], gain, q, .01 * (b @ b.T),
        np.diag(noise**2), noise, SETTINGS.maximum_force, np.eye(4)[[0, 2]])


def gain_and_posterior(covariance, measurement, observation=None):
    observation = make_model().observation if observation is None else observation
    projected = covariance @ observation.T
    innovation_covariance = observation @ projected + measurement
    gain = np.linalg.solve(innovation_covariance, projected.swapaxes(-1, -2)).swapaxes(-1, -2)
    residual = np.eye(covariance.shape[-1]) - gain @ observation
    posterior = residual @ covariance @ residual.swapaxes(-1, -2) + gain @ measurement @ gain.swapaxes(-1, -2)
    return gain, (posterior + posterior.swapaxes(-1, -2)) / 2


class KalmanEstimate:
    def __init__(self):
        model = make_model()
        self.state_matrix = model.a
        self.input_matrix = model.b[:, None]
        self.process_noise_covariance = model.process
        self.state_estimate = np.zeros(4)
        self.error_covariance = np.diag(np.array(SETTINGS.initial_estimator_standard_deviations)**2)

    def predict(self, applied_force):
        self.state_estimate = self.state_matrix @ self.state_estimate + self.input_matrix[:, 0] * applied_force
        self.error_covariance = self.state_matrix @ self.error_covariance @ self.state_matrix.T + self.process_noise_covariance

    def correct(self, measurement):
        gain, posterior = gain_and_posterior(self.error_covariance, make_model().measurement)
        self.state_estimate += gain @ (measurement - make_model().observation @ self.state_estimate)
        self.error_covariance = posterior


class FixedLQR:
    def __init__(self):
        self.gain_matrix = make_model().gain

    def compute_force(self, estimate, committed_forces=None):
        return -(self.gain_matrix @ estimate).item()


def rk4_interval(plant, state, applied_force, disturbance):
    """Ten unchanged 1 ms RK4 steps and left-interval task-cost increments."""
    values = state.tolist()
    total_force = float(applied_force + disturbance)
    state_cost = input_cost = angle_square = position_square = 0.0
    failure = None
    q_position, q_velocity, q_angle, q_angular_velocity = SETTINGS.state_cost_weights
    for substep in range(10):
        p, velocity, theta, angular_velocity = values
        state_cost += .001 * (q_position*p*p + q_velocity*velocity*velocity + q_angle*theta*theta + q_angular_velocity*angular_velocity*angular_velocity)
        input_cost += .001 * SETTINGS.force_cost_weight * applied_force**2
        angle_square += .001 * theta**2
        position_square += .001 * p**2
        k1 = plant.state_derivative(values, total_force)
        k2 = plant.state_derivative([v + .0005*k for v, k in zip(values, k1)], total_force)
        k3 = plant.state_derivative([v + .0005*k for v, k in zip(values, k2)], total_force)
        k4 = plant.state_derivative([v + .001*k for v, k in zip(values, k3)], total_force)
        values = [v + .001*(a + 2*b + 2*c + d)/6 for v, a, b, c, d in zip(values, k1, k2, k3, k4)]
        if abs(values[0]) > .5:
            failure = 'cart_position'
        elif abs(values[2]) > .35:
            failure = 'pendulum_angle'
        if failure:
            break
    return np.array(values), state_cost, input_cost, angle_square, position_square, failure, substep+1
