"""Nonlinear cart-pole dynamics and upright linearization in SI units."""
from math import sin, cos
import numpy as np


class CartPole:
    """Physical parameters in SI units, with inertia about the pendulum's center of mass."""

    def __init__(self, cart_mass, pendulum_mass, center_of_mass_distance, pendulum_inertia, gravity=9.81, cart_damping=0.0, pivot_damping=0.0):
        self.cart_mass = cart_mass
        self.pendulum_mass = pendulum_mass
        self.center_of_mass_distance = center_of_mass_distance
        self.pendulum_inertia = pendulum_inertia
        self.gravity = gravity
        self.cart_damping = cart_damping
        self.pivot_damping = pivot_damping

    def state_derivative(self, state, force):
        cart_position, cart_velocity, pendulum_angle, pendulum_angular_velocity = state
        pivot_inertia = self.pendulum_mass * self.center_of_mass_distance ** 2 + self.pendulum_inertia
        angle_sine = sin(pendulum_angle)
        angle_cosine = cos(pendulum_angle)
        cart_friction_force = -self.cart_damping * cart_velocity
        pivot_friction_torque = -self.pivot_damping * pendulum_angular_velocity
        acceleration_numerator = pivot_inertia * (force + cart_friction_force) + pivot_inertia * self.pendulum_mass * self.center_of_mass_distance * pendulum_angular_velocity ** 2 * angle_sine - self.pendulum_mass ** 2 * self.center_of_mass_distance ** 2 * self.gravity * angle_sine * angle_cosine - self.pendulum_mass * self.center_of_mass_distance * angle_cosine * pivot_friction_torque
        acceleration_denominator = pivot_inertia * (self.cart_mass + self.pendulum_mass) - (self.pendulum_mass * self.center_of_mass_distance * angle_cosine) ** 2
        cart_acceleration = acceleration_numerator / acceleration_denominator
        pendulum_angular_acceleration = (self.pendulum_mass * self.center_of_mass_distance * (self.gravity * angle_sine - cart_acceleration * angle_cosine) + pivot_friction_torque) / pivot_inertia
        return [cart_velocity, cart_acceleration, pendulum_angular_velocity, pendulum_angular_acceleration]

    def linearize(self):
        """Return continuous-time state and input matrices at upright equilibrium."""
        mass_distance = self.pendulum_mass * self.center_of_mass_distance
        pivot_inertia = self.pendulum_inertia + self.pendulum_mass * self.center_of_mass_distance ** 2
        mass_matrix = np.array([[self.cart_mass + self.pendulum_mass, mass_distance], [mass_distance, pivot_inertia]])
        state_force_matrix = np.array([[0.0, -self.cart_damping, 0.0, 0.0], [0.0, 0.0, mass_distance * self.gravity, -self.pivot_damping]])
        acceleration_matrix = np.linalg.solve(mass_matrix, state_force_matrix)
        input_accelerations = np.linalg.solve(mass_matrix, [1.0, 0.0])
        state_matrix = np.array([[0.0, 1.0, 0.0, 0.0], acceleration_matrix[0], [0.0, 0.0, 0.0, 1.0], acceleration_matrix[1]])
        input_matrix = np.array([[0.0], [input_accelerations[0]], [0.0], [input_accelerations[1]]])
        return (state_matrix, input_matrix)
