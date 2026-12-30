import math
import numpy as np


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


# State: [x, y, theta]
# Control: [forward_velocity, yaw_rate]


def encoder_gyro_state_model(state_estimate, control_input, delta_t):

    x, y, theta = state_estimate
    v, yaw_rate = control_input

    distance = v * delta_t
    heading_change = yaw_rate * delta_t

    return np.array([
        x + distance * math.cos(theta),
        y + distance * math.sin(theta),
        wrap_angle(theta + heading_change)
    ])


def state_transistion_jacobian(
    state_estimate,
    control_input,
    delta_t,
    **kwargs
):

    x, y, theta = state_estimate
    v, yaw_rate = control_input

    return np.array([
        [1.0, 0.0, -v * math.sin(theta) * delta_t],
        [0.0, 1.0,  v * math.cos(theta) * delta_t],
        [0.0, 0.0,  1.0]
    ])


def encoder_gyro_process_noise_jacobian(
    state_estimate,
    control_input,
    delta_t,
    **kwargs
):

    _, _, theta = state_estimate

    return np.array([
        [math.cos(theta) * delta_t, 0.0],
        [math.sin(theta) * delta_t, 0.0],
        [0.0, delta_t]
    ])


def measurement_model(state_estimate, delta_time, **kwargs):

    # ICP directly measures x, y, and theta.
    return state_estimate[:3].copy()


def measurement_jacobian(
    state_estimate,
    delta_t,
    **kwargs
):

    return np.eye(3)


# Retained utility functions from your original models.

def steering_model(control_angle):
    return 0.53 * control_angle


def velocity_model(ang_vel, w_rad=0.0325):
    return ang_vel * w_rad


# Original bicycle-model functions retained if needed later.

def state_model(state_estimate, control_input, delta_t, wheelbase=0.22):

    x, y, theta = state_estimate
    v, sigma = control_input

    return np.array([
        x + v * math.cos(theta) * delta_t,
        y + v * math.sin(theta) * delta_t,
        wrap_angle(
            theta + (v / wheelbase) * math.tan(sigma) * delta_t
        )
    ])


def process_noise_jacobian(
    state_estimate,
    control_input,
    delta_t,
    wheelbase=0.22
):

    x, y, theta = state_estimate
    v, sigma = control_input

    return np.array([
        [math.cos(theta) * delta_t, 0.0],
        [math.sin(theta) * delta_t, 0.0],
        [
            math.tan(sigma) / wheelbase * delta_t,
            v / (wheelbase * math.cos(sigma) ** 2) * delta_t
        ]
    ])