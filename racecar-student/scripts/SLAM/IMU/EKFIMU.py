import numpy as np


def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


class ExtendedKalmanFilter:

    def __init__(
        self,
        initial_state_estimate,
        initial_state_covariance,
        process_noise_covariance,
        measurement_noise_covariance,
        state_transition_jacobian,
        measurement_jacobian,
        process_noise_jacobian,
        state_model,
        measurement_model
    ):

        self.state_estimate = initial_state_estimate.copy()
        self.state_estimation_covariance = initial_state_covariance.copy()

        self.process_noise_covariance = process_noise_covariance.copy()
        self.measurement_noise_covariance = measurement_noise_covariance.copy()

        self.state_transition_jacobian = state_transition_jacobian
        self.measurement_jacobian = measurement_jacobian
        self.process_noise_jacobian = process_noise_jacobian

        self.state_model = state_model
        self.measurement_model = measurement_model

        self.kalman_gain = None

    def predict_state(self, control_input, delta_t, **kwargs):

        old_state = self.state_estimate.copy()

        predicted_state = self.state_model(
            old_state,
            control_input,
            delta_t,
            **kwargs
        )

        F = self.state_transition_jacobian(
            old_state,
            control_input,
            delta_t,
            **kwargs
        )

        G = self.process_noise_jacobian(
            old_state,
            control_input,
            delta_t,
            **kwargs
        )

        P = self.state_estimation_covariance
        Q = self.process_noise_covariance

        self.state_estimate = predicted_state

        # Normalize heading.
        self.state_estimate[2] = wrap_angle(
            self.state_estimate[2]
        )

        # Covariance prediction.
        self.state_estimation_covariance = (
            F @ P @ F.T
            + G @ Q @ G.T
        )

        # Maintain numerical symmetry.
        self.state_estimation_covariance = (
            self.state_estimation_covariance
            + self.state_estimation_covariance.T
        ) / 2.0

    def update_state(self, true_measurement, delta_t, **kwargs):

        predicted_measurement = self.measurement_model(
            self.state_estimate,
            delta_t,
            **kwargs
        )

        innovation = true_measurement - predicted_measurement

        # Heading innovation must wrap around +/- pi.
        innovation[2] = wrap_angle(innovation[2])

        H = self.measurement_jacobian(
            self.state_estimate,
            delta_t,
            **kwargs
        )

        P = self.state_estimation_covariance
        R = self.measurement_noise_covariance

        I = np.eye(len(self.state_estimate))

        S = H @ P @ H.T + R

        # Kalman gain without explicitly calculating inverse.
        self.kalman_gain = np.linalg.solve(
            S.T,
            (P @ H.T).T
        ).T

        self.state_estimate += self.kalman_gain @ innovation

        self.state_estimate[2] = wrap_angle(
            self.state_estimate[2]
        )

        # Joseph-form covariance update.
        L = I - self.kalman_gain @ H

        self.state_estimation_covariance = (
            L @ P @ L.T
            + self.kalman_gain @ R @ self.kalman_gain.T
        )

        self.state_estimation_covariance = (
            self.state_estimation_covariance
            + self.state_estimation_covariance.T
        ) / 2.0