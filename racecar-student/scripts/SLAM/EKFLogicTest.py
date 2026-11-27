import numpy as np
from EKF import ExtendedKalmanFilter
from EKFModels import (
    state_model, state_transistion_jacobian,
    measurement_model, measurement_jacobian,
    process_noise_jacobian,
)

ekf = ExtendedKalmanFilter(
    initial_state_estimate=np.array([0.0, 0.0, 0.0]),
    initial_state_covariance=np.eye(3) * 0.1,      # note: 0.1, not 0.01
    process_noise_covariance=np.eye(2) * 0.01,     # MUST be nonzero
    measurement_noise_covariance=np.eye(3) * 0.1,
    state_transition_jacobian=state_transistion_jacobian,
    measurement_jacobian=measurement_jacobian,
    process_noise_jacobian=process_noise_jacobian,
    state_model=state_model,
    measurement_model=measurement_model,
)

# --- Predict: drive straight at 0.25 m/s for 10 ticks of 0.1 s ---
for i in range(10):
    ekf.predict_state(np.array([0.25, 0.0]), 0.1, wheelbase=0.20)

print("after straight drive:", ekf.state_estimate)

for i in range(10):
    ekf.predict_state(np.array([0.25, 0.2]), 0.1, wheelbase=0.20)

print("after turning:", ekf.state_estimate)