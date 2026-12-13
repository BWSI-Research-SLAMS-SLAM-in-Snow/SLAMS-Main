import numpy as np
from EKF import ExtendedKalmanFilter
from EKFModels import (
    encoder_gyro_state_model,
    encoder_gyro_process_noise_jacobian,
    state_transistion_jacobian,
    measurement_model,
    measurement_jacobian,
)

# Make a fresh filter for this test. "gyro_ekf" is just its variable name.
gyro_ekf = ExtendedKalmanFilter(
    initial_state_estimate=np.array([0.0, 0.0, 0.0]),
    initial_state_covariance=np.eye(3) * 0.1,
    process_noise_covariance=np.eye(2) * 0.01,
    measurement_noise_covariance=np.eye(3) * 0.1,
    state_transition_jacobian=state_transistion_jacobian,
    measurement_jacobian=measurement_jacobian,
    process_noise_jacobian=encoder_gyro_process_noise_jacobian,
    state_model=encoder_gyro_state_model,
    measurement_model=measurement_model,
)

print("Heading variance before:", gyro_ekf.state_estimation_covariance[2, 2])

# Fake readings: 1 m/s forward, turning left at 0.4 rad/s for half a second.
gyro_ekf.predict_state(np.array([1.0, 0.4]), delta_t=0.5)

print("Predicted pose:", gyro_ekf.state_estimate)
print("Heading variance after:", gyro_ekf.state_estimation_covariance[2, 2])

fake_icp_pose = np.array([0.5, 0.0, 0.24])
gyro_ekf.update_state(true_measurement=fake_icp_pose, delta_t=0.5)
print("Heading after ICP correction:", gyro_ekf.state_estimate[2])