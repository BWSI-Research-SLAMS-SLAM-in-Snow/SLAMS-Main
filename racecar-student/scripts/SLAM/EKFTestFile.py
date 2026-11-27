import numpy as np
from EKF import ExtendedKalmanFilter

from EKFModels import (state_model, state_transistion_jacobian, measurement_model, measurement_jacobian, process_noise_jacobian)

ekf = ExtendedKalmanFilter(initial_state_estimate=np.array(starting_pose), 
initial_state_covariance=np.eye(3) * 0.01, 
process_noise_covariance=np.zeros((2,2)), 
measurement_noise_covariance=np.eye(3) * 0.01, 
state_transition_jacobian=state_transistion_jacobian, 
measurement_jacobian=measurement_jacobian, 
process_noise_jacobian=process_noise_jacobian, 
state_model=state_model, 
measurement_model=measurement_model)

ekf.predict_state(control_input, delta_t)
print("Predicted State Estimate:", ekf.state_estimate)