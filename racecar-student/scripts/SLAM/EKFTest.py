import sys, time

sys.path.insert(1, "../../library")

import racecar_core
import racecar_utils as rc_utils
import numpy as np
import SLAMICP

from EKF import ExtendedKalmanFilter
from EKFModels import (
    state_model, state_transistion_jacobian,
    measurement_model, measurement_jacobian,
    process_noise_jacobian, steering_model,
)

rc = racecar_core.create_racecar()
WHEELBASE = 0.225
ekf = None
last_time = None

def start():
    global ekf, last_time
    ekf = ExtendedKalmanFilter(
        initial_state_estimate=np.array([0.0, 0.0, 0.0]),
        initial_state_covariance=np.eye(3) * 0.1,
        process_noise_covariance=np.eye(2) * 0.01,
        measurement_noise_covariance=np.eye(3) * 0.1,
        state_transition_jacobian=state_transistion_jacobian,
        measurement_jacobian=measurement_jacobian,
        process_noise_jacobian=process_noise_jacobian,
        state_model=state_model,
        measurement_model=measurement_model,
    )

    last_time = time.time()
    rc.drive.set_max_speed(1.0)
    rc.set_update_slow_time(0.5)


def update():
    global last_time

    now = time.time()
    dt = now - last_time
    last_time = now
    if dt <= 0 or dt > 0.5:
        return

    if rc.controller.get_trigger(rc.controller.Trigger.RIGHT) > 0:
        speed = 0.25
    elif rc.controller.get_trigger(rc.controller.Trigger.LEFT) > 0:
        speed = -0.25
    else:
        speed = 0.0

    x, _ = rc.controller.get_joystick(rc.controller.Joystick.LEFT)

    angle = rc_utils.clamp(x,-1,1)

    rc.drive.set_speed_angle(speed, angle)

    control = np.array([speed, steering_model(angle)])

    # --- predict only ---
    ekf.predict_state(control, dt, wheelbase=WHEELBASE)

    # --- ICP just for display ---
    icp_pose = SLAMICP.update(rc.lidar.get_samples())

    print("EKF:", np.round(ekf.state_estimate, 2),
          "ICP:", None if icp_pose is None else np.round(icp_pose, 2))


def update_slow():
    pass


if __name__ == "__main__":
    rc.set_start_update(start, update, update_slow)
    rc.go()