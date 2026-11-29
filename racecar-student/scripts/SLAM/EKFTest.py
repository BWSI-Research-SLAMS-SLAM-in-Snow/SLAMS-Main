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
    encoder_gyro_state_model, encoder_gyro_process_noise_jacobian
)

rc = racecar_core.create_racecar()
WHEELBASE = 0.225
ekf = None
last_time = None
estimated_v = 0.0
mag_start = None
filtered_yaw = 0.0

def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))

def start():
    global ekf, last_time, estimated_v, mag_start, filtered_yaw
    ekf = ExtendedKalmanFilter(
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

    last_time = time.time()
    rc.drive.set_max_speed(1.0)
    rc.set_update_slow_time(0.5)
    estimated_v = 0.0
    mag_start = None
    filtered_yaw = 0.0



def update():
    global last_time, estimated_v, mag_start, filtered_yaw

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

    forward_accel = float(rc.physics.get_linear_acceleration()[0]) #m/s^2
    old_v = estimated_v
    estimated_v = old_v + forward_accel * dt

    v_for_prediction = (old_v + estimated_v) / 2.0
    yaw_rate = float(rc.physics.get_angular_velocity()[2])
    control = np.array([v_for_prediction, yaw_rate])
    ekf.predict_state(control, dt)

    filtered_yaw = wrap_angle(filtered_yaw + yaw_rate * dt)

    mag = rc.physics.get_magnetic_field()
    mx, my = float(mag[0]), float(mag[1])

    if np.isfinite(mx) and np.isfinite(my) and np.hypot(mx, my) > 0:
        compass_heading = np.arctan2(-my, mx) #matching the heading of the racecar documentation

        if mag_start is None:
            mag_start = compass_heading
        
        mag_yaw = wrap_angle(compass_heading - mag_start)
        compass_difference = wrap_angle(mag_yaw - filtered_yaw)
        filtered_yaw = wrap_angle(filtered_yaw + 0.10 * compass_difference)
        predicted_yaw = ekf.state_estimate[2]
        difference = wrap_angle(mag_yaw - predicted_yaw)

        print(f"Compass: {np.degrees(mag_yaw):.1f}° | "
            f"Complementary: {np.degrees(filtered_yaw):.1f}° | "
            f"EKF before ICP: {np.degrees(predicted_yaw):.1f}°")

    icp_pose = SLAMICP.update(rc.lidar.get_samples())
    if icp_pose is not None:                                          
        ekf.update_state(true_measurement=np.array(icp_pose), delta_t=dt)                                    

def update_slow():
    pass


if __name__ == "__main__":
    rc.set_start_update(start, update, update_slow)
    rc.go()