import time
import numpy as np

import racecar_core
import racecar_utils as rc_utils

import SLAMICP

from EKF import ExtendedKalmanFilter

from EKFModels import (
    encoder_gyro_state_model,
    encoder_gyro_process_noise_jacobian,
    state_transistion_jacobian,
    measurement_model,
    measurement_jacobian
)


rc = racecar_core.create_racecar()

ekf = None
last_time = None

# Controller velocity approximation.
estimated_v = 0.0

# Wheelbase is not needed for the gyro-based model.
WHEELBASE = 0.225


def start():

    global ekf, last_time, estimated_v

    ekf = ExtendedKalmanFilter(

        initial_state_estimate=np.array([
            0.0,
            0.0,
            0.0
        ]),

        initial_state_covariance=np.diag([
            0.1,
            0.1,
            0.1
        ]),

        # Noise in [velocity, yaw_rate].
        process_noise_covariance=np.diag([
            0.01,
            0.01
        ]),

        # ICP measurement noise in [x, y, theta].
        measurement_noise_covariance=np.diag([
            0.1,
            0.1,
            0.1
        ]),

        state_transition_jacobian=state_transistion_jacobian,

        measurement_jacobian=measurement_jacobian,

        process_noise_jacobian=encoder_gyro_process_noise_jacobian,

        state_model=encoder_gyro_state_model,

        measurement_model=measurement_model
    )

    last_time = time.monotonic()

    estimated_v = 0.0

    rc.drive.set_max_speed(1.0)
    rc.set_update_slow_time(0.5)

    print("EKF initialized.")


def update():

    global last_time, estimated_v

    now = time.monotonic()

    dt = now - last_time
    last_time = now

    if dt <= 0 or dt > 0.5:
        return

    # ----------------------------------
    # 1. Read controller input
    # ----------------------------------

    if rc.controller.get_trigger(
        rc.controller.Trigger.RIGHT
    ) > 0:

        speed = 0.25

    elif rc.controller.get_trigger(
        rc.controller.Trigger.LEFT
    ) > 0:

        speed = -0.25

    else:

        speed = 0.0

    x, _ = rc.controller.get_joystick(
        rc.controller.Joystick.LEFT
    )

    angle = rc_utils.clamp(x, -1, 1)

    rc.drive.set_speed_angle(speed, angle)

    # ----------------------------------
    # 2. Read IMU gyroscope
    # ----------------------------------

    angular_velocity = rc.physics.get_angular_velocity()

    yaw_rate = float(angular_velocity[2])

    # ----------------------------------
    # 3. Predict EKF state
    # ----------------------------------

    # No encoder available.
    # Use commanded speed as approximate velocity.
    #
    # Do NOT integrate raw accelerometer readings here:
    # they include gravity and would introduce drift.

    control = np.array([
        speed,
        yaw_rate
    ])

    ekf.predict_state(control, dt)

    # ----------------------------------
    # 4. Get ICP pose measurement
    # ----------------------------------

    icp_pose = SLAMICP.update(
        rc.lidar.get_samples()
    )

    # ----------------------------------
    # 5. Correct EKF with ICP
    # ----------------------------------

    if icp_pose is not None:

        icp_pose = np.asarray(
            icp_pose,
            dtype=float
        )

        if (
            icp_pose.shape == (3,)
            and np.all(np.isfinite(icp_pose))
        ):

            ekf.update_state(
                true_measurement=icp_pose,
                delta_t=dt
            )

    # ----------------------------------
    # 6. Display estimated pose
    # ----------------------------------

    state = ekf.state_estimate

    print(
        f"EKF | "
        f"x={state[0]:.3f} m | "
        f"y={state[1]:.3f} m | "
        f"theta={np.degrees(state[2]):.2f}° | "
        f"yaw rate={np.degrees(yaw_rate):.2f}°/s"
    )


def update_slow():
    pass


if __name__ == "__main__":

    rc.set_start_update(
        start,
        update,
        update_slow
    )

    rc.go()