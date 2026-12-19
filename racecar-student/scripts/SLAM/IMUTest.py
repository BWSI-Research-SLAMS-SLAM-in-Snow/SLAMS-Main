import sys

sys.path.insert(1, "../../library")

import racecar_core
import racecar_utils as rc_utils
import SLAMICP
import math

rc = racecar_core.create_racecar()


def start():
    rc.drive.set_max_speed(1.0)
    rc.set_update_slow_time(0.5)


def update():
    a = rc.physics.get_linear_acceleration()
    w = rc.physics.get_angular_velocity()
    mag = rc.physics.get_magnetic_field()
    mag_yaw = math.degrees(math.atan2(-mag[1], mag[0]))
    print(f"Forward A: {a[0]} | Sideways A: {a[1]} | Vertical A: {a[2]} | Roll Vel: {w[0]} | Pitch Vel: {w[1]} | Yaw Vel: {w[2]} | Mag Yaw: {mag_yaw}")


def update_slow():
    pass


if __name__ == "__main__":
    rc.set_start_update(start, update, update_slow)
    rc.go()