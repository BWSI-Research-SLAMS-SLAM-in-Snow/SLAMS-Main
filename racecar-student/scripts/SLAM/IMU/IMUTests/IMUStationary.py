#!/usr/bin/env python3

import time
import board
import adafruit_bno055


def collect_readings(sensor, duration=10):
    accel_readings = []
    orientation_readings = []

    print(f"\nCollecting data for {duration} seconds...")
    print("Keep the car COMPLETELY STILL.")

    start = time.time()

    while time.time() - start < duration:
        accel = sensor.acceleration
        euler = sensor.euler

        if (
            accel is not None
            and euler is not None
            and all(v is not None for v in accel)
            and all(v is not None for v in euler)
        ):
            # Adafruit Euler order: heading, roll, pitch.
            heading, roll, pitch = euler

            accel_readings.append(accel)
            orientation_readings.append((roll, pitch))

        time.sleep(0.05)

    if not accel_readings:
        print("ERROR: No valid readings collected.")
        return None

    accel_avg = [
        sum(sample[i] for sample in accel_readings) / len(accel_readings)
        for i in range(3)
    ]

    orientation_avg = [
        sum(sample[i] for sample in orientation_readings)
        / len(orientation_readings)
        for i in range(2)
    ]

    print(f"\nSamples collected: {len(accel_readings)}")

    print("\nAccelerometer averages:")
    print(f"Forward:  {accel_avg[0]:.4f} m/s²")
    print(f"Sideways: {accel_avg[1]:.4f} m/s²")
    print(f"Vertical: {accel_avg[2]:.4f} m/s²")

    print("\nOrientation averages:")
    print(f"Roll:  {orientation_avg[0]:.4f} degrees")
    print(f"Pitch: {orientation_avg[1]:.4f} degrees")

    return accel_avg, orientation_avg


def main():
    i2c = board.I2C()
    sensor = adafruit_bno055.BNO055_I2C(i2c)

    # Apply the successful calibration.
    sensor.mode = adafruit_bno055.CONFIG_MODE
    time.sleep(0.025)

    sensor.offsets_accelerometer = (2, -16, -35)
    sensor.offsets_gyroscope = (0, -3, 2)
    sensor.offsets_magnetometer = (326, -53, 198)

    sensor.radius_accelerometer = 1000
    sensor.radius_magnetometer = 773

    sensor.mode = adafruit_bno055.NDOF_MODE
    time.sleep(1)

    print("\n======================================")
    print("       BNO055 STATIONARY TEST")
    print("======================================")

    input(
        "\n1. Put the car on the same flat surface, "
        "in its ORIGINAL orientation.\n"
        "2. Make sure it is completely stationary.\n"
        "Press ENTER when ready..."
    )

    original = collect_readings(sensor)

    input(
        "\nNow rotate the car 180 DEGREES around its "
        "VERTICAL axis.\n"
        "Keep it on the SAME surface, then let it settle.\n"
        "Press ENTER when ready..."
    )

    rotated = collect_readings(sensor)

    if original is None or rotated is None:
        print("\nTest failed: missing readings.")
        return

    print("\n======================================")
    print("             COMPARISON")
    print("======================================")

    axes = ["Forward", "Sideways", "Vertical"]

    for i in range(3):
        print(
            f"{axes[i]:8s}: "
            f"Original = {original[0][i]:8.4f} | "
            f"Rotated = {rotated[0][i]:8.4f} | "
            f"Difference = {rotated[0][i] - original[0][i]:8.4f}"
        )

    print("\nOrientation comparison:")

    for i, axis in enumerate(["Roll", "Pitch"]):
        print(
            f"{axis:8s}: "
            f"Original = {original[1][i]:8.4f}° | "
            f"Rotated = {rotated[1][i]:8.4f}°"
        )

    print("\nTest complete.")


if __name__ == "__main__":
    main()