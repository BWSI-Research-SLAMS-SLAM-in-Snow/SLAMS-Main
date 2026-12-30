import time
import board
import adafruit_bno055

# Initialize I2C and sensor
i2c = board.I2C()
sensor = adafruit_bno055.BNO055_I2C(i2c)

# Explicitly set the board to NDOF (9-DOF Fusion) mode
sensor.mode = adafruit_bno055.NDOF_MODE
time.sleep(0.1)  # Brief pause to allow mode switch to settle

print(f"Sensor active in Fusion Mode (Mode ID: {hex(sensor.mode)})")
print("Move the BNO055 until all calibration values reach 3:")
print("1. Hold still (Gyro) | 2. Figure-8 (Mag) | 3. 6 standing positions (Accel)\n")

try:
    while True:
        sys, gyro, accel, mag = sensor.calibration_status
        print(f"Sys: {sys} | Gyro: {gyro} | Accel: {accel} | Mag: {mag}", end="\r")

        if sys == 3 and gyro == 3 and accel == 3 and mag == 3:
            print("\n\nFull calibration achieved! Copy and paste these lines into your ROS node:\n")
            print("-" * 60)
            print(f"sensor.mode = adafruit_bno055.NDOF_MODE")
            print(f"sensor.offsets_accelerometer = {sensor.offsets_accelerometer}")
            print(f"sensor.offsets_gyroscope = {sensor.offsets_gyroscope}")
            print(f"sensor.offsets_magnetometer = {sensor.offsets_magnetometer}")
            print(f"sensor.radius_accelerometer = {sensor.radius_accelerometer}")
            print(f"sensor.radius_magnetometer = {sensor.radius_magnetometer}")
            print("-" * 60)
            break

        time.sleep(0.2)

except KeyboardInterrupt:
    print("\nCalibration stopped early.")
