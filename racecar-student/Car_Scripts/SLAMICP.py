import math
import threading
import numpy as np
from scipy.spatial import cKDTree

last_points = None
state = [0.0, 0.0, 0.0]

ICP_MAX_ITERS = 25
ICP_TOLERANCE = 1e-4  # 1e-5 is sub-millimeter; 1e-4 (0.1mm) converges twice as fast
ICP_MAX_CORR_DIST = 0.5
ICP_MIN_MATCHES = 10


def scan_to_points(scan_data):
    dists = np.asarray(scan_data, dtype=np.float64) / 100.0  # cm to m
    num_samples = len(dists)
    angles = np.linspace(0, 2.0 * math.pi, num_samples, endpoint=False)

    valid = (dists >= 0.10) & (dists <= 10.0)
    dists = dists[valid]
    angles = angles[valid]

    x = dists * np.cos(angles)
    y = dists * np.sin(angles)
    return np.column_stack((x, y))


def best_fit_transform(A, B):
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)

    AA = A - centroid_A
    BB = B - centroid_B

    H = AA.T @ BB
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T

    t = centroid_B - R @ centroid_A
    return R, t


def icp(source, target, init_R=None, init_t=None):
    R_total = np.eye(2) if init_R is None else init_R.copy()
    t_total = np.zeros(2) if init_t is None else init_t.copy()

    src = (source @ R_total.T) + t_total

    # Build the KD-Tree ONCE per scan, not inside the loop
    tree = cKDTree(target)
    prev_error = float("inf")

    for _ in range(ICP_MAX_ITERS):
        dists, idx = tree.query(src, k=1, workers=-1)
        mask = dists < ICP_MAX_CORR_DIST

        if np.count_nonzero(mask) < ICP_MIN_MATCHES:
            break

        src_match = src[mask]
        tgt_match = target[idx[mask]]

        R_step, t_step = best_fit_transform(src_match, tgt_match)

        src = (src @ R_step.T) + t_step
        R_total = R_step @ R_total
        t_total = R_step @ t_total + t_step

        error = np.mean(dists[mask])
        if abs(prev_error - error) < ICP_TOLERANCE:
            break
        prev_error = error

    return R_total, t_total, prev_error


def update(scan_data):
    global last_points, state

    if scan_data is None:
        return

    current = scan_to_points(scan_data)

    if (
        last_points is None
        or len(current) < ICP_MIN_MATCHES
        or len(last_points) < ICP_MIN_MATCHES
    ):
        last_points = current
        return

    # Start from identity (0,0,0) unless you have wheel odometry
    R, t, error = icp(current, last_points)

    dtheta = math.atan2(R[1, 0], R[0, 0])
    dx_robot, dy_robot = t[0], t[1]
    theta = state[2]

    state[0] += dx_robot * math.cos(theta) - dy_robot * math.sin(theta)
    state[1] += dx_robot * math.sin(theta) + dy_robot * math.cos(theta)
    state[2] = math.atan2(math.sin(state[2] + dtheta), math.cos(state[2] + dtheta))

    last_points = current

    print(
        f"x={state[0]:.2f} "
        f"y={state[1]:.2f} "
        f"theta={math.degrees(state[2]):.1f}° "
        f"err={error:.4f}"
    )


# Event-driven background worker (0% CPU when idle)
_lock = threading.Lock()
_new_scan_event = threading.Event()
_latest_scan = None
_pose = (0.0, 0.0, 0.0)
_running = True


def _icp_worker():
    global _pose, _latest_scan
    while _running:
        # Sleeps efficiently until submit_scan() is called
        _new_scan_event.wait(timeout=0.1)
        _new_scan_event.clear()

        with _lock:
            scan = _latest_scan
            _latest_scan = None

        if scan is not None:
            update(scan)
            with _lock:
                _pose = tuple(state)


def submit_scan(scan_data):
    global _latest_scan
    with _lock:
        _latest_scan = scan_data
    _new_scan_event.set()


def get_pose():
    with _lock:
        return _pose


threading.Thread(target=_icp_worker, daemon=True).start()