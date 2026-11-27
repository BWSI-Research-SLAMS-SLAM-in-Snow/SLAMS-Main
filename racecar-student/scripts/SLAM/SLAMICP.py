import math
import threading
import numpy as np
from scipy.spatial import cKDTree

last_points = None
state = [0.0, 0.0, 0.0]

# Previous transformation for motion prediction
previous_R = np.eye(2)
previous_t = np.zeros(2)

ICP_MAX_ITERS = 30
ICP_MAX_CORR_DIST = 0.5
ICP_MIN_CORR_DIST = 0.1
ICP_GATE_DECAY = 0.85
ICP_MIN_MATCHES = 10

# Point cloud downsampling
ICP_POINT_STRIDE = 2

# Transformation convergence thresholds
ICP_ROTATION_TOLERANCE = math.radians(0.01)
ICP_TRANSLATION_TOLERANCE = 0.0005

# Max rotation applied in a single ICP iteration (safety clamp)
ICP_MAX_STEP_ROT = math.radians(10)

# Surface normals for point-to-line ICP
NORMAL_K = 6              # neighbours used to fit a local line
NORMAL_MAX_SPAN = 0.5     # reject if the neighbourhood is wider than this (m)
NORMAL_MAX_RATIO = 0.1    # reject non-line-like neighbourhoods (corners, clutter)

# Warm-start candidate is only tried when previous motion was non-trivial,
# and only accepted if it beats identity by this factor
WARM_MIN_ROTATION = math.radians(0.2)
WARM_MIN_TRANSLATION = 0.005
WARM_WIN_FACTOR = 0.9

# Where the lidar sits on the robot, in the robot frame:
# origin = midpoint of the rear axle, x forward, y left, yaw CCW (radians).
# all in m
LIDAR_X = 0.24
LIDAR_Y = 0.07
LIDAR_YAW = math.radians(-3)


def se2(x, y, th):
    c, s = math.cos(th), math.sin(th)
    return np.array([
        [c, -s, x],
        [s,  c, y],
        [0.0, 0.0, 1.0],
    ])


_MOUNT = se2(LIDAR_X, LIDAR_Y, LIDAR_YAW)
_MOUNT_INV = np.linalg.inv(_MOUNT)


def scan_to_points(scan_data):
    dists = np.asarray(scan_data, dtype=np.float64)[::ICP_POINT_STRIDE] / 100.0

    num_samples = len(scan_data)
    angles = np.linspace(
        0,
        2.0 * math.pi,
        num_samples,
        endpoint=False
    )[::ICP_POINT_STRIDE]

    valid = (dists >= 0.10) & (dists <= 10.0)

    dists = dists[valid]
    angles = angles[valid]

    x = dists * np.cos(angles)
    y = -dists * np.sin(angles)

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


def compute_normals(points, tree):
    """Local line normal at every point, plus a validity mask."""
    k = min(NORMAL_K, len(points))
    dists, idx = tree.query(points, k=k, workers=1)

    nbrs = points[idx]                                   # (n, k, 2)
    centered = nbrs - nbrs.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / k

    eigvals, eigvecs = np.linalg.eigh(cov)               # ascending order
    normals = eigvecs[:, :, 0]                           # least-variance direction

    valid = (
        (dists[:, -1] < NORMAL_MAX_SPAN)
        & (eigvals[:, 0] < NORMAL_MAX_RATIO * eigvals[:, 1])
    )

    return normals, valid


def point_to_line_step(src_m, tgt_m, nrm_m):
    """One linearised point-to-line step: solves for (tx, ty, dtheta).

    Only the distance perpendicular to the target surface is penalised, so
    points are free to slide along walls. That removes point-to-point ICP's
    bias toward 'no motion'.
    """
    px, py = src_m[:, 0], src_m[:, 1]
    nx, ny = nrm_m[:, 0], nrm_m[:, 1]

    A = np.column_stack((nx, ny, ny * px - nx * py))
    b = -np.sum(nrm_m * (src_m - tgt_m), axis=1)

    # rcond drops unobservable directions (e.g. sliding along a corridor)
    sol = np.linalg.lstsq(A, b, rcond=1e-3)[0]

    dtheta = float(np.clip(sol[2], -ICP_MAX_STEP_ROT, ICP_MAX_STEP_ROT))
    c, s = math.cos(dtheta), math.sin(dtheta)
    R = np.array([[c, -s], [s, c]])

    return R, sol[:2]


def icp(source, target, tree, normals, normal_ok, init_R=None, init_t=None):
    R_total = np.eye(2) if init_R is None else init_R.copy()
    t_total = np.zeros(2) if init_t is None else init_t.copy()

    src = (source @ R_total.T) + t_total

    for it in range(ICP_MAX_ITERS):
        # Shrink the correspondence gate as we converge
        gate = max(ICP_MIN_CORR_DIST, ICP_MAX_CORR_DIST * (ICP_GATE_DECAY ** it))

        dists, idx = tree.query(src, k=1, workers=1)
        mask = dists < gate

        if np.count_nonzero(mask) < ICP_MIN_MATCHES:
            return R_total, t_total, float("inf")

        matched = np.flatnonzero(mask)
        use_line = normal_ok[idx[matched]]

        if np.count_nonzero(use_line) >= ICP_MIN_MATCHES:
            sel = matched[use_line]
            R_step, t_step = point_to_line_step(
                src[sel], target[idx[sel]], normals[idx[sel]]
            )
        else:
            # Too few line-like surfaces: fall back to point-to-point
            R_step, t_step = best_fit_transform(src[mask], target[idx[mask]])

        src = (src @ R_step.T) + t_step
        R_total = R_step @ R_total
        t_total = R_step @ t_total + t_step

        # Tight convergence test only
        if (
            abs(math.atan2(R_step[1, 0], R_step[0, 0])) < ICP_ROTATION_TOLERANCE
            and np.linalg.norm(t_step) < ICP_TRANSLATION_TOLERANCE
        ):
            break

    # Comparable score across candidates: mean clipped distance over ALL points,
    # so a candidate that matches fewer points can't win by being "tight"
    dists, _ = tree.query(src, k=1, workers=1)
    score = float(np.mean(np.minimum(dists, ICP_MAX_CORR_DIST)))

    return R_total, t_total, score


def update(scan_data):
    global last_points, state, _pose
    global previous_R, previous_t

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

    tree = cKDTree(last_points)
    normals, normal_ok = compute_normals(last_points, tree)

    # Candidate 1: identity start (correct when stationary)
    R, t, error = icp(current, last_points, tree, normals, normal_ok)

    # Candidate 2: previous motion as start (helps during fast rotation)
    moving = (
        abs(math.atan2(previous_R[1, 0], previous_R[0, 0])) > WARM_MIN_ROTATION
        or np.linalg.norm(previous_t) > WARM_MIN_TRANSLATION
    )
    if moving:
        R2, t2, error2 = icp(
            current, last_points, tree, normals, normal_ok,
            previous_R, previous_t
        )
        if error2 < WARM_WIN_FACTOR * error:  # require a clear win over identity
            R, t, error = R2, t2, error2

    # Reject failed registrations
    if not math.isfinite(error):
        print("ICP: insufficient correspondences, skipping scan")

        previous_R = np.eye(2)
        previous_t = np.zeros(2)

        last_points = current
        return

    # Preserve successful transformation for next scan
    previous_R = R.copy()
    previous_t = t.copy()

    # ICP result as a lidar-frame transform: current scan -> previous scan
    D = np.eye(3)
    D[:2, :2] = R
    D[:2, 2] = t

    # Express that motion in the robot frame (handles lidar mount yaw/offset)
    D_robot = _MOUNT @ D @ _MOUNT_INV

    # Compose onto the world pose: T_world_new = T_world_old @ D_robot
    T_world = se2(state[0], state[1], state[2]) @ D_robot

    state[0] = float(T_world[0, 2])
    state[1] = float(T_world[1, 2])
    state[2] = math.atan2(T_world[1, 0], T_world[0, 0])

    last_points = current

    # Synchronize pose for get_pose()
    with _lock:
        _pose = tuple(state)

    print(
        f"x={state[0]:.2f} "
        f"y={state[1]:.2f} "
        f"theta={math.degrees(state[2]):.1f}° "
        f"err={error:.4f}"
    )


# Event-driven background worker
_lock = threading.Lock()
_new_scan_event = threading.Event()
_latest_scan = None
_pose = (0.0, 0.0, 0.0)
_running = True


def _icp_worker():
    global _latest_scan

    while _running:

        _new_scan_event.wait(timeout=0.1)
        _new_scan_event.clear()

        with _lock:
            scan = _latest_scan
            _latest_scan = None

        if scan is not None:
            update(scan)


def submit_scan(scan_data):
    global _latest_scan

    with _lock:
        _latest_scan = scan_data

    _new_scan_event.set()


def get_pose():
    with _lock:
        return _pose


threading.Thread(
    target=_icp_worker,
    daemon=True
).start()