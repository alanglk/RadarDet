"""
RadarDet pipeline

This script is a dummy implementation of the designed pipeline for static object detection with 
radar and odometry input data. The radar rate is fixed at 20Hz and we have set the odometry rate
to 100Hz.

The pipeline operates at a fixed 128ms cycle (periodic outputs).

Run it as:
    python3 src/pipeline.py --data data/scenario1 --out output/scenario1            # as fast as possible
    python3 src/pipeline.py --data data/scenario1 --out output/scenario1 --speed 1  # real time
"""

import argparse
import csv
import json
import os
import time
import math
from collections import deque
from dataclasses import asdict, dataclass, fields
from typing import List

import numpy as np


# --- Inputs -----------------------------------------------------
@dataclass
class Frame:
    frame_id: int       # Id of the Radar frame
    ts: float            # Timestamp
    points: np.ndarray  # (n, 5): x, y, z, doppler, snr_db in the sensor frame; n = 0 for an empty frame

@dataclass
class Odometry:
    ts: float           # Timestamp
    v: float            # Linear velocity (m/s)
    yaw_rate: float     # Angular velocity (rad/s)


def load_radar(scene_dir):
    """Load all Radar sensor data into memory. Empty frames are kept (n = 0)"""
    d = np.genfromtxt(os.path.join(scene_dir, "radar.csv"), delimiter=",", skip_header=1, dtype=np.float64)
    d = np.atleast_2d(d)
    d = d[np.lexsort((d[:, 0], d[:, 1]))]  # by ts, then frame_id
    starts = np.flatnonzero(np.r_[True, d[1:, 0] != d[:-1, 0]])
    frames = []
    for a, b in zip(starts, np.r_[starts[1:], len(d)]):
        pts = d[a:b, 2:7]
        frames.append(Frame(int(d[a, 0]), float(d[a, 1]), pts[~np.isnan(pts[:, 0])]))
    return frames

def load_odometry(scene_dir):
    """Load all odometry samples into memory"""
    d = np.atleast_2d(np.genfromtxt(os.path.join(scene_dir, "odometry.csv"), delimiter=",",
                                    skip_header=1, dtype=np.float64))
    return [Odometry(float(ts), float(v), float(w)) for ts, v, w in d[:, :3]]

def load_ground_truth(scene_dir):
    """The goundtruth detections (if the dataset provides them). Else, it returns None"""
    path = os.path.join(scene_dir, "ground_truth.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)



# --- Input Buffers ----------------------------------------------
class FrameBuffer:
    """Incomming radar frames since the last cycle (oldest frames are dropped).
    Reading clears the queue."""

    def __init__(self, maxlen=8):  # 8 frames = 400 ms at 20 Hz
        self._q = deque(maxlen=maxlen)
        self.dropped = 0  # frames lost to overflow (the cycle task fell behind)

    def push(self, frame):
        """Called by the radar"""
        if len(self._q) == self._q.maxlen:
            self.dropped += 1
        self._q.append(frame)

    def drain(self) -> List[Frame]:
        """Called by the cycle task"""
        frames = list(self._q)
        self._q.clear()
        return frames

class OdometryBuffer:
    """Incomming odometry samples (100Hz). Keeps the last 2.0 s as a shared history (older data is dropped).
    Reading does not remove anything."""

    def __init__(self, history_s=2.0, rate_hz=100.0):
        self._q = deque(maxlen=int(history_s * rate_hz))

    def push(self, sample):
        """Called by the odometry source"""
        self._q.append(sample)

    def since(self, ts):
        """Samples with timestamp > ts, oldest first"""
        return [s for s in self._q if s.ts > ts]

    def recent(self, seconds):
        """Samples in (newest - seconds, newest] (for averaging the yaw rate)"""
        return self.since(self._q[-1].ts - seconds) if self._q else []




# --- Outputs ----------------------------------------------------
@dataclass
class RDObj:
    t_newest_frame: float   # Timestamp of the newest frame used in the cycle (s)
    obj_id:         int     # Object ID (within the cycle)
    x_fwd:          float   # X centroid [radar cs at t_newest_frame]
    y_left:         float   # Y centroid [radar cs at t_newest_frame]
    x_odom:         float   # X centroid [odometry cs]
    y_odom:         float   # Y centroid [odometry cs]
    size_x:         float   # X size
    size_y:         float   # Y size
    confidence:     float   # Occupancy rate [0, 1]

@dataclass
class RDStatus:
    cycle_id:       int                 # Cycle Id
    t_cycle:        float               # Cycle timestamp (s)
    n_frames:       int                 # Radar frames processed in the cycle
    status:         str                 # "OK" | "DEGRADED" | "ERROR"
    declared_range_m: float = 220.0     # Max range detection (in case we adapt it)
    proc_time_ms:   float = np.nan      # Set by the main loop
    v_odo_mps:      float = np.nan      # Speed from odometry
    v_radar_mps:    float = np.nan      # Ego speed implied by the radar Doppler
    speed_mismatch: bool = False

class OutputWriter:
    """Streams objects.csv and status.csv into out_dir, one cycle at a time.
    Floats are written with 3 decimals, NaN as empty and bools as 0/1."""

    def __init__(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        obj_cols = ["cycle_id", "t_cycle"] + [f.name for f in fields(RDObj)]
        sts_cols = [f.name for f in fields(RDStatus)]
        self._files, self._writers = [], {}
        for name, cols in (("objects", obj_cols), ("status", sts_cols)):
            f = open(os.path.join(out_dir, f"{name}.csv"), "w", newline="")
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            self._files.append(f)
            self._writers[name] = w

    @staticmethod
    def _fmt(row):
        def cell(v):
            if isinstance(v, (bool, np.bool_)):
                return int(v)
            if isinstance(v, (float, np.floating)):
                return "" if np.isnan(v) else f"{v:.3f}"
            return v
        return {k: cell(v) for k, v in row.items()}

    def write(self, status, objects):
        """One cycle: an RDStatus and its list of RDObj"""
        self._writers["status"].writerow(self._fmt(asdict(status)))
        for obj in objects:
            row = {"cycle_id": status.cycle_id, "t_cycle": status.t_cycle, **asdict(obj)}
            self._writers["objects"].writerow(self._fmt(row))

    def close(self):
        for f in self._files:
            f.close()

    def __enter__(self):
        return self
    def __exit__(self, *exc):
        self.close()


# --- Occupancy Grid ---------------------------------------------

RES         = 0.60 # 0.25   # Cell size (m)
N           = 420  # 1000   # Number of cells per side (total = N²). Window = N*RES = 250 m
DECAY       = 0.95          # Every cell fading multiplyer
HIT         = 0.85          # Every radar occuped cell addition (Bayes log add) (0.85 to make 3 hits outpass L_OCC)
L_MAX       = 5.0           # Upper bound of the cell values (5.0 along L_OCC so an overpassed object is still detected for 2s at most)
L_OCC       = 2.2           # Occupancy threshold (3 hits triggers the occupation) (2.2 so HIT = 0.85 outpasses L_OCC)
RECENTER    = 8    # 20     # Number of tram center drifted cells (5 m) before moving the window

"""
We want a system that for each radar detection the "probaility" of an occuped cell increases but we should have multiple detections
of the same cell to mark it as occuped (e.g. k = 3). One thing we can do then is:
    - Add some constant value to the cell for each detection (HIT)
    - Decay all cells by a constant factor to "forget" about past detections (DECAY)

If we add a value to the accumulated cell probability what we are doing is a log-odds (logits) of the Baye's rule:
    P(occ | z_1... z_n) / P(free | z_1... z_n) = P(z | occ) * P(occ | z_1... z_n-1) / P(z | free) * P(free | z_1... z_n-1)
    L_n = L_n-1 + log( P(z|occ) / P(z|free) = L_n-1 + HIT

This way HIT is the evidence of one detection: 0.85 -> likelihood ratio 2.3 (e.g. 0.7 vs 0.3).

If we want to make that a detection is confimed after k = 3 radar detections then L_OCC would need to be between:
    2*HIT < L_OCC < HIT* (1 + 2*DECAY) => 1.70 < L_OCC < 2.47

DECAY is not part of the Bayes equations but we need it to "forguet" about past detections or instant false positives.
With a DECAY of 0.95, an occupancy threshold (L_OCC) of 2.2 and a maximum ceiling logit value of 5.0 (L_MAX),
we obtain a maximum "keep-alive" time of 2s for an object.

Radar detections are not independent either, so P is more like a consistency score rather than a calibrated probability.
Empiric Platt scaling calibration.
"""


class Grid:
    """Occupancy grid composed by N x N cells fixed in the odometry coordinate system. 
        follow() centes the window to the current tram position so left-behind cells are removed.
        
        Odometry coords (input):        X, Y
        Global cell coords (interal):   gx = floor( X / RES ), gy = floor( Y / RES )
        In memory slot:                 i = gx % N, j = gy % N 
    """

    def __init__(self):
        self.L = np.zeros((N, N), np.float32)

        # We supose the odometry frame starts at the tram pose (0, 0, 0)
        self.ox = None  # Window x origin (initialized by follow() )
        self.oy = None  # Window y origin
        self.follow(0.0, 0.0, 0.0)

    def decay(self):
        self.L *= DECAY

    def add_hits(self, X, Y):
        """X, Y: detections of one frame (odometry cs)"""

        gx = np.floor(X / RES).astype(int)
        gy = np.floor(Y / RES).astype(int)

        inside = (gx >= self.ox) & (gx < self.ox + N) & (gy >= self.oy) & (gy < self.oy + N) # type: ignore
        cells = np.unique(np.stack([gx[inside] % N, gy[inside] % N]), axis=1)
        self.L[cells[0], cells[1]] = np.minimum(self.L[cells[0], cells[1]] + HIT, L_MAX)

    def _band(self, old, new, n):
        """Array slots (indices) that leave the window when its origin moves from old to new."""
        if new > old:
            return range(old, min(new, old + n))
        return range(max(new + n, old), old + n)

    def follow(self, x, y, psi, ahead=110.0):
        """Recentre the window ahead m in front of the tram, clearing the cells that enter."""
        nx = int(np.floor((x + ahead * np.cos(psi)) / RES)) - N // 2
        ny = int(np.floor((y + ahead * np.sin(psi)) / RES)) - N // 2

        # Initialization
        if self.ox is None or self.oy is None:
            self.ox, self.oy = nx, ny
            return

        # Recentering is not necessary
        if abs(nx - self.ox) < RECENTER and abs(ny - self.oy) < RECENTER:
            return

        # Actual recentering
        for g in self._band(self.ox, nx, N):
            self.L[g % N, :] = 0 # Clear
        for g in self._band(self.oy, ny, N):
            self.L[:, g % N] = 0 # Clear
        self.ox, self.oy = nx, ny

    def occupied(self):
        """Global (gx, gy) of the occupied cells, and their confidence."""
        i, j = np.nonzero(self.L > L_OCC)

        # array position -> global index
        gx = self.ox + (i - self.ox) % N # type: ignore
        gy = self.oy + (j - self.oy) % N # type: ignore
        sigmoid = 1 - 1 / (1 + np.exp(self.L[i, j]))  
        return gx, gy, sigmoid



# --- Ego-Motion -------------------------------------------------
YAW_AVG         = 0.5   # yaw-rate averaging window (for the curvature estimation) (s)
CURVATURE_V_MIN = 3.0   # Below this the corridor curvature is unreliable (m/s)
GYRO_V_MIN      = 0.05  # Below this the tram is standing still: true yaw rate is 0 (m/s)
GYRO_ALPHA      = 0.01  # gyro bias update while the tram is stopped (to reduce noise)

@dataclass
class Pose:
    ts: float           # Timestamp (s)
    x: float            # X position [odometry cs] (m)
    y: float            # Y position [odometry cs] (m)
    psi: float          # Heading [odometry cs] (rad)
    v: float            # Linear speed (m/s)
    yaw_rate: float     # Angular speed (rad/s)

class EgoMotion:
    """Integrates odometry into the tram pose [odometry cs] (starts at (0, 0, 0)"""

    def __init__(self, history_s=2.0, rate_hz=100.0):
        self.poses = deque(maxlen=int(history_s * rate_hz))
        self.gyro_bias = 0.0

    def update(self, samples: List[Odometry]):
        """Called by the pipeline. 
            Integrate the new odometry samples (oldest first)"""

        for s in samples:

            # Estimate the gyro bias
            if s.v < GYRO_V_MIN:
                # moving average of the reading
                self.gyro_bias += GYRO_ALPHA * (s.yaw_rate - self.gyro_bias)  
            w_s = s.yaw_rate - self.gyro_bias

           # first sample defines the origin
            if not self.poses:
                self.poses.append(Pose(s.ts, 0.0, 0.0, 0.0, s.v, w_s))
                continue

            p = self.poses[-1]
            dt = s.ts - p.ts
            v = 0.5 * (p.v + s.v) # mean of both samples
            w = 0.5 * (p.yaw_rate + w_s)
            psi_mid = p.psi + 0.5 * w * dt
            self.poses.append(Pose(s.ts,
                                   p.x + v * math.cos(psi_mid) * dt,
                                   p.y + v * math.sin(psi_mid) * dt,
                                   p.psi + w * dt, s.v, w_s))

    def latest(self):
        return self.poses[-1] if self.poses else Pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def pose_at(self, ts):
        """Pose at any timestamp: interpolated inside the history, extrapolated past the newest sample."""
        if not self.poses:
            return Pose(ts, 0.0, 0.0, 0.0, 0.0, 0.0)
        last = self.poses[-1]

        # Frame newer than the last odometry: constant turn
        if ts >= last.ts:
            dt = ts - last.ts
            psi_mid = last.psi + 0.5 * last.yaw_rate * dt
            return Pose(ts, last.x + last.v * math.cos(psi_mid) * dt,
                        last.y + last.v * math.sin(psi_mid) * dt,
                        last.psi + last.yaw_rate * dt, last.v, last.yaw_rate)

        # Interpolate over past samples
        t = np.array([p.ts for p in self.poses])
        k = int(np.clip(np.searchsorted(t, ts), 1, len(t) - 1))
        a, b = self.poses[k - 1], self.poses[k]
        r = min(max((ts - a.ts) / (b.ts - a.ts), 0.0), 1.0) if b.ts > a.ts else 0.0
        lerp = lambda u, w: u + r * (w - u)
        return Pose(ts, lerp(a.x, b.x), lerp(a.y, b.y), lerp(a.psi, b.psi),
                    lerp(a.v, b.v), lerp(a.yaw_rate, b.yaw_rate))

    def curvature(self):
        """Estimate the curvature using the mean yaw rate over the last YAW_AVG s / linear velocity. 0 when stopped"""
        if not self.poses or abs(self.poses[-1].v) < CURVATURE_V_MIN:
            return 0.0
        last = self.poses[-1]
        w = [p.yaw_rate for p in self.poses if p.ts > last.ts - YAW_AVG]
        return float(np.mean(w)) / last.v


def to_odom(pose, x, y):
    """Points in the tram/radar cs at pose.ts -> odometry cs"""
    # P = T + R(psi) * p 
    #   R(psi) =    | c  −s |      c = cos(psi), s = sin(psi)
    #               | s   c |
    c, s = math.cos(pose.psi), math.sin(pose.psi)
    return pose.x + c * x - s * y, pose.y + s * x + c * y

def to_tram(pose, X, Y):
    """Points in the odometry cs -> tram/radar cs at pose.ts"""
    # p = R(psi)-1) * P − T
    #   R(psi)^(-1) =   |  c   s |
    #                   | −s   c |
    c, s = math.cos(pose.psi), math.sin(pose.psi)
    dx, dy = X - pose.x, Y - pose.y
    return c * dx + s * dy, -s * dx + c * dy


# --- Corridor Estimation ----------------------------------------
CORRIDOR_HALF_WIDHT = 1.75  # tram half + margin (m)
CORRIDOR_LOOK_AHEAD = 220   # length of the arc (m)

class Corridor:
    """Track ahead: arc of constant curvature starting at the tram [tram cs]
    """
    def __init__(self, curvature:float, 
                 half_width: float = CORRIDOR_HALF_WIDHT, 
                 lenght: float = CORRIDOR_LOOK_AHEAD):
        """curvature: kappa (rad/m)"""
        self.kappa = curvature
        self.half_w = half_width
        self.lenght = lenght

    def coords(self, x, y):
        """Points [tram cs] -> (s, d): arc length along the corridor and signed lateral offset (+ = left)."""
        if abs(self.kappa) < 1e-6: return x, y          # straight: s = x, d = y

        R = 1.0 / self.kappa                            # signed radius 
        theta = np.arctan2(x, np.sign(R) * (R - y))     # angle swept from the tram, in (-pi, pi]
        theta = np.mod(theta, 2 * np.pi)                # [0, 2pi): arcs longer than half a circle (|R| < 70 m)
        d = np.sign(R) * (abs(R) - np.hypot(x, y - R))  # + = left of the centre line
        return abs(R) * theta, d

    def contains(self, x, y):
        s, d = self.coords(x, y)
        return (s >= 0) & ( s < self.lenght ) & (np.abs(d) <= self.half_w )

    def viz_edges(self, n=100):
        """For visualization only"""
        s = np.linspace(0.0, self.lenght, n)

        if abs(self.kappa) < 1e-6:
            # Straight line
            x, y, hd = s, np.zeros_like(s), np.zeros_like(s)
        else:
            # Curve
            # dx/ds = cos(κs)     →  integrate  →  x(s) = sin(κs) / κ
            # dy/ds = sin(κs)     →  integrate  →  y(s) = (1 − cos(κs)) / κ
            x, y = np.sin(self.kappa * s) / self.kappa, (1 - np.cos(self.kappa * s)) / self.kappa
            hd = self.kappa * s # heading along the arc

        nx, ny = -np.sin(hd), np.cos(hd)
        h = self.half_w
        return (x, y), (x + h * nx, y + h * ny), (x - h * nx, y - h * ny)


# --- Object Detection -------------------------------------------
NEAREST_THREASHOLD = 1.0 # Occupied cells closer than this are the same object (m)

def detect_objects(grid: Grid, corridor: Corridor, now: Pose) -> List[RDObj]:
    """Occupied cells inside the corridor -> objects (list[RDObj]), split where the corridor has a gap."""
    gx, gy, conf = grid.occupied()
    X, Y = (gx + 0.5) * RES, (gy + 0.5) * RES                 # cell centres [odometry cs]
    x, y = to_tram(now, X, Y)                                 # cell centres [tram cs]

    keep = corridor.contains(x, y)
    X, Y, x, y, conf = X[keep], Y[keep], x[keep], y[keep], conf[keep]
    s, _ = corridor.coords(x, y)                              # distance along the corridor

    order = np.argsort(s)                                     # cells from near to far
    groups = np.split(order, np.flatnonzero(np.diff(s[order]) > NEAREST_THREASHOLD) + 1) if len(s) else []

    objects = []
    for g in groups:
        w = conf[g]
        Xc, Yc = np.average(X[g], weights=w), np.average(Y[g], weights=w)   # centroid [odometry cs]
        xc, yc = to_tram(now, Xc, Yc)                                       # centroid [tram cs]
        objects.append(RDObj(t_newest_frame=now.ts, obj_id=len(objects),
                             x_fwd=float(xc), y_left=float(yc), x_odom=float(Xc), y_odom=float(Yc),
                             size_x=float(np.ptp(x[g]) + RES), size_y=float(np.ptp(y[g]) + RES),
                             confidence=float(w.max())))
    return objects



# --- Pipeline ---------------------------------------------------
class RDPipeline:
    """The 128 ms cycle task. Keeps its state (grid, pose, health counters...) between cycles."""

    def __init__(self):
        self.last_odo_ts = -np.inf  # timestamp of the last odometry sample used
        self.grid = Grid()
        self.ego = EgoMotion()
        # TODO: health state

    def step(self, cycle_id: int, t_cycle: float, frame_buf: FrameBuffer, odo_buf: OdometryBuffer):
        """Reads the input buffers and runs one cycle. Returns (list[RDObj], RDStatus).
            C = n*f + u     where:
                - n: number of frames
                - f: computing time per frame
                - u: fixed computing time per cycle
        """

        # 0. Input reading
        frames = frame_buf.drain()          # consumed: each frame is processed once
        odo = odo_buf.since(self.last_odo_ts)  # new odometry since the last cycle (len(odo) -> odometry check)
        if odo:
            self.last_odo_ts = odo[-1].ts

        # 1. Ego position updating (integration)
        self.ego.update(odo)    

        # 2. Grid decay and shifting
        now = self.ego.pose_at(frames[-1].ts) if frames else self.ego.latest()
        self.grid.decay()                           # Decay per cycle
        self.grid.follow(now.x, now.y, now.psi)     # window placed before adding hits

        # For each frame (f)
        for f in frames:
            p = self.ego.pose_at(f.ts)              # 3. Pose of the frame
            pts = f.points                          # 4. TODO: Doppler static filter using p.v
            X, Y = to_odom(p, pts[:, 0], pts[:, 1]) # 5. Points -> Grid cs transform
            self.grid.add_hits(X, Y)                # 6. Grid hits update

        # 5. Estimate corridor from the ego curvature
        self.corridor = Corridor(self.ego.curvature())

        # 6. Object detection 
        #   (simple sorting and merging instead of connected components)
        objects = detect_objects(self.grid, self.corridor, now)


        # TODO: update the status
        status = RDStatus(cycle_id, t_cycle, n_frames=len(frames), status="")
        return objects, status





# --- Replay -----------------------------------------------------
CYCLE = 0.128  # output period (s)
EPS_T = 1e-9   # epsilon timestamp (to group messages with cycles)

def replay(frames, odo, frame_buf, odo_buf, real_time=True):
    """Replays the recording into the buffers and yields (cycle_id, t_cycle) every 128 ms.
    """

    # Latest ts on the input data to compute the total number of cycles to run
    t_end       = max(frames[-1].ts if frames else 0.0, odo[-1].ts if odo else 0.0)
    n_cycles    = int(np.floor(t_end / CYCLE + EPS_T))

    f_id = o_id = 0

    wall0 = time.perf_counter()

    for c_id in range(1, n_cycles + 1):
        ts_c = c_id * CYCLE # Cycle timestamp

        # Deliver messages up to tc
        while True:  
            ts_f = frames[f_id].ts  if f_id < len(frames)   else np.inf
            ts_o = odo[o_id].ts     if o_id < len(odo)      else np.inf

            if min(ts_f, ts_o) > ts_c + EPS_T:
                break # Newer than the current cycle

            if ts_o <= ts_f:
                odo_buf.push(odo[o_id])
                o_id += 1
            else:
                frame_buf.push(frames[f_id])
                f_id += 1

        # Wait for next cycle if real_time execution is set
        if real_time:
            wait = wall0 + ts_c - time.perf_counter()
            if wait > 0:
                time.sleep(wait)

        yield c_id, ts_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data",   required=True, help="scene folder, e.g. data/scenario1")
    ap.add_argument("--out",    required=True, help="output folder, e.g. output/scenario1")
    ap.add_argument("--real-time",  action=argparse.BooleanOptionalAction, default=True,
                    help="Replay at real time (128ms cycle); --no-real-time runs as fast as possible. Default: True")
    args = ap.parse_args()

    # class args:
    #     data: str = "./data/florence_c0"
    #     out: str = "./output/dev"
    #     real_time = True


    # Load input data and create input buffers
    frames  = load_radar(args.data)
    odo     = load_odometry(args.data)
    frame_buf, odo_buf = FrameBuffer(), OdometryBuffer()
    print(f"{len(frames)} radar frames, {len(odo)} odometry samples, {odo[-1].ts:.1f} s")

    # Create the pipeline
    pipe = RDPipeline()

    # Main loop
    k = 0
    with OutputWriter(args.out) as out:
        for k, tc in replay(frames, odo, frame_buf, odo_buf, args.real_time):
            t0 = time.perf_counter()

            objects, status = pipe.step(k, tc, frame_buf, odo_buf)

            status.proc_time_ms = (time.perf_counter() - t0) * 1e3
            out.write(status, objects)
    print(f"{k} cycles -> {args.out}")


if __name__ == "__main__":
    main()
