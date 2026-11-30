#!/usr/bin/env python3
"""Convert the Florence tram ODT dataset (GTSI-Hitachi, Zenodo 10.5281/zenodo.17907433, CC BY 4.0)
into the RadarDet scenario format (docs/interfaces.md): radar.csv, odometry.csv and ground_truth.json.

    .venv/bin/python tools/florence_to_scenario.py \
        --chunks data/raw/florence_x/s1/2021-08-04T17_07_46_2021-08-04-17-07-48_0/2021-08-04T17_07_46_2021-08-04-17-07-48_0 \
        --out data/florence_c0

A chunk dir holds ThalesARS_CompleteObjectsFrame.csv and ThalesIMU_GetDataFE_response.csv
(the 1.3 GB lidar file is not read). Chunks are concatenated in the order given.

What the dataset gives vs what the pipeline expects:
- Radar: a tracked OBJECT LIST (ARS-type, ~13.5 Hz, <= 100 objects), not raw detections. Each object
  becomes one pseudo-detection at its centre. Doppler = radial component of its relative velocity.
  verticalOffset is always 0 (no elevation), so z = 0 and the height gate has no effect.
  The snr_db column carries the object's RCS in dBsm (no SNR is published).
- Odometry: no wheel speed in the dataset. Speed is estimated per radar frame from the static
  scenery: for a static object, vx_rel = -v + w*y, so v = mode over all objects of (-vx_rel + w*y)
  (see estimate_speed for why the radar's own stationary flag is not used).
  Yaw rate = IMU gyroscopeZ (deg/s -> rad/s), counter-clockwise positive (checked against the radar:
  lateral velocity of static objects vs range). Written at the IMU rate (100 Hz).
- Time: t = 0 is 20 ms before the first radar frame (the pipeline ignores frames at t <= 0).
- ground_truth.json: no labels exist, so the obstacle list is empty. "trajectory" is a reference path:
  the written speed and yaw rate integrated after removing the gyro bias (measured at every standstill
  >= STILL_MIN s, where the true yaw rate is 0, and interpolated in time). It is better than plain
  odometry integration (the raw gyro has a ~0.26 deg/s bias) but it is NOT a measured ground truth.
"""
import argparse
import csv
import json
import os

import numpy as np

PREFIX = 6          # columns before the first object in a radar row
G = 23              # columns per object in a radar row
# object fields (0-based within a group)
F_X, F_Y, F_Z, F_VX, F_VY, F_DYN, F_RCS, F_PEX = 1, 2, 3, 4, 5, 6, 7, 15
DYN_STATIONARY = 1
MIN_STATIC = 5      # objects needed for a speed estimate
MODE_BINS = np.arange(-2.0, 25.0, 0.25)  # m/s, histogram for the speed mode
MODE_TOL = 0.5      # m/s, objects within this of the mode refine the estimate
SPEED_MEDIAN = 5    # frames, running median on the speed estimate
STILL_V = 0.05      # m/s, below this the tram is standing still (gyro bias measurement)
STILL_MIN = 2.0     # s, minimum standstill length used to measure the gyro bias
TRAJ_STEP = 10      # write every 10th odometry sample to the trajectory (100 Hz -> 10 Hz)


def read_radar(path):
    """List of (t_s, objects[n, 23]) in file order."""
    frames = []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            n = int(row[1])
            vals = row[PREFIX:PREFIX + n * G]
            obj = np.array(vals, dtype=np.float64).reshape(n, G) if n else np.zeros((0, G))
            frames.append((int(row[0]) * 1e-9, obj))
    return frames


def read_imu(path):
    d = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=np.float64)
    return d[:, 0] * 1e-9, np.radians(d[:, 18])  # rosbag time (s), gyro z (rad/s)


def running_median(x, k):
    h = k // 2
    xp = np.pad(x, h, mode="edge")
    return np.array([np.nanmedian(xp[i:i + k]) for i in range(len(x))])


def estimate_speed(frames, t_imu, w_imu):
    """Static scenery dominates every frame, so the tram speed is the mode of (-vx_rel + w*y) over ALL
    objects, refined by the median of the objects within MODE_TOL of it. The radar's own
    dynamicProperty is NOT used: in part of the Florence data the radar lost its speed input and
    flags static scenery as 'oncoming'."""
    t = np.array([fr[0] for fr in frames])
    v = np.full(len(frames), np.nan)
    for i, (ti, o) in enumerate(frames):
        if len(o) < MIN_STATIC:
            continue
        u = -o[:, F_VX] + np.interp(ti, t_imu, w_imu) * o[:, F_Y]
        h, e = np.histogram(u, bins=MODE_BINS)
        k = int(h.argmax())
        near = u[np.abs(u - 0.5 * (e[k] + e[k + 1])) <= MODE_TOL]
        if len(near) >= MIN_STATIC:
            v[i] = np.median(near)
    ok = ~np.isnan(v)
    v = np.interp(t, t[ok], v[ok])  # fill frames without enough static objects
    v = np.clip(running_median(v, SPEED_MEDIAN), 0.0, None)
    return t, v, int((~ok).sum())


def debias(t, v, w):
    """Yaw rate minus a gyro bias estimated at each standstill (>= STILL_MIN s) and interpolated."""
    still = v < STILL_V
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))
    tc, b = [], []
    for a, e in zip(edges[::2], edges[1::2]):
        if t[e - 1] - t[a] >= STILL_MIN:
            tc.append(0.5 * (t[a] + t[e - 1]))
            b.append(w[a:e].mean())
    if not tc:
        return w, []
    return w - np.interp(t, tc, b), list(zip(tc, b))


def integrate(t, v, w):
    """Pose (x, y, psi) from speed and yaw rate, starting at (0, 0, 0) (midpoint heading per step)."""
    dt = np.diff(t)
    psi = np.concatenate([[0.0], np.cumsum(w[:-1] * dt)])
    mid = psi[:-1] + 0.5 * w[:-1] * dt
    x = np.concatenate([[0.0], np.cumsum(v[:-1] * np.cos(mid) * dt)])
    y = np.concatenate([[0.0], np.cumsum(v[:-1] * np.sin(mid) * dt)])
    return x, y, psi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    frames, t_imu, w_imu = [], [], []
    for c in args.chunks:
        frames += read_radar(os.path.join(c, "ThalesARS_CompleteObjectsFrame.csv"))
        ti, wi = read_imu(os.path.join(c, "ThalesIMU_GetDataFE_response.csv"))
        t_imu.append(ti)
        w_imu.append(wi)
    frames.sort(key=lambda fr: fr[0])
    t_imu, w_imu = np.concatenate(t_imu), np.concatenate(w_imu)
    o = np.argsort(t_imu)
    t_imu, w_imu = t_imu[o], w_imu[o]

    t_rad, v_rad, n_fill = estimate_speed(frames, t_imu, w_imu)
    t0 = frames[0][0] - 0.020

    os.makedirs(args.out, exist_ok=True)
    n_det = 0
    with open(os.path.join(args.out, "radar.csv"), "w") as f:
        f.write("frame_id,t,x,y,z,doppler,snr_db\n")
        for k, (ti, ob) in enumerate(frames):
            t = ti - t0
            if len(ob) == 0:
                f.write(f"{k},{t:.6f},,,,,\n")
                continue
            x, y = ob[:, F_X], ob[:, F_Y]
            r = np.maximum(np.hypot(x, y), 1e-6)
            dop = (x * ob[:, F_VX] + y * ob[:, F_VY]) / r
            for j in range(len(ob)):
                f.write(f"{k},{t:.6f},{x[j]:.3f},{y[j]:.3f},{ob[j, F_Z]:.3f},{dop[j]:.3f},{ob[j, F_RCS]:.2f}\n")
            n_det += len(ob)

    v_imu = np.interp(t_imu, t_rad, v_rad)
    m = (t_imu >= t0)
    # odometry rounded as written, so the reference path below is reproducible from odometry.csv
    t_o, v_o, w_o = np.round(t_imu[m] - t0, 6), np.round(v_imu[m], 4), np.round(w_imu[m], 6)
    with open(os.path.join(args.out, "odometry.csv"), "w") as f:
        f.write("t,v,yaw_rate\n")
        for t, v, w in zip(t_o, v_o, w_o):
            f.write(f"{t:.6f},{v:.4f},{w:.6f}\n")

    # reference path for ground_truth.json: odometry integrated with the de-biased gyro
    w_ref, bias_pts = debias(t_o, v_o, w_o)
    X, Y, PSI = integrate(t_o, v_o, w_ref)
    traj = np.round(np.c_[t_o, X, Y, PSI][::TRAJ_STEP], 4).tolist()

    dt = np.diff(t_rad)
    still = v_imu[m] < 0.05
    info = {
        "source": "Florence tram ODT dataset, GTSI-Hitachi, doi:10.5281/zenodo.17907433 (CC BY 4.0)",
        "chunks": [os.path.basename(os.path.normpath(c)) for c in args.chunks],
        "t0_rosbag_s": t0,
        "duration_s": float(t_rad[-1] - t_rad[0]),
        "radar_frames": len(frames),
        "radar_dt_median_s": float(np.median(dt)),
        "radar_gaps_over_0p2s": int((dt > 0.2).sum()),
        "objects_total": n_det,
        "frames_at_100_objects": int(sum(len(ob) >= 100 for _, ob in frames)),
        "frames_radar_flags_lt5_stationary": int(sum((ob[:, F_DYN] == DYN_STATIONARY).sum() < MIN_STATIC
                                                     for _, ob in frames)),
        "speed_frames_filled": n_fill,
        "speed_mps_p50_p95_max": [float(np.percentile(v_rad, 50)), float(np.percentile(v_rad, 95)),
                                  float(v_rad.max())],
        "standstill_fraction": float(still.mean()),
        "gyro_z_bias_at_standstill_deg_s": float(np.degrees(w_imu[m][still].mean())) if still.any() else None,
        "gyro_z_std_at_standstill_deg_s": float(np.degrees(w_imu[m][still].std())) if still.any() else None,
        "gyro_bias_at_standstills_deg_s": [round(float(np.degrees(b)), 3) for _, b in bias_pts],
    }
    gt = {"obstacles": [], "trajectory": traj, "faults": [],
          "track": {"description": "Florence tramway, revenue service; no labels. trajectory = reference path "
                                   "(speed + gyro with the standstill bias removed), not a measured ground truth",
                    "corridor_half_width": 1.75},
          "params": {}, "florence": info}
    with open(os.path.join(args.out, "ground_truth.json"), "w") as f:
        json.dump(gt, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
