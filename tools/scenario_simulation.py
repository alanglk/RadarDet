"""Minimal simulator for a tram front-radar obstacle detection prototype (scenario 1).

Writes radar.csv, odometry.csv and ground_truth.json as specified in docs/interfaces.md.
Usage: python3 sim/simulate.py --out data/scenario1 [--seed 1]
"""
import argparse
import csv
import json
import math
import os

import numpy as np

# ---------------- Scenario 1 parameters ----------------
V_TRAM = 13.9                 # m/s (50 km/h), constant
DURATION = 45.0               # s
S_STRAIGHT = 400.0            # m, straight along +x, then left curve
R_CURVE = 500.0               # m
CORRIDOR_HALF_WIDTH = 1.75    # m
ODO_RATE = 100.0              # Hz (odometry and ground-truth trajectory)

RADAR_HEIGHT = 1.0            # m above rails (ground at z = -1 in sensor frame)
FRAME_T0, FRAME_DT = 0.020, 0.050
FOV_AZ_DEG = 60.0
MAX_RANGE = 300.0
RANGE_REF, RCS_REF, PD_REF, PFA = 300.0, 10.0, 0.9, 1e-6
SNR_REF = math.log(PFA) / math.log(PD_REF) - 1.0   # linear SNR of 10 m2 at 300 m (Swerling I)
SIGMA_R, SIGMA_AZ_DEG, SIGMA_EL_DEG, SIGMA_DOP = 0.15, 0.15, 0.3, 0.1
FA_MEAN = 20.0                # false alarms per frame (Poisson)
FA_RANGE = (5.0, 300.0)
FA_Z = (-1.0, 3.0)            # sensor frame
FA_DOPPLER = (-20.0, 5.0)
FA_SNR_DB = (10.0, 13.0)
DROPOUT = (36.0, 37.0)        # no frames for t_start <= t < t_end

ODO_V_SCALE, ODO_V_SIGMA = 1.01, 0.05                     # m/s
ODO_YAW_BIAS_DEG, ODO_YAW_SIGMA_DEG = 0.05, 0.1           # deg/s

CENTER_HEIGHT = {"pedestrian": 0.9, "box": 0.3, "pole": 2.0}   # m above ground
PED = dict(cls="pedestrian", size=0.5, rcs_m2=0.56)


def track_pose(s):
    """Centreline point (x, y) and heading psi at arc length s (world frame)."""
    s = np.asarray(s, dtype=float)
    th = np.clip(s - S_STRAIGHT, 0.0, None) / R_CURVE
    x = np.where(s <= S_STRAIGHT, s, S_STRAIGHT + R_CURVE * np.sin(th))
    y = np.where(s <= S_STRAIGHT, 0.0, R_CURVE * (1.0 - np.cos(th)))
    return x, y, th


def track_point(s, lateral=0.0):
    """Point at arc length s, offset `lateral` m to the left of the centreline."""
    x, y, psi = track_pose(s)
    return float(x - lateral * np.sin(psi)), float(y + lateral * np.cos(psi))


def build_obstacles():
    obs = []

    def add(oid, cls, s, lat, size, rcs, in_corr, must, vx=None, vy=None, xy=None):
        x, y = xy if xy is not None else track_point(s, lat)
        o = {"id": oid, "type": "static" if vx is None else "moving", "class": cls,
             "x": round(x, 4), "y": round(y, 4), "size": size, "rcs_m2": rcs,
             "in_corridor": in_corr, "must_detect": must}
        if vx is not None:
            o.update(vx=vx, vy=vy)
        obs.append(o)

    add("ped_straight", "pedestrian", 280.0, 0.0, PED["size"], PED["rcs_m2"], True, True)
    add("box_straight", "box", 380.0, 0.0, 0.6, 10.0, True, True)
    add("ped_curve", "pedestrian", 650.0, 0.0, PED["size"], PED["rcs_m2"], True, True)
    for s in range(50, 801, 50):
        for side, lat in (("L", 3.5), ("R", -3.5)):
            add(f"pole_{s}_{side}", "pole", float(s), lat, 0.3, 1.0, False, False)
    # crossing pedestrian: on the centreline at s = 200 m at t = 5 s, vy = +1.4 m/s
    add("ped_crossing", "pedestrian", 0, 0, PED["size"], PED["rcs_m2"], False, False,
        vx=0.0, vy=1.4, xy=(200.0, -1.4 * 5.0))
    return obs


def snr_linear(rcs, rng_m):
    return SNR_REF * (rcs / RCS_REF) * (RANGE_REF / rng_m) ** 4


def pd_from_snr(snr):
    return PFA ** (1.0 / (1.0 + snr))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/scenario1")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    obstacles = build_obstacles()

    # ---- ground-truth trajectory + odometry (100 Hz) ----
    t_odo = np.arange(int(round(DURATION * ODO_RATE)) + 1) / ODO_RATE
    gx, gy, gpsi = track_pose(V_TRAM * t_odo)
    yaw_true = np.where(V_TRAM * t_odo > S_STRAIGHT, V_TRAM / R_CURVE, 0.0)
    v_meas = ODO_V_SCALE * V_TRAM + rng.normal(0.0, ODO_V_SIGMA, t_odo.size)
    yaw_meas = (yaw_true + math.radians(ODO_YAW_BIAS_DEG)
                + rng.normal(0.0, math.radians(ODO_YAW_SIGMA_DEG), t_odo.size))
    with open(os.path.join(args.out, "odometry.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "v", "yaw_rate"])
        for row in zip(t_odo, v_meas, yaw_meas):
            w.writerow([f"{row[0]:.2f}", f"{row[1]:.4f}", f"{row[2]:.6f}"])

    # ---- radar frames (20 Hz) ----
    pos0 = np.array([[o["x"], o["y"]] for o in obstacles])
    vel = np.array([[o.get("vx", 0.0), o.get("vy", 0.0)] for o in obstacles])
    hz = np.array([CENTER_HEIGHT[o["class"]] - RADAR_HEIGHT for o in obstacles])
    rcs = np.array([o["rcs_m2"] for o in obstacles])
    must_idx = [i for i, o in enumerate(obstacles) if o["must_detect"]]
    pd_log = {obstacles[i]["id"]: [] for i in must_idx}   # (range, pd) per frame in FOV
    fov = math.radians(FOV_AZ_DEG)
    n_frames, n_points, rows = 0, 0, []
    k = 0
    while (t := FRAME_T0 + FRAME_DT * k) < DURATION:
        fid, k = k, k + 1
        if DROPOUT[0] <= t < DROPOUT[1]:
            continue
        n_frames += 1
        tx, ty, psi = (float(a) for a in track_pose(V_TRAM * t))
        c, s = math.cos(psi), math.sin(psi)
        d = pos0 + vel * t - [tx, ty]                       # world offset tram -> target
        xs, ys = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        rel = vel - [V_TRAM * c, V_TRAM * s]                # relative velocity, world
        vxs, vys = c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]
        r = np.sqrt(xs**2 + ys**2 + hz**2)
        az, el = np.arctan2(ys, xs), np.arcsin(hz / r)
        dop = (vxs * xs + vys * ys) / r
        visible = (np.abs(az) <= fov) & (r <= MAX_RANGE)
        snr = snr_linear(rcs, r)
        pd = np.where(visible, pd_from_snr(snr), 0.0)
        for i in must_idx:
            if visible[i]:
                pd_log[obstacles[i]["id"]].append((r[i], pd[i]))
        det = np.flatnonzero(rng.random(len(obstacles)) < pd)
        frame = []
        for i in det:
            rr = r[i] + rng.normal(0, SIGMA_R)
            aa = az[i] + rng.normal(0, math.radians(SIGMA_AZ_DEG))
            ee = el[i] + rng.normal(0, math.radians(SIGMA_EL_DEG))
            frame.append((rr * math.cos(ee) * math.cos(aa), rr * math.cos(ee) * math.sin(aa),
                          rr * math.sin(ee), dop[i] + rng.normal(0, SIGMA_DOP),
                          10 * math.log10(snr[i])))
        n_fa = rng.poisson(FA_MEAN)
        fr, fa_az = rng.uniform(*FA_RANGE, n_fa), rng.uniform(-fov, fov, n_fa)
        fz, fd, fs = rng.uniform(*FA_Z, n_fa), rng.uniform(*FA_DOPPLER, n_fa), rng.uniform(*FA_SNR_DB, n_fa)
        frame += list(zip(fr * np.cos(fa_az), fr * np.sin(fa_az), fz, fd, fs))
        rng.shuffle(frame)  # detections in no particular order
        n_points += len(frame)
        if not frame:
            rows.append([fid, f"{t:.3f}", "", "", "", "", ""])
        for p in frame:
            rows.append([fid, f"{t:.3f}"] + [f"{p[0]:.3f}", f"{p[1]:.3f}", f"{p[2]:.3f}",
                                             f"{p[3]:.3f}", f"{p[4]:.2f}"])
    with open(os.path.join(args.out, "radar.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "t", "x", "y", "z", "doppler", "snr_db"])
        w.writerows(rows)

    # ---- ground truth ----
    gt = {
        "obstacles": obstacles,
        "trajectory": [[round(float(a), 2), round(float(b), 4), round(float(c_), 4), round(float(p), 6)]
                       for a, b, c_, p in zip(t_odo, gx, gy, gpsi)],
        "track": {"description": f"Straight along +x from s=0 to {S_STRAIGHT:.0f} m, then left curve "
                                 f"of radius {R_CURVE:.0f} m. Tram follows the centreline at "
                                 f"{V_TRAM} m/s for {DURATION} s.",
                  "corridor_half_width": CORRIDOR_HALF_WIDTH},
        "params": {
            "seed": args.seed, "v_tram_mps": V_TRAM, "duration_s": DURATION,
            "s_straight_m": S_STRAIGHT, "r_curve_m": R_CURVE,
            "radar_height_m": RADAR_HEIGHT, "frame_t0_s": FRAME_T0, "frame_dt_s": FRAME_DT,
            "fov_az_deg": FOV_AZ_DEG, "max_range_m": MAX_RANGE,
            "range_ref_m": RANGE_REF, "rcs_ref_m2": RCS_REF, "pd_ref": PD_REF, "pfa": PFA,
            "snr_ref_linear": SNR_REF, "snr_ref_db": 10 * math.log10(SNR_REF),
            "detection_model": "Swerling I: SNR=SNR_ref*(rcs/rcs_ref)*(range_ref/R)^4, Pd=Pfa^(1/(1+SNR))",
            "sigma_range_m": SIGMA_R, "sigma_az_deg": SIGMA_AZ_DEG, "sigma_el_deg": SIGMA_EL_DEG,
            "sigma_doppler_mps": SIGMA_DOP, "occlusion": False,
            "fa_mean_per_frame": FA_MEAN, "fa_range_m": FA_RANGE, "fa_az_deg": [-FOV_AZ_DEG, FOV_AZ_DEG],
            "fa_z_m": FA_Z, "fa_doppler_mps": FA_DOPPLER, "fa_snr_db": FA_SNR_DB,
            "target_center_height_m": CENTER_HEIGHT,
            "odo_rate_hz": ODO_RATE, "odo_v_scale": ODO_V_SCALE, "odo_v_sigma_mps": ODO_V_SIGMA,
            "odo_yaw_bias_degps": ODO_YAW_BIAS_DEG, "odo_yaw_sigma_degps": ODO_YAW_SIGMA_DEG,
        },
        "faults": [{"type": "frame_dropout", "t_start": DROPOUT[0], "t_end": DROPOUT[1]}],
    }
    with open(os.path.join(args.out, "ground_truth.json"), "w") as f:
        json.dump(gt, f, indent=1)

    # ---- summary ----
    print(f"wrote {args.out}: {n_frames} frames, {n_points / n_frames:.2f} points/frame, "
          f"SNR_ref = {10 * math.log10(SNR_REF):.2f} dB")
    for oid, log in pd_log.items():
        first = {th: next((f"{rr:.1f}" for rr, p in log if p > th), "never") for th in (0.1, 0.5, 0.9)}
        enter = f"{log[0][0]:.1f}" if log else "never"
        print(f"  {oid}: enters FOV at {enter} m; Pd>0.1 at {first[0.1]} m, "
              f">0.5 at {first[0.5]} m, >0.9 at {first[0.9]} m")


if __name__ == "__main__":
    main()
