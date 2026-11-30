#!/usr/bin/env python3
"""Convert one MAN TruckScenes scene into the RadarDet scenario format (docs/interfaces.md), so that
pipeline/run.py and viz/live.py run on it unchanged.

    .venv/bin/python tools/truckscenes_to_scenario.py --scene 2 --out data/ts_scene2
    .venv/bin/python viz/live.py --data data/ts_scene2

Radar: the two front ARS 548 RDI (RADAR_LEFT_FRONT, RADAR_RIGHT_FRONT), every .pcd found under
samples/ (2 Hz key frames) and sweeps/ (20 Hz) for the scene; missing files are skipped, so it also
works while the dataset is still being extracted. Each .pcd is one frame (two radars -> ~40 frames/s).
Points go sensor -> ego (calibrated_sensor) -> "tram frame": origin at the front centre between the two
radars (x = mean x of the front radars, y = 0), z shifted so the road is at z = -1.0 as the pipeline
assumes. Doppler = radial relative velocity w.r.t. the radar that measured it (vrel is radial and not
ego-motion compensated in TruckScenes). snr_db carries RCS (dBsm).

Odometry: speed and yaw rate from ego_pose (100 Hz). ego_motion_chassis is not used: its vx reads 0 in
some scenes where the truck moves.

Ground truth: trajectory = ego_pose of the virtual radar origin relative to its pose at t = 0.
Obstacles = annotated instances (ego trailer excluded): "static" if the box moves < 1 m over the scene,
else "moving" with a straight-line velocity fit. in_corridor = within corridor_half_width of the path the
truck actually drove. This is road data: the "corridor" is the truck's own lane-width swath.
"""
import argparse
import json
import math
import os

import numpy as np

FRONT = ("RADAR_LEFT_FRONT", "RADAR_RIGHT_FRONT")
HALF_WIDTH = 1.75   # m
STATIC_MOVE = 1.0   # m, max box displacement over the scene to call it static
SMOOTH = 11         # samples (100 Hz) moving average on pose-derived speed / yaw rate
Z_SENSOR = 1.0      # m, the pipeline expects the road 1 m below the sensor origin


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def read_pcd(path):
    with open(path, "rb") as f:
        b = f.read()
    i = b.index(b"DATA binary\n") + len(b"DATA binary\n")
    return np.frombuffer(b[i:], dtype="<f4").reshape(-1, 7).astype(np.float64)  # x y z vrel_x vrel_y vrel_z rcs


def smooth(x, k):
    return np.convolve(np.pad(x, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/man-truckscenes")
    ap.add_argument("--version", default="v1.2-mini")
    ap.add_argument("--scene", type=int, required=True, help="scene index, 0-based")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    L = lambda n: json.load(open(os.path.join(args.root, args.version, n + ".json")))  # noqa: E731

    scene = L("scene")[args.scene]
    samples = {s["token"]: s for s in L("sample") if s["scene_token"] == scene["token"]}
    ts = sorted(s["timestamp"] for s in samples.values())
    t_start, t_end = ts[0] * 1e-6, ts[-1] * 1e-6

    sensor = {s["token"]: s["channel"] for s in L("sensor")}
    calib = {c["token"]: c for c in L("calibrated_sensor")}
    front_cal = {sensor[c["sensor_token"]]: c for c in calib.values() if sensor[c["sensor_token"]] in FRONT}
    x0 = float(np.mean([c["translation"][0] for c in front_cal.values()]))  # virtual radar origin (ego frame)

    # ---- ego poses -> odometry and true trajectory of the virtual radar origin
    poses = sorted((p for p in L("ego_pose") if t_start - 0.5 <= p["timestamp"] * 1e-6 <= t_end + 0.5),
                   key=lambda p: p["timestamp"])
    tp = np.array([p["timestamp"] * 1e-6 for p in poses])
    yaw = np.unwrap([quat_yaw(p["rotation"]) for p in poses])
    xy = np.array([p["translation"][:2] for p in poses]) + x0 * np.c_[np.cos(yaw), np.sin(yaw)]
    t0 = t_start
    keep = tp >= t0
    vel = np.gradient(xy, tp, axis=0)
    v = smooth(vel[:, 0] * np.cos(yaw) + vel[:, 1] * np.sin(yaw), SMOOTH)
    w = smooth(np.gradient(yaw, tp), SMOOTH)
    k0 = int(np.argmax(keep))
    c0, s0 = math.cos(yaw[k0]), math.sin(yaw[k0])
    d = xy - xy[k0]
    wx, wy = c0 * d[:, 0] + s0 * d[:, 1], -s0 * d[:, 0] + c0 * d[:, 1]  # world frame = pose at t = 0
    wpsi = yaw - yaw[k0]

    def to_world(gxy):
        dd = np.asarray(gxy)[..., :2] - xy[k0]
        return c0 * dd[..., 0] + s0 * dd[..., 1], -s0 * dd[..., 0] + c0 * dd[..., 1]

    # ---- radar frames
    recs = [r for r in L("sample_data") if r["sample_token"] in samples
            and sensor[calib[r["calibrated_sensor_token"]]["sensor_token"]] in FRONT
            and t_start <= r["timestamp"] * 1e-6 <= t_end]
    recs.sort(key=lambda r: r["timestamp"])
    os.makedirs(args.out, exist_ok=True)
    n_ok = n_missing = n_pts = 0
    with open(os.path.join(args.out, "radar.csv"), "w") as f:
        f.write("frame_id,t,x,y,z,doppler,snr_db\n")
        for r in recs:
            path = os.path.join(args.root, r["filename"])
            if not os.path.exists(path):
                n_missing += 1
                continue
            P = read_pcd(path)
            t = r["timestamp"] * 1e-6 - t0
            if len(P) == 0:
                f.write(f"{n_ok},{t:.6f},,,,,\n")
                n_ok += 1
                continue
            c = calib[r["calibrated_sensor_token"]]
            rng = np.maximum(np.linalg.norm(P[:, :3], axis=1), 1e-6)
            dop = (P[:, :3] * P[:, 3:6]).sum(1) / rng
            E = P[:, :3] @ quat_R(c["rotation"]).T + np.array(c["translation"])
            E[:, 0] -= x0
            E[:, 2] -= Z_SENSOR
            f.write("".join(f"{n_ok},{t:.6f},{e[0]:.3f},{e[1]:.3f},{e[2]:.3f},{dv:.3f},{rc:.1f}\n"
                            for e, dv, rc in zip(E, dop, P[:, 6])))
            n_ok += 1
            n_pts += len(P)

    with open(os.path.join(args.out, "odometry.csv"), "w") as f:
        f.write("t,v,yaw_rate\n")
        f.writelines(f"{a - t0:.6f},{b:.4f},{c:.6f}\n" for a, b, c in zip(tp[keep], v[keep], w[keep]))

    # ---- obstacles from annotations
    cat = {c["token"]: c["name"] for c in L("category")}
    inst = {i["token"]: cat[i["category_token"]] for i in L("instance")}
    tracks = {}
    for a in L("sample_annotation"):
        if a["sample_token"] in samples and inst[a["instance_token"]] != "vehicle.ego_trailer":
            tracks.setdefault(a["instance_token"], []).append(
                (samples[a["sample_token"]]["timestamp"] * 1e-6 - t0, a["translation"], a["size"]))
    path_x, path_y = wx[keep], wy[keep]
    obstacles = []
    for tok, tr in tracks.items():
        tr.sort()
        tt = np.array([x[0] for x in tr])
        ox, oy = to_world(np.array([x[1] for x in tr]))
        size = float(max(tr[0][2][:2]))
        moved = float(np.hypot(ox[-1] - ox[0], oy[-1] - oy[0]))
        dist = float(np.min(np.hypot(path_x[:, None] - ox[None, :], path_y[:, None] - oy[None, :])))
        o = {"id": inst[tok].split(".")[-1], "category": inst[tok], "size": round(size, 2), "rcs_m2": None,
             "in_corridor": dist <= HALF_WIDTH + size / 2}
        if moved < STATIC_MOVE or len(tt) < 2:
            o.update(type="static", x=float(ox.mean()), y=float(oy.mean()))
        else:
            ax_, bx = np.polyfit(tt, ox, 1)
            ay_, by = np.polyfit(tt, oy, 1)
            o.update(type="moving", x=float(bx), y=float(by), vx=float(ax_), vy=float(ay_))
        o["must_detect"] = o["type"] == "static" and o["in_corridor"]
        obstacles.append(o)

    traj = np.c_[tp[keep] - t0, wx[keep], wy[keep], wpsi[keep]][::2]
    gt = {"obstacles": obstacles, "trajectory": np.round(traj, 4).tolist(), "faults": [],
          "track": {"description": f"MAN TruckScenes {args.version} scene {args.scene}: {scene['description']}",
                    "corridor_half_width": HALF_WIDTH},
          "params": {"source": "MAN TruckScenes, front ARS 548 RDI x2", "virtual_radar_x_ego_m": x0}}
    with open(os.path.join(args.out, "ground_truth.json"), "w") as f:
        json.dump(gt, f)
    print(f"scene {args.scene}: {scene['description']}")
    print(f"  {n_ok} radar frames written ({n_pts} points), {n_missing} files missing (not extracted yet?)")
    print(f"  duration {t_end - t_start:.1f} s, speed median {np.median(v[keep]) * 3.6:.0f} km/h, "
          f"{len(obstacles)} annotated objects ({sum(o['type'] == 'static' for o in obstacles)} static, "
          f"{sum(o['must_detect'] for o in obstacles)} static in the driven swath)")


if __name__ == "__main__":
    main()
