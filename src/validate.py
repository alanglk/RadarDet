"""
RadarDet validate script

Validate the pipeline ouput against a groundtruth annotation file.

"""
import argparse, csv, json, math, os, sys
import numpy as np

MATCH_GATE = 1.5          # m, report <-> obstacle association distance (tram frame)
DET_RANGE_MIN = 200.0     # m, required range at first detection
DET_RANGE_REQ = 220.0     # m, obstacles never closer than this -> N/A
CONT_RANGE = (20.0, 200.0)  # m, range band for the continuity check
FOV_HALF_DEG = 60.0       # deg, radar half field of view
CONT_MIN = 0.9            # min fraction of cycles matched inside band/FOV
FP_RATE_MAX = 0.05        # false positives per cycle
POS_ERR_MEAN_MAX = 0.5    # m
CYCLE = 0.128             # s
CYCLE_TOL = 1e-3          # s, tolerance on t_cycle spacing
PROC_MAX_MS = 128.0
FAULT_LEAVE_CYCLES = 2    # status must leave OK within this many cycles after t_start
FAULT_RETURN_CYCLES = 3   # ... and return to OK within this many cycles after t_end
EPS = 1e-6


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gt = json.load(open(os.path.join(a.data, "ground_truth.json")))
    objs = read_csv(os.path.join(a.out, "objects.csv"))
    stat = read_csv(os.path.join(a.out, "status.csv"))

    traj = np.array(gt["trajectory"], float)
    psi_u = np.unwrap(traj[:, 3])
    obst = gt["obstacles"]
    must = [o for o in obst if o.get("must_detect")]
    faults = [f for f in gt.get("faults", []) if f["type"] == "frame_dropout"]

    def tram_frame(t):
        """(N,2) obstacle positions in the tram frame at time t."""
        px, py, ps = (np.interp(t, traj[:, 0], c) for c in (traj[:, 1], traj[:, 2], psi_u))
        P = np.array([[o["x"] + o.get("vx", 0) * t * (o["type"] == "moving"),
                       o["y"] + o.get("vy", 0) * t * (o["type"] == "moving")] for o in obst]).reshape(-1, 2)  # (0, 2) if no obstacles
        dx, dy = P[:, 0] - px, P[:, 1] - py
        c, s = math.cos(ps), math.sin(ps)
        return np.stack([c * dx + s * dy, -s * dx + c * dy], 1)

    by_cycle = {}
    for r in objs:
        by_cycle.setdefault(int(r["cycle_id"]), []).append(r)
    cyc_ids = [int(r["cycle_id"]) for r in stat]
    t_cyc = np.array([float(r["t_cycle"]) for r in stat])
    in_fault = lambda t: any(f["t_start"] - EPS <= t <= f["t_end"] + FAULT_RETURN_CYCLES * CYCLE for f in faults)

    # ---- per-cycle matching
    hist = {o["id"]: [] for o in must}  # (t, range, azimuth_deg, matched)
    errs, fp, fp_off = [], 0, 0
    for cid, tc in zip(cyc_ids, t_cyc):
        rows = by_cycle.get(cid, [])
        # status.csv has no t_newest_frame; for cycles without objects fall back to t_cycle
        t = float(rows[0]["t_newest_frame"]) if rows else tc
        G = tram_frame(t)
        matched = set()
        for r in rows:
            d = np.hypot(G[:, 0] - float(r["x_fwd"]), G[:, 1] - float(r["y_left"]))
            if len(d) == 0:          # scene without labelled obstacles: every report is unmatched
                fp += 1
                continue
            j = int(np.argmin(d))
            o = obst[j]
            if d[j] > MATCH_GATE:
                fp += 1
            elif o["type"] == "moving":
                pass  # a moving obstacle on the track may legitimately be reported
            elif not o.get("in_corridor"):
                fp += 1; fp_off += 1
            elif o.get("must_detect"):
                matched.add(o["id"]); errs.append(d[j])
        for j, o in enumerate(obst):
            if o.get("must_detect"):
                x, y = G[j]
                hist[o["id"]].append((tc, math.hypot(x, y), math.degrees(math.atan2(y, x)), o["id"] in matched))

    results = []  # (check, PASS/FAIL/N/A, detail)
    add = lambda name, ok, det: results.append((name, "N/A" if ok is None else ("PASS" if ok else "FAIL"), det))

    # ---- 1. detection range + continuity
    for oid, h in hist.items():
        rng = np.array([x[1] for x in h])
        first = next((x for x in h if x[3]), None)
        if rng.size == 0 or rng.min() > DET_RANGE_REQ:
            add(f"1a detection range [{oid}]", None, f"never within {DET_RANGE_REQ:.0f} m (min {rng.min() if rng.size else float('nan'):.1f} m)")
        elif first is None:
            add(f"1a detection range [{oid}]", False, "never detected")
        else:
            add(f"1a detection range [{oid}]", first[1] >= DET_RANGE_MIN,
                f"first match at {first[1]:.1f} m (t={first[0]:.3f} s), need >= {DET_RANGE_MIN:.0f} m")
        band = [x for x in h if CONT_RANGE[0] <= x[1] <= CONT_RANGE[1] and abs(x[2]) <= FOV_HALF_DEG and not in_fault(x[0])]
        if band:
            frac = sum(x[3] for x in band) / len(band)
            add(f"1b continuity [{oid}]", frac >= CONT_MIN, f"{frac:.3f} of {len(band)} cycles in {CONT_RANGE[0]:.0f}-{CONT_RANGE[1]:.0f} m/FOV (fault windows excluded), need >= {CONT_MIN}")
        else:
            add(f"1b continuity [{oid}]", None, "no cycles in band")

    # ---- 2. false positives
    n = max(len(stat), 1)
    add("2 false positives", fp / n <= FP_RATE_MAX and fp_off == 0,
        f"{fp} FP over {len(stat)} cycles = {fp / n:.4f}/cycle (max {FP_RATE_MAX}); off-corridor static matches: {fp_off} (must be 0)")

    # ---- 3. position accuracy
    if errs:
        add("3 position accuracy", float(np.mean(errs)) <= POS_ERR_MEAN_MAX,
            f"mean {np.mean(errs):.3f} m, max {np.max(errs):.3f} m over {len(errs)} matches (mean <= {POS_ERR_MEAN_MAX})")
    else:
        add("3 position accuracy", None, "no matched must_detect reports")

    # ---- 4. output timing
    proc = np.array([float(r["proc_time_ms"]) for r in stat])
    dt = np.diff(t_cyc)
    gaps = int(np.sum(np.abs(dt - CYCLE) > CYCLE_TOL)) + int(np.sum(np.diff(cyc_ids) != 1))
    age = max((float(r["t_cycle"]) - float(r["t_newest_frame"]) for r in objs), default=float("nan"))
    ok4 = len(stat) > 0 and gaps == 0 and bool(np.all(proc < PROC_MAX_MS))
    add("4 output timing", ok4, f"{len(stat)} cycles, {gaps} spacing/id gaps; proc_time max {proc.max() if proc.size else float('nan'):.2f} ms, "
        f"mean {proc.mean() if proc.size else float('nan'):.2f} ms (< {PROC_MAX_MS:.0f}); max data age {age:.3f} s")

    # ---- 5. fault handling
    sts = [r["status"] for r in stat]
    if not faults:
        add("5 fault handling", None, "no frame_dropout faults in ground truth")
    for f in faults:
        ts, te = f["t_start"], f["t_end"]
        leave = next((t for t, s in zip(t_cyc, sts) if t >= ts - EPS and s != "OK"), None)
        back = next((t for t, s in zip(t_cyc, sts) if leave is not None and t >= max(te, leave) - EPS and s == "OK"), None)
        ok = (leave is not None and leave <= ts + FAULT_LEAVE_CYCLES * CYCLE + EPS and
              back is not None and back <= te + FAULT_RETURN_CYCLES * CYCLE + EPS)
        add(f"5 fault handling [{ts}-{te} s]", ok,
            f"left OK at t={leave if leave is None else round(leave, 3)} (<= {ts + FAULT_LEAVE_CYCLES * CYCLE:.3f}), "
            f"back to OK at t={back if back is None else round(back, 3)} (<= {te + FAULT_RETURN_CYCLES * CYCLE:.3f})")

    # ---- 6. report content
    bad = 0
    for r in objs:
        try:
            v = {k: float(r[k]) for k in ("x_fwd", "y_left", "x_odom", "y_odom", "size_x", "size_y", "confidence")}
            good = (all(math.isfinite(v[k]) for k in ("x_fwd", "y_left", "x_odom", "y_odom"))
                    and v["size_x"] > 0 and v["size_y"] > 0 and 0 <= v["confidence"] <= 1)
        except (ValueError, TypeError):
            good = False
        bad += not good
    add("6 report content", bad == 0, f"{bad} invalid of {len(objs)} object rows")

    # ---- summary + report
    passed = all(s != "FAIL" for _, s, _ in results)
    lines = [f"# Validation report\n", f"Data: `{a.data}`  Output: `{a.out}`\n",
             f"**Overall: {'PASS' if passed else 'FAIL'}**\n", "| Check | Result | Details |", "|---|---|---|"]
    lines += [f"| {c} | {s} | {d} |" for c, s, d in results]
    lines += ["", f"Thresholds: MATCH_GATE={MATCH_GATE} m, DET_RANGE_MIN={DET_RANGE_MIN} m, CONT_MIN={CONT_MIN}, "
              f"FP_RATE_MAX={FP_RATE_MAX}/cycle, POS_ERR_MEAN_MAX={POS_ERR_MEAN_MAX} m, PROC_MAX_MS={PROC_MAX_MS}."]
    report = "\n".join(lines) + "\n"
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "validation_report.md"), "w") as f:
        f.write(report)
    for c, s, d in results:
        print(f"{s:4}  {c}: {d}")
    print(f"OVERALL: {'PASS' if passed else 'FAIL'}  (report: {os.path.join(a.out, 'validation_report.md')})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
