"""
RadarDet visualisation

This script takes the src/pipeline.py components and runs them cycle by cycle to generate graphs and visualizations.

Run it as:
    python3 src/viz.py ego  --data data/scenario1 --out output/viz/ego_scenario1.png
    python3 src/viz.py transform --data data/scenario1 --t 33 --out output/viz/transform.png
    python3 src/viz.py live --data data/scenario1                      # window, real time
    python3 src/viz.py live --data data/scenario1 --no-real-time       # as fast as it draws
    python3 src/viz.py live --data data/scenario1 --snapshot 20 output/viz/live_t20.png
    python3 src/viz.py live --data data/scenario1 --save output/viz/live.gif --start 15 --end 25
"""
import argparse
import os
import time
from dataclasses import dataclass

import matplotlib
import numpy as np
from matplotlib.patches import Rectangle

try:
    import pipeline as P            # run as a script: python src/viz.py ... (src/ is on the path)
except ModuleNotFoundError:
    import src.pipeline as P        # imported from the repo root (e.g. python -m src.viz, IDE)

# palette (diagram style: pastel fills, strong strokes)
INK, SUB, GRID = "#1F2937", "#4B5563", "#F3F4F6"
GT_C, EGO_C, ERR_C, HEAD_C, LAT_C = "#9CA3AF", "#3B82F6", "#DB2777", "#8B5CF6", "#F59E0B"


# --- Running the pipeline -----------------------------------------
@dataclass
class Cycle:
    cycle_id: int
    t_cycle: float
    pipe: P.RDPipeline      # live pipeline state after the step (pipe.ego, pipe.grid, ...)
    objects: list           # list[RDObj]
    status: P.RDStatus
    frames: list            # list[Frame] processed in this cycle (sensor cs)


def run(scene_dir, real_time=False):
    """Runs the pipeline over a scene and yields one Cycle per 128 ms cycle."""
    frames = P.load_radar(scene_dir)
    odo = P.load_odometry(scene_dir)
    frame_buf, odo_buf = P.FrameBuffer(), P.OdometryBuffer()
    pipe = P.RDPipeline()
    for k, tc in P.replay(frames, odo, frame_buf, odo_buf, real_time):
        cycle_frames = list(frame_buf._q)       # peek (viz only): step() drains the buffer
        t0 = time.perf_counter()
        objects, status = pipe.step(k, tc, frame_buf, odo_buf)
        status.proc_time_ms = (time.perf_counter() - t0) * 1e3
        yield Cycle(k, tc, pipe, objects, status, cycle_frames)


def gt_pose(truth, t):
    """Ground-truth (x, y, psi) at times t, interpolated from ground_truth.json "trajectory" [[t, x, y, psi], ...].
    Same frame as the odometry cs: origin = tram at t = 0, x = initial heading."""
    tr = np.asarray(truth["trajectory"], dtype=np.float64)
    psi = np.unwrap(tr[:, 3])
    return (np.interp(t, tr[:, 0], tr[:, 1]), np.interp(t, tr[:, 0], tr[:, 2]), np.interp(t, tr[:, 0], psi))


# --- Figures -------------------------------------------------------
def _style(plt):
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.edgecolor": SUB, "axes.labelcolor": INK,
                         "xtick.color": SUB, "ytick.color": SUB, "axes.spines.top": False,
                         "axes.spines.right": False})


def plot_ego_vs_gt(scene_dir, out_png=None, look_ahead=220.0, window=2.0):
    """Ego pose (odometry integrated by the pipeline) vs ground-truth pose, sampled every cycle."""
    truth = P.load_ground_truth(scene_dir)
    if truth is None or "trajectory" not in truth:
        raise SystemExit(f"{scene_dir}: no ground-truth trajectory")

    t, ex, ey, epsi = [], [], [], []
    for c in run(scene_dir):
        p = c.pipe.ego.pose_at(c.t_cycle)
        t.append(c.t_cycle)
        ex.append(p.x)
        ey.append(p.y)
        epsi.append(p.psi)
    t, ex, ey, epsi = map(np.asarray, (t, ex, ey, epsi))
    gx, gy, gpsi = gt_pose(truth, t)

    pos_err = np.hypot(ex - gx, ey - gy)
    head_err = epsi - gpsi                                  # rad
    # What the grid feels is the drift accumulated while it keeps evidence (~2 s, see DECAY / L_MAX),
    # not the absolute drift: heading error gained over the last `window` s, seen 220 m ahead.
    rel_head = head_err - np.interp(t - window, t, head_err)
    lat_err = look_ahead * np.sin(rel_head)

    if out_png:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig = plt.figure(figsize=(12, 6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], hspace=0.45, wspace=0.22)

    ax = fig.add_subplot(gs[:, 0])
    tr = np.asarray(truth["trajectory"])
    ax.plot(tr[:, 1], tr[:, 2], color=GT_C, lw=5, alpha=0.6, solid_capstyle="round", label="ground truth")
    ax.plot(ex, ey, color=EGO_C, lw=1.6, label="ego (integrated odometry)")
    ax.plot(0, 0, "o", color=INK, ms=6)
    ax.annotate("start", (0, 0), xytext=(6, 6), textcoords="offset points", fontsize=8, color=SUB)
    last_lab = (0.0, 0.0)
    span = max(np.ptp(ex), np.ptp(ey))
    for ts in np.arange(10, t[-1], 10):                     # time ticks every 10 s
        k = np.searchsorted(t, ts)
        if np.hypot(ex[k] - last_lab[0], ey[k] - last_lab[1]) < 0.04 * span:
            continue                                        # tram (almost) stopped: skip the label
        last_lab = (ex[k], ey[k])
        ax.plot(ex[k], ey[k], "|", color=EGO_C, ms=8, mew=1.5)
        ax.annotate(f"{ts:.0f} s", (ex[k], ey[k]), xytext=(4, -10), textcoords="offset points", fontsize=7,
                    color=SUB)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X odometry (m)")
    ax.set_ylabel("Y odometry (m)")
    ax.set_title(f"Trajectory: {os.path.basename(os.path.normpath(scene_dir))}", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.grid(color=GRID, lw=0.6)

    panels = [(pos_err, ERR_C, "position error (m)", f"max {pos_err.max():.2f} m, final {pos_err[-1]:.2f} m"),
              (np.degrees(head_err), HEAD_C, "heading error (°)",
               f"max |{np.abs(np.degrees(head_err)).max():.2f}|°"),
              (lat_err, LAT_C, f"smear at {look_ahead:.0f} m\nover {window:.0f} s (m)",
               f"max |{np.abs(lat_err).max():.2f}| m  (= {look_ahead:.0f}·sin of the heading error gained in {window:.0f} s)")]
    for r, (y, col, ylabel, note) in enumerate(panels):
        a = fig.add_subplot(gs[r, 1])
        a.plot(t, y, color=col, lw=1.4)
        a.axhline(0, color=SUB, lw=0.6)
        a.set_ylabel(ylabel, fontsize=8.5)
        a.set_title(note, loc="right", fontsize=8, color=SUB)
        a.grid(color=GRID, lw=0.6)
        if r == 2:
            a.axhspan(-1.75, 1.75, color="#DCFCE7", zorder=0, label="corridor half width ±1.75 m")
            a.legend(frameon=False, fontsize=7.5, loc="lower right")
            a.set_xlabel("time (s)")
    fig.suptitle("Ego pose vs ground truth (sampled every 128 ms cycle)", x=0.01, ha="left", fontsize=11)

    if out_png:
        os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        print("->", out_png)
    else:
        plt.show()
    return {"pos_err_max": float(pos_err.max()), "head_err_max_deg": float(np.abs(np.degrees(head_err)).max()),
            "lat_err_max": float(np.abs(lat_err).max())}


# --- Live view -----------------------------------------------------
FWD_MAX = 235.0         # m, forward range of the tram view
SIDE_MAX = 30.0         # m, lateral range of the tram view
L_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "L", ["#FFFFFF", "#DBEAFE", "#60A5FA", "#1D4ED8", "#1E3A8A"])
DET_C, OCC_C, OBS_C, COR_C, OBJ_C = "#F59E0B", "#DB2777", "#16A34A", "#DCFCE7", "#D92D20"
OBJ_MIN_W, OBJ_MIN_H = 1.0, 3.0     # m, minimum drawn box (y_left, x_fwd) so single-cell objects stay visible


def grid_image(grid, ds=1):
    """Grid window in global order (index 0 = global ox), as an image (rows = y) + its extent in m.
    ds > 1 max-pools ds x ds cells for faster drawing."""
    img = np.roll(grid.L, (-(grid.ox % P.N), -(grid.oy % P.N)), axis=(0, 1))
    if ds > 1 and P.N % ds == 0:
        img = img.reshape(P.N // ds, ds, P.N // ds, ds).max(axis=(1, 3))
    ext = [grid.ox * P.RES, (grid.ox + P.N) * P.RES, grid.oy * P.RES, (grid.oy + P.N) * P.RES]
    return img.T, ext


def gt_corridor_tram(truth, t, length=FWD_MAX):
    """Ground-truth corridor in the tram cs at time t: the tram's real future path (next `length` m of the
    GT trajectory) seen from the GT pose, with its two edges at +-half width. None if no trajectory."""
    if not truth or "trajectory" not in truth:
        return None
    tr = np.asarray(truth["trajectory"], dtype=np.float64)
    if "_s" not in truth:                                    # cumulative distance along the path (cached)
        truth["_s"] = np.r_[0.0, np.cumsum(np.hypot(np.diff(tr[:, 1]), np.diff(tr[:, 2])))]
    s_all = truth["_s"]
    s0 = np.interp(t, tr[:, 0], s_all)
    sel = (s_all >= s0) & (s_all <= s0 + length)
    if sel.sum() < 2:
        return None
    gx, gy, gpsi = gt_pose(truth, t)
    pose = P.Pose(t, float(gx), float(gy), float(gpsi), 0.0, 0.0)
    x, y = P.to_tram(pose, tr[sel, 1], tr[sel, 2])
    hd = np.unwrap(tr[sel, 3]) - float(gpsi)                 # path heading in the tram cs
    h = truth.get("track", {}).get("corridor_half_width", 1.75)
    nx, ny = -np.sin(hd), np.cos(hd)
    return (x, y), (x + h * nx, y + h * ny), (x - h * nx, y - h * ny)


def obstacles_at(truth, t):
    """Ground-truth obstacles at time t: arrays x, y (world cs), must_detect flags."""
    obs = truth.get("obstacles", []) if truth else []
    x = np.array([o["x"] + o.get("vx", 0.0) * t for o in obs])
    y = np.array([o["y"] + o.get("vy", 0.0) * t for o in obs])
    must = np.array([bool(o.get("must_detect", False)) for o in obs])
    return x, y, must


class LiveView:
    """Two panels updated every cycle:
    left  = grid window in the odometry cs (L as an image) with the tram, this cycle's detections,
            occupied cells and the ground truth;
    right = the same seen from the tram (forward up), with a corridor preview from the ego curvature."""

    def __init__(self, truth, ds=4):
        import matplotlib.pyplot as plt
        _style(plt)
        self.plt, self.truth, self.ds = plt, truth, ds
        self.fig, (self.ax, self.axt) = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw={"width_ratios": [1.35, 1]})
        self.ego_xy = []

        ax = self.ax
        self.im = ax.imshow(np.zeros((2, 2)), origin="lower", cmap=L_CMAP, vmin=0, vmax=P.L_MAX,
                            interpolation="nearest", zorder=0)
        cb = self.fig.colorbar(self.im, ax=ax, fraction=0.035, pad=0.01)
        cb.set_label("cell value L", fontsize=8)
        cb.ax.axhline(P.L_OCC, color=OCC_C, lw=1.5)
        if truth and "trajectory" in truth:
            tr = np.asarray(truth["trajectory"])
            ax.plot(tr[:, 1], tr[:, 2], color=GT_C, lw=1, ls="--", zorder=1, label="ground-truth path")
        self.ego_line, = ax.plot([], [], color=EGO_C, lw=1.5, zorder=2, label="ego path")
        self.det, = ax.plot([], [], ".", color=DET_C, ms=2.5, zorder=3, label="detections (this cycle)")
        self.occ = ax.scatter([], [], s=10, facecolor="none", edgecolor=OCC_C, lw=0.9, zorder=4,
                              label=f"occupied (L > {P.L_OCC})")
        self.obs = ax.scatter([], [], s=40, marker="x", color=OBS_C, lw=1.5, zorder=5, label="ground-truth obstacle")
        self.obj = ax.scatter([], [], s=90, marker="s", facecolor="none", edgecolor=OBJ_C, lw=1.8, zorder=7,
                              label="reported object")
        self.tram, = ax.plot([], [], "o", color=INK, ms=6, zorder=6)
        self.head, = ax.plot([], [], color=INK, lw=1.5, zorder=6)
        ax.set_xlabel("X odometry (m)")
        ax.set_ylabel("Y odometry (m)")
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=7, frameon=True, framealpha=0.85)

        axt = self.axt
        self.cor = axt.fill_betweenx([0, 1], [0, 0], [0, 0], color=COR_C, zorder=0)
        self.cor_c, = axt.plot([], [], color="#22C55E", lw=0.8, ls="--", zorder=1)
        self.det_t, = axt.plot([], [], ".", color=DET_C, ms=3, zorder=2)
        self.occ_t = axt.scatter([], [], s=14, c=[], cmap=L_CMAP, vmin=0.5, vmax=1.0, edgecolor=OCC_C, lw=0.6,
                                 zorder=3)
        self.gt_c, = axt.plot([], [], color=GT_C, lw=0.9, ls=":", zorder=1)
        self.gt_l, = axt.plot([], [], color=GT_C, lw=1.2, ls="--", zorder=1, label="ground-truth corridor")
        self.gt_r, = axt.plot([], [], color=GT_C, lw=1.2, ls="--", zorder=1)
        axt.fill([], [], color=COR_C, label="estimated corridor")
        self.obs_t = axt.scatter([], [], s=50, marker="x", color=OBS_C, lw=1.5, zorder=4)
        self.obj_artists = []                                # object boxes + labels (redrawn every cycle)
        axt.set_xlim(SIDE_MAX, -SIDE_MAX)                    # left (+y_left) drawn on the left
        axt.set_ylim(0, FWD_MAX)
        axt.set_xlabel("y_left (m)")
        axt.set_ylabel("x_fwd (m)")
        axt.set_title("Tram view [tram cs]   big dot = occupied in corridor, red = object", loc="left", fontsize=9)
        axt.grid(color=GRID, lw=0.6)
        axt.legend(loc="upper right", fontsize=7, frameon=True, framealpha=0.85)
        self.info = axt.text(0.02, 0.98, "", transform=axt.transAxes, va="top", ha="left", fontsize=8,
                             family="monospace", bbox=dict(facecolor="white", edgecolor=GRID, alpha=0.9))
        self.fig.tight_layout()

    def update(self, c):
        pipe, grid = c.pipe, c.pipe.grid
        now = pipe.ego.pose_at(c.frames[-1].ts) if c.frames else pipe.ego.latest()   # pose of the outputs
        self.ego_xy.append((now.x, now.y))

        # detections of this cycle, each frame placed with its own pose
        X, Y = [], []
        for f in c.frames:
            if len(f.points):
                xo, yo = P.to_odom(pipe.ego.pose_at(f.ts), f.points[:, 0], f.points[:, 1])
                X.append(xo)
                Y.append(yo)
        X = np.concatenate(X) if X else np.empty(0)
        Y = np.concatenate(Y) if Y else np.empty(0)

        gx, gy, conf = grid.occupied()
        OX, OY = (gx + 0.5) * P.RES, (gy + 0.5) * P.RES

        # ground-truth obstacles: true position relative to the tram (world -> tram with the GT pose),
        # then placed in the odometry cs with the ego pose, so they line up with the grid near the tram
        bx, by, must = obstacles_at(self.truth, c.t_cycle)
        bxt = byt = np.empty(0)
        if len(bx) and self.truth and "trajectory" in self.truth:
            gpx, gpy, gpsi = gt_pose(self.truth, now.ts)
            bxt, byt = P.to_tram(P.Pose(now.ts, float(gpx), float(gpy), float(gpsi), 0.0, 0.0), bx, by)
            bx, by = P.to_odom(now, bxt, byt)
        elif len(bx):
            bxt, byt = P.to_tram(now, bx, by)

        # left: odometry cs
        img, ext = grid_image(grid, self.ds)
        self.im.set_data(img)
        self.im.set_extent(ext)
        self.ax.set_xlim(ext[0], ext[1])
        self.ax.set_ylim(ext[2], ext[3])
        e = np.asarray(self.ego_xy)
        self.ego_line.set_data(e[:, 0], e[:, 1])
        self.det.set_data(X, Y)
        self.occ.set_offsets(np.c_[OX, OY])
        self.obs.set_offsets(np.c_[bx, by] if len(bx) else np.empty((0, 2)))
        self.tram.set_data([now.x], [now.y])
        self.head.set_data([now.x, now.x + 15 * np.cos(now.psi)], [now.y, now.y + 15 * np.sin(now.psi)])
        self.ax.set_title(f"Grid window [odometry cs]   t = {c.t_cycle:6.2f} s", loc="left", fontsize=9)

        # right: tram cs at the newest frame
        (cx, cy), (lx, ly), (rx, ry) = pipe.corridor.viz_edges()
        self.cor.remove()
        self.cor = self.axt.fill(np.r_[ly, ry[::-1]], np.r_[lx, rx[::-1]], color=COR_C, zorder=0)[0]
        self.cor_c.set_data(cy, cx)
        gtc = gt_corridor_tram(self.truth, now.ts)
        if gtc is not None:
            (gcx, gcy), (glx, gly), (grx, gry) = gtc
            self.gt_c.set_data(gcy, gcx)
            self.gt_l.set_data(gly, glx)
            self.gt_r.set_data(gry, grx)
        xt, yt = P.to_tram(now, X, Y)
        self.det_t.set_data(yt, xt)
        oxt, oyt = P.to_tram(now, OX, OY)
        inside = pipe.corridor.contains(oxt, oyt)
        self.occ_t.set_offsets(np.c_[oyt, oxt])
        self.occ_t.set_array(conf)
        self.occ_t.set_sizes(np.where(inside, 40, 10))      # cells inside the corridor drawn bigger
        self.obs_t.set_offsets(np.c_[byt, bxt] if len(bxt) else np.empty((0, 2)))

        # reported objects: squares in the odometry cs, boxes (size_x x size_y) + label in the tram view
        self.obj.set_offsets(np.array([[o.x_odom, o.y_odom] for o in c.objects]) if c.objects else np.empty((0, 2)))
        for a in self.obj_artists:
            a.remove()
        self.obj_artists = []
        for o in c.objects:
            w, h = max(o.size_y, OBJ_MIN_W), max(o.size_x, OBJ_MIN_H)
            box = Rectangle((o.y_left - w / 2, o.x_fwd - h / 2), w, h, fill=False, edgecolor=OBJ_C, lw=1.8, zorder=6)
            self.axt.add_patch(box)
            lab = self.axt.text(o.y_left - w / 2 - 1.5, o.x_fwd, f"#{o.obj_id}  {o.x_fwd:.0f} m  p={o.confidence:.2f}",
                                color=OBJ_C, fontsize=7.5, va="center", ha="left", zorder=7,
                                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
            self.obj_artists += [box, lab]
        nearest = min((o.x_fwd for o in c.objects), default=None)
        st = c.status
        self.info.set_text(f"cycle   {c.cycle_id:5d}\n"
                           f"frames  {st.n_frames:5d}   points {len(X):4d}\n"
                           f"proc    {st.proc_time_ms:5.1f} ms\n"
                           f"v       {now.v:5.1f} m/s\n"
                           f"kappa   {pipe.corridor.kappa:+.5f} 1/m\n"
                           f"occupied cells {len(gx):4d}  in corridor {int(inside.sum()):3d}\n"
                           f"window  ox {grid.ox:6d} oy {grid.oy:6d}\n"
                           f"objects {len(c.objects):5d}   nearest {nearest if nearest is None else round(nearest, 1)} m\n"
                           f"status  {st.status or '-'}")


def live(scene_dir, real_time=True, snapshot=None, save=None, start=0.0, end=np.inf, ds=4):
    truth = P.load_ground_truth(scene_dir)
    headless = snapshot is not None or save is not None
    if headless:
        matplotlib.use("Agg")
    view = LiveView(truth, ds)
    plt = view.plt

    if snapshot is not None:                                 # draw one cycle into a PNG
        t_snap, png = snapshot
        for c in run(scene_dir, real_time=False):
            if c.t_cycle >= t_snap:
                view.update(c)
                break
            now = c.pipe.ego.latest()
            view.ego_xy.append((now.x, now.y))
        os.makedirs(os.path.dirname(png) or ".", exist_ok=True)
        view.fig.savefig(png, dpi=150)
        print("->", png)
        return

    if save is not None:                                     # animation file over [start, end]
        from matplotlib.animation import FuncAnimation
        def cycles():
            for c in run(scene_dir, real_time=False):
                if c.t_cycle > end:
                    return
                if c.t_cycle >= start:
                    yield c
                else:
                    now = c.pipe.ego.latest()
                    view.ego_xy.append((now.x, now.y))
        anim = FuncAnimation(view.fig, view.update, frames=cycles, cache_frame_data=False, interval=P.CYCLE * 1e3,
                             save_count=100000)
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
        anim.save(save, fps=1 / P.CYCLE, dpi=90)
        print("->", save)
        return

    plt.ion()                                                # live window
    plt.show()
    for c in run(scene_dir, real_time=real_time):
        if c.t_cycle < start:
            continue
        if c.t_cycle > end or not plt.fignum_exists(view.fig.number):
            break
        view.update(c)
        view.fig.canvas.draw_idle()
        plt.pause(0.001)
    plt.ioff()
    plt.show()


def plot_transform(scene_dir, t_end, window=2.0, out_png=None, max_range=230.0, side=40.0):
    """Sensor cs vs odometry cs: the radar points of the last `window` seconds before t_end, drawn as the
    radar sees them (left) and after to_odom() with the ego pose of each frame (right).
    Static objects draw streaks in the sensor cs (the tram moves) and collapse to one spot in the odometry cs."""
    truth = P.load_ground_truth(scene_dir)
    pts_s, pts_o, age, poses = [], [], [], []
    for c in run(scene_dir):
        if c.t_cycle > t_end:
            break
        for f in c.frames:
            if f.ts < t_end - window:
                continue
            p = c.pipe.ego.pose_at(f.ts)                    # pose of this frame (same call as the pipeline)
            poses.append((p.x, p.y, p.psi))
            if len(f.points):
                X, Y = P.to_odom(p, f.points[:, 0], f.points[:, 1])
                pts_s.append(f.points[:, :2])
                pts_o.append(np.c_[X, Y])
                age.append(np.full(len(f.points), t_end - f.ts))
    if not pts_s:
        raise SystemExit(f"no radar points in ({t_end - window:.2f}, {t_end:.2f}] s")
    S, O, A, poses = np.concatenate(pts_s), np.concatenate(pts_o), np.concatenate(age), np.asarray(poses)
    keep = np.hypot(S[:, 0], S[:, 1]) <= max_range
    S, O, A = S[keep], O[keep], A[keep]

    if out_png:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("age", ["#1E3A8A", "#3B82F6", "#93C5FD", "#E0E7FF"])
    fig, (axs, axo) = plt.subplots(1, 2, figsize=(13, 5.2))
    kw = dict(c=A, cmap=cmap, vmin=0, vmax=window, s=4, lw=0)

    # left: sensor cs (x forward, y left), radar at the origin; drawn forward-up, left on the left
    axs.scatter(S[:, 1], S[:, 0], **kw)
    axs.plot(0, 0, marker="^", color=INK, ms=9)
    axs.set_xlim(side, -side)
    axs.set_xlabel("y_left (m)")
    axs.set_ylabel("x_fwd (m)")
    axs.set_title("Sensor cs: as the radar sees them\nstatic objects draw streaks towards the radar",
                  loc="left", fontsize=9.5)
    axs.grid(color=GRID, lw=0.6)

    # right: odometry cs, every frame placed with its own pose. Drawn from the tram's latest pose
    # (to_tram with that one pose) so both panels share axes: streaks on the left, spots on the right.
    last = P.Pose(t_end, *poses[-1], 0.0, 0.0)
    xr, yr = P.to_tram(last, O[:, 0], O[:, 1])
    px, py = P.to_tram(last, poses[:, 0], poses[:, 1])
    sc = axo.scatter(yr, xr, **kw)
    axo.plot(py, px, color=INK, lw=2, label="tram path during the window")
    axo.plot(0, 0, marker="^", color=INK, ms=9)
    if truth and truth.get("obstacles") and "trajectory" in truth:
        bx, by, _ = obstacles_at(truth, t_end)              # ground truth seen from the true pose
        gx, gy, gpsi = gt_pose(truth, t_end)
        bxt, byt = P.to_tram(P.Pose(t_end, float(gx), float(gy), float(gpsi), 0.0, 0.0), bx, by)
        for ax in (axs, axo):
            ax.scatter(byt, bxt, s=110, facecolor="none", edgecolor="#16A34A", lw=1.2, zorder=0,
                       label="ground-truth obstacle (now)")
    axo.set_xlim(side, -side)
    axo.set_ylim(-max(30.0, -px.min() + 5), max_range)
    axs.set_ylim(axo.get_ylim())                            # same scale in both panels
    axo.set_xlabel("y_left (m, from the latest pose)")
    axo.set_ylabel("x_fwd (m, from the latest pose)")
    axo.set_title("Odometry cs: after to_odom() with each frame's ego pose\n"
                  "static objects collapse to one spot (drawn from the latest pose)", loc="left", fontsize=9.5)
    axo.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.85)
    axo.grid(color=GRID, lw=0.6)
    cb = fig.colorbar(sc, ax=[axs, axo], fraction=0.025, pad=0.01)
    cb.set_label("age of the point (s before t)", fontsize=8)
    fig.suptitle(f"{os.path.basename(os.path.normpath(scene_dir))}: radar points of the last {window:.1f} s "
                 f"before t = {t_end:.1f} s ({len(S)} points, {len(poses)} frames)", x=0.01, ha="left", fontsize=11)

    if out_png:
        os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        print("->", out_png)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("ego", help="ego pose vs ground-truth pose")
    e.add_argument("--data", required=True, help="scene folder, e.g. data/scenario1")
    e.add_argument("--out", help="PNG path (omit to open a window)")
    tf = sub.add_parser("transform", help="radar points in the sensor cs vs the odometry cs")
    tf.add_argument("--data", required=True, help="scene folder, e.g. data/scenario1")
    tf.add_argument("--t", type=float, required=True, help="end of the time window (s)")
    tf.add_argument("--window", type=float, default=2.0, help="seconds of radar frames to draw")
    tf.add_argument("--out", help="PNG path (omit to open a window)")
    lv = sub.add_parser("live", help="live view of the grid while the pipeline runs")
    lv.add_argument("--data", required=True, help="scene folder, e.g. data/scenario1")
    lv.add_argument("--real-time", action=argparse.BooleanOptionalAction, default=True,
                    help="pace the cycles at 128 ms (--no-real-time: as fast as it draws)")
    lv.add_argument("--snapshot", nargs=2, metavar=("T", "PNG"), help="save the view at time T into PNG and exit")
    lv.add_argument("--save", metavar="FILE", help="save an animation (.gif, or .mp4 with ffmpeg) and exit")
    lv.add_argument("--start", type=float, default=0.0, help="first cycle to draw (s)")
    lv.add_argument("--end", type=float, default=np.inf, help="last cycle to draw (s)")
    lv.add_argument("--ds", type=int, default=4, help="grid display downsampling (max-pool), 1 = full resolution")
    args = ap.parse_args()
    if args.cmd == "ego":
        print(plot_ego_vs_gt(args.data, args.out))
    elif args.cmd == "transform":
        plot_transform(args.data, args.t, args.window, args.out)
    elif args.cmd == "live":
        snap = (float(args.snapshot[0]), args.snapshot[1]) if args.snapshot else None
        live(args.data, args.real_time, snap, args.save, args.start, args.end, args.ds)


if __name__ == "__main__":
    main()
