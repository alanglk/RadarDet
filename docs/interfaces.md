# RadarDet prototype: interfaces

Contract shared by the simulator (`sim/`), the pipeline (`pipeline/`) and the validation (`validation/`).
Python 3.12 + numpy only (no scipy, no matplotlib). Run everything from the repo root.

## Frames and units
- SI units: m, s, m/s, rad. Angles counter-clockwise positive.
- **World / odometry frame**: origin = tram position at t = 0, x = initial heading, y = left. The simulator's
  ground truth uses the true world frame; the pipeline only knows the (noisy) odometry.
- **Sensor frame** = tram frame: x forward, y left, z up. Radar mounted at the tram origin (no offset),
  1.0 m above the rails, so ground level is z = -1.0 in the sensor frame.

## Commands
```
python3 sim/simulate.py      --out data/scenario1
python3 pipeline/run.py      --data data/scenario1 --out output/scenario1
python3 validation/validate.py --data data/scenario1 --out output/scenario1
```

## Simulator output: `data/<scenario>/`
`radar.csv`: one row per detection, frames at 20 Hz (t = 0.020 + 0.050·k).
```
frame_id,t,x,y,z,doppler,snr_db
```
- x, y, z: detection position in the sensor frame at time t (m).
- doppler: radial velocity (m/s), negative = approaching. A static point seen from a tram moving at speed v
  has doppler ≈ -v·cos(azimuth).
- A frame with no detections still appears as one row with empty x..snr_db, so the pipeline sees it.

`odometry.csv`: 100 Hz.
```
t,v,yaw_rate
```

`ground_truth.json`:
```json
{
  "obstacles": [{"id": "box", "type": "static", "x": 0, "y": 0, "size": 0.6, "rcs_m2": 10.0,
                 "in_corridor": true, "must_detect": true}],
  "trajectory": [[t, x, y, psi], ...],          // true tram pose in the world frame, 100 Hz
  "track": {"description": "...", "corridor_half_width": 1.75},
  "params": {"range_ref_m": 300, "rcs_ref_m2": 10, "pd_ref": 0.9, "pfa": 1e-6, "...": "..."}
}
```
`type` is `"static"` or `"moving"`; moving obstacles also carry `"vx","vy"` (world frame), and their
position at time t is `(x + vx·t, y + vy·t)`. `must_detect` is true only for static obstacles inside the
corridor.

`ground_truth.json` also has `"faults": [{"type": "frame_dropout", "t_start": 36.0, "t_end": 37.0}]`:
windows where the simulator emits no radar frames at all (no rows), to test degraded / error modes.

## Pipeline output: `output/<scenario>/`
`objects.csv`: one row per reported object per cycle.
```
cycle_id,t_cycle,t_newest_frame,obj_id,x_fwd,y_left,x_odom,y_odom,size_x,size_y,confidence
```
- x_fwd, y_left: object centre in the tram frame at t_newest_frame (m).
- x_odom, y_odom: object centre in the pipeline's odometry frame (m).
- confidence: occupancy probability in [0, 1].

`status.csv`: one row per cycle, even with no objects.
```
cycle_id,t_cycle,n_frames,status,declared_range_m,proc_time_ms,v_odo_mps,v_radar_mps,speed_mismatch
```
- Cycles run every 0.128 s of data time (t_cycle = 0.128·k) and process all frames with
  t_cycle(k-1) < t ≤ t_cycle(k), oldest first. Grid evidence decays once per cycle (fixed rate in time).
- status: OK | DEGRADED | ERROR. ERROR = no frame in the cycle. DEGRADED = one frame only (nominal 20 Hz)
  or speed_mismatch.
- proc_time_ms: measured wall-clock processing time of the cycle.
- v_odo_mps: odometry speed. v_radar_mps: ego speed implied by the radar Doppler of the static scenery
  (mode over the cycle's points with |azimuth| ≤ 60°; empty/nan with < 20 points).
- speed_mismatch: 1 while |v_radar − v_odo| > max(1 m/s, 10 % v_odo) has held for 4 consecutive cycles
  (cleared after 4 consistent cycles). Catches a wrong speed input or a radar Doppler/calibration fault,
  either of which breaks the static gate.

## Requirements under test (from the assessment)
1. Static objects > 0.6 × 0.6 × 0.6 m on the track, within 220 m, single front radar.
2. Uses radar data plus tram speed and yaw rate.
3. Objects on the track (position, size, confidence) delivered every 128 ms.
4. Degraded mode or error on sensor faults.
