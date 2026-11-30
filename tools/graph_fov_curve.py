"""
RadarDet graph fov_curve

How much track the radar sees on a curve of radius R for several half fields of view (fov).
A point s metres ahead is seen at theta = s / (2R) from the radar axis, so:

    visible track = 2 R fov,    minimum radius to see S metres = S / (2 fov)

Valid for fov <= 90 deg. Ignores range-dependent FOV, mounting offset and transition curves.

Run it as:
    python3 tools/graph_fov_curve.py        # -> table on stdout + output/fov_curve.png
"""
import os
import numpy as np
import matplotlib.pyplot as plt

S = 220.0                              # required detection distance (m)
FOVS = [10, 20, 30, 50, 60]            # candidate half fields of view (deg); ARS 548: +-50 deg
DISTANCES = [50, 100, 150, 220]        # look-ahead distances for the required-FOV panel (m)
RADII = [25, 50, 100, 250, 500, 1000]  # curve radii for the table (m)
URBAN_R = 50.0                         # radii below this: typical urban tram curves (m)

# ---------------------------------------------------------------- table
print(f"Minimum curve radius to see {S:.0f} m of track:")
for f in FOVS:
    print(f"  +-{f:>2} deg -> R >= {S / (2 * np.radians(f)):6.0f} m")

print(f"\nVisible track (m), capped at {S:.0f} m:")
print(f"{'R (m)':>7}" + "".join(f"{'+-' + str(f) + ' deg':>11}" for f in FOVS))
for r in RADII:
    print(f"{r:>7}" + "".join(f"{min(S, 2 * r * np.radians(f)):>11.0f}" for f in FOVS))

# ---------------------------------------------------------------- figure
R = np.geomspace(10, 2000, 500)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

for f in FOVS:
    r_min = S / (2 * np.radians(f))
    ax1.plot(R, 2 * R * np.radians(f), label=f"+-{f} deg  ({S:.0f} m from R = {r_min:.0f} m)")
ax1.axhline(S, color="grey", ls="--", label=f"Requirement: {S:.0f} m")
ax1.set_ylim(0, 300)
ax1.set_ylabel("Visible track ahead (m)")
ax1.set_title("(a) Track length inside the field of view")

for s in DISTANCES:
    ax2.plot(R, np.degrees(s / (2 * R)), label=f"{s} m ahead")
for f in FOVS:
    ax2.axhline(f, color="grey", lw=0.6, ls=":")
ax2.set_ylim(0, 90)
ax2.set_yticks(range(0, 91, 10))
ax2.set_ylabel("Required half field of view (deg)")
ax2.set_title("(b) Field of view needed to see the track")

for ax in (ax1, ax2):
    ax.axvspan(R[0], URBAN_R, color="tab:red", alpha=0.07, label=f"Urban curves (R < {URBAN_R:.0f} m)")
    ax.set_xscale("log")
    ax.set_xlabel("Curve radius R (m)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize="small")

fig.tight_layout()
os.makedirs("output", exist_ok=True)
fig.savefig("output/fov_curve.png", dpi=150, bbox_inches="tight")
plt.show()
