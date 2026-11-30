"""
RadarDet graph rcs_range

Maximum detection range vs object RCS for an example automotive radar (Continental ARS 548 RDI),
from the radar range equation solved for the range:

    R_max^4 = EIRP * G_rx * lambda^2 * sigma * T_int / ((4 pi)^3 * k * T * NF * L * SNR_det)

sigma (object RCS) is the x axis. System losses L are calibrated from published measurements.
Reference: https://www.everythingrf.com/community/what-is-the-radar-range-equation

Run it as:
    python3 tools/graph_rcs_range.py        # -> output/rcs_range.png
"""
import os
import math
import numpy as np
import matplotlib.pyplot as plt


def from_db(x):
    return 10 ** (x / 10)

def r_max(rcs, eirp, g_rx, freq, t_int, nf, loss, snr_det):
    """Radar range equation: the farthest distance (m) where the SNR still reaches snr_det."""
    lam = 3e8 / freq
    k_t = 1.380649e-23 * 290
    return (eirp * g_rx * lam**2 * rcs * t_int / ((4 * math.pi) ** 3 * k_t * nf * loss * snr_det)) ** 0.25


# Assumed to match the TI's radar to match its 
#   own tests (car seen at 350 m, SNR 14 dB, TIDUEN5).
LOSS = from_db(13.6)

# Continental ARS 548 RDI.
ARS548 = dict(eirp=from_db(35) / 1000,   # datasheet: EIRP <= 35 dBm (3.16 W)
              g_rx=16 * from_db(12),     # datasheet: 16 RX antennas; 12 dBi each ASSUMED (same as TI)
              freq=76.5e9,               # datasheet: 76-77 GHz
              t_int=0.010,               # ASSUMED: 10 ms of its 50 ms cycle
              nf=from_db(14),            # ASSUMED: same chip class as TI (14 dB)
              loss=LOSS,                 # ASSUMED
              snr_det=from_db(15))       # Detection threshold (15 dB)


# Numbers
r_car       = r_max(10.0, **ARS548)
r_person    = [r_max(s, **ARS548) for s in (0.20, 0.25)]    # adult, JRC report (-7 to -6 dBsm)
r_child     = r_max(0.05, **ARS548)                         # child dummy, JRC report
rcs_220     = 10.0 * (220 / r_car) ** 4                     # RCS that reaches exactly 220 m

print(f"car 10 m²: {r_car:.0f} m")
print(f"person 0.20-0.25 m²: {r_person[0]:.0f}-{r_person[1]:.0f} m,  child 0.05 m²: {r_child:.0f} m")
print(f"to reach 220 m the object needs >= {rcs_220:.1f} m²")


# Plotting
CYAN, RED, YELLOW, GREY = "#0E7490", "#D92D20", "#FEDB00", "#5B6670"

rcs_dbsm    = np.linspace(-20, 14, 200)
ranges      = r_max(10 ** (rcs_dbsm / 10), **ARS548)

fig, ax = plt.subplots(figsize=(7, 4))
ax.axvspan(-13, -10, color=YELLOW, alpha=0.25)
ax.axvspan(-7, -6, color=YELLOW, alpha=0.6)
ax.text(-11.5, 385, "Niño", ha="center", va="top")
ax.text(-6.5, 385, "Adulto", ha="center", va="top")
ax.axhline(220, color=RED, ls="--", lw=1.5)
ax.text(-19.5, 228, "Requisito 220 m", color=RED, fontweight="bold")
ax.plot(rcs_dbsm, ranges, color=CYAN, lw=2.5)

for x, y, label, ha, dy in [(-6.5, np.mean(r_person), f"≈ {r_person[0]:.0f}–{r_person[1]:.0f} m", "left", -25),
                            (10 * math.log10(rcs_220), 220, f"220 m con ≥ {rcs_220:.1f} m² ({10*math.log10(rcs_220):.1f} dBsm)".replace(".", ","), "right", 25),
                            (10, r_car, f"Coche: {r_car:.0f} m", "right", 20)]:
    ax.plot(x, y, "o", color=CYAN)
    ax.text(x + (0.5 if ha == "left" else -0.5), y + dy, label, color=CYAN, fontweight="bold", ha=ha)

ax.set_xlim(-20, 14)
ax.set_ylim(0, 400)
ax.set_xlabel("RCS (dBsm)", color=GREY)
ax.set_ylabel("Alcance máximo (m)", color=GREY)
ax.grid(axis="y", alpha=0.3)

for side in ("top", "right"):
    ax.spines[side].set_visible(False)

ax.set_title("Alcance máximo de detección según el RCS, ARS 548 RDI", loc="left", fontweight="bold")
fig.tight_layout()
os.makedirs("output", exist_ok=True)
fig.savefig("output/rcs_range.png", dpi=200)
plt.show()
