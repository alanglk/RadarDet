"""
RadarDet graph stopping_speed

Maximum tram speed that still allows stopping d_m metres before an object detected at distance d:

    d = d_m + v*t_r + v^2/(2a)   ->   v_max = a * (-t_r + sqrt(t_r^2 + 2*(d - d_m)/a))

with t_r = system latency + communication + action time, for a driver warning and for automatic braking.

Run it as:
    python3 tools/graph_stopping_speed.py   # -> output/stopping_speed.png
"""
import os
import numpy as np
import matplotlib.pyplot as plt

D_REQ   = 220.0     # Detection distance requirement (m)
D_M     = 5.0       # Stopping margin before the object (m)

T_SYS   = 0.288     # Radar echo -> confirmed object published, timing case C (s)
T_COM   = 0.1       # Bus transmission + decision (s)

A_BRAKE = 1.2       # Average train braking deceleration

# label: (total reaction time t_r in s, deceleration a in m/s^2, colour)
CASES = {
    "Aviso al conductor":   (T_SYS + T_COM + 1.5, A_BRAKE, "#001D30"),
    "Frenado automático":   (T_SYS + T_COM + 0.5, A_BRAKE, "#0E7490"),
}


def max_speed_kmh(d, t_r, a):
    """Largest speed (km/h) from which the tram stops D_M metres before an object detected at distance d."""
    v = a * (-t_r + np.sqrt(t_r**2 + 2 * np.maximum(d - D_M, 0.0) / a))
    return v * 3.6


d = np.linspace(0, 300, 600)  # detection distance (m)
fig, ax = plt.subplots(figsize=(7, 4))
for label, (t_r, a, color) in CASES.items():
    v_req = max_speed_kmh(D_REQ, t_r, a)
    print(f"{label}: {v_req:.1f} km/h at {D_REQ:.0f} m")
    ax.plot(d, max_speed_kmh(d, t_r, a), color=color, lw=2, label=label)
    ax.plot(D_REQ, v_req, "o", color=color)
    ax.annotate(f"{v_req:.0f} km/h", (D_REQ, v_req), xytext=(8, -14) if color == "#001D30" else (-62, 8),
                textcoords="offset points", color=color, fontweight="bold")

ax.axvline(D_REQ, color="#D92D20", ls="--", lw=1.2, label=f"Requisito: {D_REQ:.0f} m")
ax.set_xlabel("Distancia de detección (m)")
ax.set_ylabel("Velocidad máxima (km/h)")
ax.set_title(f"Velocidad máxima para parar {D_M:.0f} m antes del objeto (T_SYS = {T_SYS * 1000:.0f} ms)")
ax.set_xlim(0, 300)
ax.set_ylim(0, 100)
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize="small")
fig.tight_layout()
os.makedirs("output", exist_ok=True)
fig.savefig("output/stopping_speed.png", dpi=200, bbox_inches="tight")
plt.show()
