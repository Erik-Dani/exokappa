"""Referencias de marcha (sana y con déficit) y cinemática plana de la pierna.

Convención de ángulos (grados en las tablas, radianes en la simulación):
  cadera  q_h > 0 : flexión (el muslo va hacia adelante)
  rodilla q_k > 0 : flexión
  tobillo q_a > 0 : dorsiflexión (punta del pie hacia arriba)
phi = 0 corresponde al contacto inicial (talón) de esa pierna.
"""
import numpy as np
from scipy.interpolate import CubicSpline

# Puntos clave aproximados de marcha normal (Perry & Burnfield), phi en [0, 1)
_KEYS = {
    "hip":   [(0.00, 25), (0.15, 22), (0.35, 5), (0.52, -10), (0.62, -3),
              (0.75, 18), (0.87, 28), (1.00, 25)],
    "knee":  [(0.00, 3), (0.12, 17), (0.25, 10), (0.40, 5), (0.52, 18),
              (0.62, 40), (0.72, 62), (0.82, 46), (0.92, 12), (1.00, 3)],
    "ankle": [(0.00, 3), (0.07, -5), (0.25, 4), (0.45, 10), (0.55, 0),
              (0.62, -15), (0.70, -2), (0.78, 8), (0.90, 9), (1.00, 3)],
}
JOINTS = ("hip", "knee", "ankle")


def _bump(phi, a, b):
    """Ventana coseno suave que vale 1 en el centro de [a, b] y 0 fuera."""
    x = (phi - a) / (b - a)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.clip(x, 0, 1))
    return np.where((x >= 0) & (x <= 1), w, 0.0)


class GaitReference:
    """Tablas precalculadas de la referencia en N puntos de fase."""

    def __init__(self, cycle_T, N=1000):
        self.T = cycle_T
        self.N = N
        self.phi = np.arange(N) / N
        q, dq = [], []
        for j in JOINTS:
            p, v = zip(*_KEYS[j])
            cs = CubicSpline(p, v, bc_type="periodic")
            q.append(cs(self.phi))
            dq.append(cs(self.phi, 1) / cycle_T)          # deg/s
        self.q_nom_deg = np.stack(q, 1)                   # (N, 3)
        self.q_nom = np.deg2rad(self.q_nom_deg)
        self.qd_nom = np.deg2rad(np.stack(dq, 1))

    def deficit_offset_deg(self, d, hcfg):
        """Desviación de la trayectoria que intenta el humano con déficit d."""
        phi = self.phi
        off = np.zeros((self.N, 3))
        off[:, 0] = -hcfg["hip_flex_loss_deg"] * d * _bump(phi, 0.62, 1.0)
        off[:, 1] = -hcfg["knee_flex_loss_deg"] * d * _bump(phi, 0.58, 0.90)
        off[:, 2] = +hcfg["pushoff_loss_deg"] * d * _bump(phi, 0.48, 0.72)
        return off

    def intended(self, d, hcfg):
        """(q*, qd*) en rad para un déficit d."""
        off = self.deficit_offset_deg(d, hcfg)
        q = self.q_nom_deg + off
        dq = np.gradient(q, axis=0) * self.N / self.T
        return np.deg2rad(q), np.deg2rad(dq)

    def idx(self, phi):
        return int(phi * self.N) % self.N


# ---------------------------------------------------------------- cinemática
def _rot(x, z, th):
    """Rota el punto local (x, z) un ángulo th (convención del modelo, eje -y)."""
    c, s = np.cos(th), np.sin(th)
    return x * c - z * s, x * s + z * c


def leg_points(q, g):
    """Posiciones (x, z) relativas a la cadera de rodilla, tobillo, talón y punta.

    q: array (..., 3) en rad.  g: CFG["geom"].
    """
    qh, qk, qa = q[..., 0], q[..., 1], q[..., 2]
    t1, t2, t3 = qh, qh - qk, qh - qk + qa
    kx, kz = _rot(0.0, -g["L_thigh"], t1)
    ax, az = _rot(0.0, -g["L_shank"], t2)
    ax, az = kx + ax, kz + az
    hx, hz = _rot(-g["heel_back"], -g["foot_drop"], t3)
    tx, tz = _rot(g["toe_front"], -g["foot_drop"], t3)
    return {"knee": (kx, kz), "ankle": (ax, az),
            "heel": (ax + hx, az + hz), "toe": (ax + tx, az + tz)}


def pelvis_trajectory(ref, g, sim):
    """Altura de la pelvis (tabla en fase del ciclo de la pierna izquierda) y velocidad
    de avance que hacen el pie de apoyo cinemáticamente consistente."""
    N = ref.N
    qL = ref.q_nom
    qR = np.roll(ref.q_nom, -N // 2, axis=0)      # pierna derecha desfasada medio ciclo
    depth, footx = [], []
    for q in (qL, qR):
        p = leg_points(q, g)
        low = np.minimum(p["heel"][1], p["toe"][1]) - g["contact_r"]
        depth.append(-low)
        lowx = np.where(p["heel"][1] < p["toe"][1], p["heel"][0], p["toe"][0])
        footx.append(lowx)
    depth = np.stack(depth)
    stance = np.argmax(depth, axis=0)              # pierna que soporta en cada instante
    z = depth.max(0) - sim["penetration"]
    # velocidad media del pie de apoyo respecto a la cadera (debe ser -v)
    fx = np.stack(footx)
    dfx = np.gradient(fx, axis=1) * N / ref.T
    v_auto = float(-np.median(dfx[stance, np.arange(N)]))
    return z, v_auto
