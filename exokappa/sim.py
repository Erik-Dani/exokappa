"""Núcleo de simulación: modelo + referencias + torques humano / exoesqueleto."""
import numpy as np
import mujoco

from .gait import GaitReference, pelvis_trajectory, JOINTS
from .model import build_model, sensor_index, SIDES, JOINT_NAMES

PH_ST, PH_PO, PH_SW, PH_HS = 0, 1, 2, 3


def true_phase(heel, toe):
    """Fase real a partir del contacto: (talón, punta) -> ST, PO, SW, HS."""
    if heel and toe:
        return PH_ST
    if toe:
        return PH_PO
    if heel:
        return PH_HS
    return PH_SW


class ExoSim:
    """Simulación bilateral con separación de torques humano / exo.

    Índice de pierna: 0 = izquierda (L), 1 = derecha (R).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        g, sim = cfg["geom"], cfg["sim"]
        self.ref = GaitReference(sim["cycle_T"])
        self.z_tab, self.v_auto = pelvis_trajectory(self.ref, g, sim)
        self.v = self.v_auto if sim["v_forward"] == "auto" else float(sim["v_forward"])
        self.z0 = float(self.z_tab.mean())
        self.model = build_model(cfg, self.z0)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.sidx = sensor_index(m)
        self.qadr = np.array([m.joint(j).qposadr[0] for j in JOINT_NAMES])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in JOINT_NAMES])
        self.px_adr = m.joint("pelvis_x").qposadr[0]
        self.pz_adr = m.joint("pelvis_z").qposadr[0]
        self.toe_gid = [m.geom(f"toe_{s}").id for s in SIDES]
        self.heel_gid = [m.geom(f"heel_{s}").id for s in SIDES]
        self.jnt_range = np.array([m.joint(j).range for j in JOINT_NAMES])
        h, e = cfg["human"], cfg["exo"]
        self.Kp = np.tile([h["Kp"][j] for j in JOINTS], 2)
        self.Kd = np.tile([h["Kd"][j] for j in JOINTS], 2)
        self.Ke = np.tile([e["Ke"][j] for j in JOINTS], 2)
        self.Be = np.tile([e["Be"][j] for j in JOINTS], 2)
        self.tmax = np.tile([e["tau_max"][j] for j in JOINTS], 2)
        self.dt = sim["dt"]
        self.T = sim["cycle_T"]
        self.thr = cfg["sensors"]["contact_thr"]
        self._qacc = np.zeros(self.model.nv)
        self._ff = np.zeros(self.model.nv)

    # ------------------------------------------------------------ episodio
    def reset(self, rng, d_aff=None, randomize=True):
        """Reinicia el episodio.

        d_aff: severidad del déficit de la pierna afectada (None = aleatoria en d_range).
        randomize: cadencia del usuario (T_ep = T(1±var)) y fase inicial aleatorias,
        desconocidas para el exoesqueleto (debe sincronizarse con la estimación de fase).
        """
        cfg = self.cfg
        if d_aff is None:
            d_aff = rng.uniform(*cfg["human"]["d_range"])
        if randomize:
            var = cfg["human"]["cadence_var"]
            self.T_ep = self.T * (1 + rng.uniform(-var, var))
            self.phi0 = rng.uniform(0, 1)
        else:
            self.T_ep, self.phi0 = self.T, 0.0
        self.v_ep = self.v * self.T / self.T_ep
        self.d = np.zeros(2)
        self.d[SIDES.index(cfg["human"]["leg_afectada"])] = d_aff
        self.q_star = [None, None]
        self.qd_star = [None, None]
        self.qdd_star = [None, None]
        for k in range(2):
            q_s, qd_s = self.ref.intended(self.d[k], cfg["human"])
            self.q_star[k] = q_s
            self.qd_star[k] = qd_s * (self.T / self.T_ep)          # cadencia del episodio
            self.qdd_star[k] = np.gradient(self.qd_star[k], axis=0) * self.ref.N / self.T_ep
        self.d_vec = np.repeat(self.d, 3)
        self.eta = np.zeros(6)
        self.rng = rng
        self.t = 0.0
        mujoco.mj_resetData(self.model, self.data)
        q, qd = self.reference(self.phases(0.0), nominal=False)
        self.data.qpos[self.qadr] = q
        self.data.qvel[self.vadr] = qd
        self.data.qpos[self.pz_adr] = self._pelvis_z(0.0) - self.z0
        self.data.qvel[self.px_adr] = self.v_ep
        self.data.ctrl[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def phases(self, t):
        """Fase de reloj (intención del humano) de cada pierna; la derecha desfasada medio ciclo."""
        p = (self.phi0 + t / self.T_ep) % 1.0
        return np.array([p, (p + 0.5) % 1.0])

    def _pelvis_z(self, t):
        return self.z_tab[self.ref.idx(self.phases(t)[0])]

    def reference(self, phis, nominal=True):
        """Ángulos y velocidades de referencia (6,) para las fases dadas."""
        q = np.empty(6)
        qd = np.empty(6)
        for k in range(2):
            i = self.ref.idx(phis[k])
            if nominal:
                q[3 * k:3 * k + 3] = self.ref.q_nom[i]
                qd[3 * k:3 * k + 3] = self.ref.qd_nom[i]
            else:
                q[3 * k:3 * k + 3] = self.q_star[k][i]
                qd[3 * k:3 * k + 3] = self.qd_star[k][i]
        return q, qd

    # ------------------------------------------------------------ torques
    def tau_exo(self, alpha6, q_meas, qd_meas, q_ref, qd_ref):
        tau = alpha6 * (self.Ke * (q_ref - q_meas) + self.Be * (qd_ref - qd_meas))
        return np.clip(tau, -self.tmax, self.tmax)

    def step(self, tau_exo):
        """Un paso de física con el torque del exo dado. Devuelve tau_hum."""
        d = self.data
        cfg = self.cfg["human"]
        q = d.qpos[self.qadr]
        qd = d.qvel[self.vadr]
        self._ph = self.phases(self.t)
        qs, qds = self.reference(self._ph, nominal=False)
        self.eta = cfg["ar_rho"] * self.eta + cfg["ar_sigma"] * np.sqrt(1 - cfg["ar_rho"] ** 2) * \
            self.rng.standard_normal(6)
        # Prealimentación del humano: dinámica inversa de su trayectoria deseada
        # (M q̈* + sesgo de gravedad/Coriolis), debilitada por el déficit igual que el PD
        for k in range(2):
            self._qacc[self.vadr[3 * k:3 * k + 3]] = self.qdd_star[k][self.ref.idx(self._ph[k])]
        mujoco.mj_mulM(self.model, d, self._ff, self._qacc)
        ff = cfg["grav_comp"] * (self._ff[self.vadr] + d.qfrc_bias[self.vadr])
        tau_h = (1 - self.d_vec) * (self.Kp * (qs - q) + self.Kd * (qds - qd) + ff) + self.eta
        d.ctrl[0] = self.v_ep * (self.t + self.dt)
        d.ctrl[1] = self._pelvis_z(self.t + self.dt) - self.z0 - self.cfg["sim"]["pelvis_preload"]
        d.ctrl[2:] = tau_h + tau_exo
        mujoco.mj_step(self.model, d)
        self.t += self.dt
        return tau_h

    # ------------------------------------------------------------ lecturas reales
    def q(self):
        return self.data.qpos[self.qadr].copy()

    def qd(self):
        return self.data.qvel[self.vadr].copy()

    def contacts(self):
        """Contacto real (bool) [heel_L, toe_L, heel_R, toe_R]."""
        sd, si = self.data.sensordata, self.sidx
        return np.array([sd[si[f"touch_{c}"]][0] > self.thr
                         for c in ("heel_L", "toe_L", "heel_R", "toe_R")])

    def true_phases(self):
        c = self.contacts()
        return np.array([true_phase(c[0], c[1]), true_phase(c[2], c[3])])

    def toe_height(self):
        r = self.cfg["geom"]["contact_r"]
        return np.array([self.data.geom_xpos[g][2] - r for g in self.toe_gid])

    def near_limit(self, margin=0.02):
        q = self.data.qpos[self.qadr]
        lo = q < self.jnt_range[:, 0] + margin
        hi = q > self.jnt_range[:, 1] - margin
        return (lo | hi).reshape(2, 3).any(1)
