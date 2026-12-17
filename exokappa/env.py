"""Entorno MDP bilateral: un agente de asistencia por pierna.

Estado por pierna  s = 12*fase_est + 4*bin_error + alpha_prev   (4 x 3 x 4 = 48)
Acción por pierna  a in {0,1,2,3} -> alpha in {0, 1/3, 2/3, 1}
Decisión cada dt_decision (5 pasos de física). La fase la estima la HMM con sensores
ruidosos; el exo genera su referencia con una fase continua estimada phi_hat que se
sincroniza en cada contacto inicial detectado.
"""
import numpy as np
import pandas as pd

from .sim import ExoSim, PH_SW
from .sensors import SensorModel
from .hmm import phase_metrics, ic_events

N_STATES, N_ACTIONS = 48, 4


def encode_state(phase, err_bin, a_prev):
    return 12 * phase + 4 * err_bin + a_prev


class ExoEnv:
    def __init__(self, cfg, hmm=None, kappa=1.0, oracle=False, sim=None):
        """oracle=True: el exo usa la fase real y el reloj real del usuario (sin HMM).
        kappa escala el ruido de los sensores (0 = sensores ideales)."""
        self.cfg = cfg
        self.sim = sim or ExoSim(cfg)
        self.hmm = hmm
        self.oracle = oracle or hmm is None
        self.kappa = kappa
        self.sens = SensorModel(cfg, kappa, self.sim)
        self.alphas = np.array(cfg["exo"]["alpha_levels"])
        self.n_sub = cfg["sim"]["steps_per_decision"] if "steps_per_decision" in cfg["sim"] else \
            int(round(cfg["sim"]["dt_decision"] / cfg["sim"]["dt"]))
        self.dt_dec = cfg["sim"]["dt_decision"]
        self.n_dec = int(round(cfg["sim"]["cycle_T"] * cfg["sim"]["n_cycles"] / self.dt_dec))
        m = cfg["mdp"]
        self.bins = np.array(m["err_bins_deg"])
        self.w = (m["w_e"], m["w_u"], m["w_j"], m["C_viol"])
        self.sw_win = m["swing_window"]
        self.min_sw = cfg["hmm"]["min_swing_dec"]

    # ------------------------------------------------------------------ reset
    def reset(self, seed, d_aff=None, log=False):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.sim.reset(rng, d_aff)
        self.sens.reset(rng)
        self.k = 0
        self.a_prev = np.zeros(2, int)
        T = self.sim.T
        self.T_hat = np.full(2, T)
        if self.oracle:
            self.phi_hat = self.sim.phases(0.0)
        else:
            self.phi_hat = np.array([0.0, 0.5])      # el exo arranca sin sincronizar
        self.phi_ic = np.broadcast_to(getattr(self.hmm, "phi_ic", 0.0), (2,)).astype(float) \
            if self.hmm is not None else np.zeros(2)
        self.t_last_ic = np.full(2, -np.inf)
        self.sw_run = np.zeros(2, int)
        self.st_run = np.zeros(2, int)
        self.synced = np.full(2, self.oracle)       # sin sincronizar, el exo queda transparente
        self.phi_to = np.broadcast_to(getattr(self.hmm, "phi_to", 0.6), (2,)).astype(float) \
            if self.hmm is not None else np.full(2, 0.6)
        self.b = [self.hmm.init_belief() for _ in range(2)] if not self.oracle else None
        q_meas, _ = self.sens.encoders()
        feats, _, _, _ = self.sens.read(q_meas)
        self.z_true = self.sim.true_phases()
        self.z_est = self._update_phase(feats, first=True)
        # acumuladores de métricas
        self.acc = {k: np.zeros(2) for k in ("e2_h", "e2_k", "e2_a", "energy", "viol",
                                             "stance", "ret", "n_sub")}
        self.min_clear = np.full(2, np.inf)
        self.hist_true, self.hist_est, self.hist_b = [[], []], [[], []], [[], []]
        self.feats_log = [[], []]
        self.hist_phi = [[], []]
        self.log = [] if log else None
        self._record(feats)
        return self._states(q_meas)

    # ------------------------------------------------------------------ fase
    def _update_phase(self, feats, first=False):
        if self.oracle:
            return self.sim.true_phases()
        z = np.empty(2, int)
        for k in range(2):
            self.b[k] = self.hmm.step(self.b[k], feats[k]) if not first else \
                self.hmm.step(self.hmm.init_belief(), feats[k])
            z[k] = int(np.argmax(self.b[k]))
        if not first:
            t = self.sim.t
            for k in range(2):
                prev = self.z_est[k]
                self.sw_run[k] = self.sw_run[k] + 1 if prev == PH_SW else 0
                self.st_run[k] = self.st_run[k] + 1 if prev != PH_SW else 0
                # contacto inicial: talón tras >= min_sw decisiones en SWING
                if self.sw_run[k] >= self.min_sw and z[k] in (0, 3):
                    gap = t - self.t_last_ic[k]
                    if 0.7 * self.sim.T < gap < 1.3 * self.sim.T:
                        self.T_hat[k] = 0.7 * self.T_hat[k] + 0.3 * gap
                    self.phi_hat[k] = self.phi_ic[k]
                    self.t_last_ic[k] = t
                    self.synced[k] = True
                # despegue: SWING tras >= min_sw decisiones con contacto
                elif self.st_run[k] >= self.min_sw and z[k] == PH_SW and self.synced[k]:
                    self.phi_hat[k] = self.phi_to[k]
        return z

    def _states(self, q_meas):
        s = np.empty(2, int)
        for k in range(2):
            i = self.sim.ref.idx(self.phi_hat[k])
            e = abs(np.rad2deg(q_meas[3 * k + 1] - self.sim.ref.q_nom[i, 1]))
            s[k] = encode_state(self.z_est[k], int(np.searchsorted(self.bins, e)), self.a_prev[k])
        self.err_meas = e
        return s

    def _record(self, feats):
        for k in range(2):
            self.hist_true[k].append(int(self.z_true[k]))
            self.hist_est[k].append(int(self.z_est[k]))
            if not self.oracle:
                self.hist_b[k].append(self.b[k].copy())
            self.feats_log[k].append(feats[k].copy())
            self.hist_phi[k].append(self.sim.phases(self.sim.t)[k])

    # ------------------------------------------------------------------ step
    def step(self, actions):
        sim, ref = self.sim, self.sim.ref
        actions = np.asarray(actions, int)
        alpha6 = np.repeat(self.alphas[actions] * self.synced, 3)
        e2 = np.zeros((2, 3)); tau2 = np.zeros(2); en = np.zeros(2)
        viol = np.zeros(2, bool); stance = np.zeros(2)
        for _ in range(self.n_sub):
            q_meas, qd_meas = self.sens.encoders()
            if self.oracle:
                self.phi_hat = sim.phases(sim.t)
            q_ref = np.empty(6); qd_ref = np.empty(6)
            for k in range(2):
                i = ref.idx(self.phi_hat[k])
                q_ref[3 * k:3 * k + 3] = ref.q_nom[i]
                qd_ref[3 * k:3 * k + 3] = ref.qd_nom[i] * (sim.T / self.T_hat[k])
            tau_e = sim.tau_exo(alpha6, q_meas, qd_meas, q_ref, qd_ref)
            tau_h = sim.step(tau_e)
            if not self.oracle:
                self.phi_hat = (self.phi_hat + sim.dt / self.T_hat) % 1.0
            # verdad del terreno (con la fase real del usuario)
            ph = sim.phases(sim.t)
            q, qd = sim.q(), sim.qd()
            qn, _ = sim.reference(ph, nominal=True)
            err = np.rad2deg(q - qn).reshape(2, 3)
            e2 += err ** 2
            te = tau_e.reshape(2, 3)
            tau2 += (te ** 2).sum(1)
            en += np.abs(te * qd.reshape(2, 3)).sum(1) * sim.dt
            c = sim.contacts().reshape(2, 2)
            stance += c.any(1)
            th = sim.toe_height()
            in_sw = (ph >= self.sw_win[0]) & (ph <= self.sw_win[1])
            viol |= in_sw & c.any(1)
            self.min_clear = np.where(in_sw, np.minimum(self.min_clear, th), self.min_clear)
        viol |= sim.near_limit()
        n = self.n_sub
        # recompensa por pierna
        w_e, w_u, w_j, C = self.w
        e2m = e2 / n
        r = -w_e * e2m.mean(1) - w_u * tau2 / n - w_j * (actions != self.a_prev) - C * viol
        # acumular métricas
        A = self.acc
        A["e2_h"] += e2[:, 0]; A["e2_k"] += e2[:, 1]; A["e2_a"] += e2[:, 2]
        A["energy"] += en; A["viol"] += viol; A["stance"] += stance; A["ret"] += r
        A["n_sub"] += n
        # nueva observación y fase estimada
        q_meas, _ = self.sens.encoders()
        feats, c_meas, _, _ = self.sens.read(q_meas)
        self.z_true = sim.true_phases()
        self.z_est = self._update_phase(feats)
        self.a_prev = actions.copy()
        self._record(feats)
        if self.log is not None:
            self._log_row(actions, tau_h, tau_e, c_meas, r)
        self.k += 1
        done = self.k >= self.n_dec
        return self._states(q_meas), r, done

    def _log_row(self, actions, tau_h, tau_e, c_meas, r):
        sim = self.sim
        ph = sim.phases(sim.t)
        q = sim.q()
        qn, _ = sim.reference(ph, nominal=True)
        qs, _ = sim.reference(ph, nominal=False)
        row = {"t": sim.t, "pelvis_x": sim.data.qpos[sim.px_adr],
               "pelvis_z": sim.data.qpos[sim.pz_adr] + sim.z0}
        c = sim.contacts()
        th = sim.toe_height()
        for k, s in enumerate("LR"):
            row[f"phi_{s}"] = ph[k]
            row[f"phi_hat_{s}"] = self.phi_hat[k]
            row[f"fase_real_{s}"] = int(self.z_true[k])
            row[f"fase_est_{s}"] = int(self.z_est[k])
            if self.b is not None:
                for g in range(4):
                    row[f"b{g}_{s}"] = self.b[k][g]
            row[f"alpha_{s}"] = self.alphas[actions[k]]
            row[f"r_{s}"] = r[k]
            for j, jn in enumerate(("hip", "knee", "ankle")):
                i = 3 * k + j
                row[f"q_{jn}_{s}_deg"] = np.rad2deg(q[i])
                row[f"qnom_{jn}_{s}_deg"] = np.rad2deg(qn[i])
                row[f"qstar_{jn}_{s}_deg"] = np.rad2deg(qs[i])
                row[f"tau_hum_{jn}_{s}"] = tau_h[i]
                row[f"tau_exo_{jn}_{s}"] = tau_e[i]
            row[f"heel_{s}"] = int(c[2 * k]); row[f"toe_{s}"] = int(c[2 * k + 1])
            row[f"heel_med_{s}"] = int(c_meas[2 * k]); row[f"toe_med_{s}"] = int(c_meas[2 * k + 1])
            row[f"toe_height_{s}"] = th[k]
        self.log.append(row)

    # ------------------------------------------------------------------ resumen
    def episode_metrics(self):
        A = self.acc
        out = {"d_afectada": float(self.sim.d.max()), "T_ep": self.sim.T_ep}
        n = A["n_sub"]
        for k, s in enumerate("LR"):
            out[f"rmse_hip_{s}"] = float(np.sqrt(A["e2_h"][k] / n[k]))
            out[f"rmse_knee_{s}"] = float(np.sqrt(A["e2_k"][k] / n[k]))
            out[f"rmse_ankle_{s}"] = float(np.sqrt(A["e2_a"][k] / n[k]))
            out[f"energia_J_{s}"] = float(A["energy"][k])
            out[f"violaciones_{s}"] = int(A["viol"][k])
            out[f"frac_apoyo_{s}"] = float(A["stance"][k] / n[k])
            out[f"despeje_min_cm_{s}"] = float(self.min_clear[k] * 100) if np.isfinite(self.min_clear[k]) else np.nan
            out[f"retorno_{s}"] = float(A["ret"][k])
            if not self.oracle:
                m = phase_metrics(self.hist_true[k], self.hist_est[k], self.hist_b[k],
                                  self.dt_dec, self.cfg["hmm"]["hs_tol_ms"], self.min_sw)
                for key, v in m.items():
                    out[f"{key}_{s}"] = v
        sL, sR = out["frac_apoyo_L"], out["frac_apoyo_R"]
        out["indice_simetria_pct"] = float(200 * abs(sL - sR) / (sL + sR + 1e-9))
        out["retorno_total"] = out["retorno_L"] + out["retorno_R"]
        return out

    def log_dataframe(self):
        return pd.DataFrame(self.log)
