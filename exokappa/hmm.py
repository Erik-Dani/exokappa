"""HMM de fases de marcha: calibración por máxima verosimilitud, filtro hacia adelante y
métricas de medición (exactitud, NLL, latencia del contacto inicial)."""
import numpy as np
import pandas as pd

K = 4
PHASES = ["STANCE", "PUSH_OFF", "SWING", "HEEL_STRIKE"]
SW = 2


def prior_A(fracciones, T, dt):
    """A cíclica izquierda-derecha con a_ii = 1 - dt/T_i (prior teórico)."""
    A = np.zeros((K, K))
    for i, f in enumerate(fracciones):
        a = max(0.0, 1 - dt / (f * T))
        A[i, i] = a
        A[i, (i + 1) % K] = 1 - a
    return A


class GaitHMM:
    def __init__(self, reg=1e-3):
        self.reg = reg

    # ------------------------------------------------------------ calibración
    def fit(self, X, Z, A_prior=None, prior_weight=10.0):
        """X: (n, F) características; Z: (n,) fase real; secuencias concatenadas con
        marcas de inicio en self.starts (opcional)."""
        X, Z = np.asarray(X, float), np.asarray(Z, int)
        F = X.shape[1]
        self.mu = np.zeros((K, F))
        self.Sigma = np.zeros((K, F, F))
        for g in range(K):
            Xg = X[Z == g]
            if len(Xg) < 2:          # fase no observada: emisión amplia
                self.mu[g] = X.mean(0)
                self.Sigma[g] = np.cov(X.T) + np.eye(F)
                continue
            self.mu[g] = Xg.mean(0)
            self.Sigma[g] = np.cov(Xg.T) + self.reg * np.eye(F)
        # A por conteo de transiciones (+ prior teórico como pseudo-conteos)
        C = np.zeros((K, K))
        valid = getattr(self, "_valid", np.ones(len(Z) - 1, bool))
        for a, b, v in zip(Z[:-1], Z[1:], valid):
            if v:
                C[a, b] += 1
        if A_prior is not None:
            C += prior_weight * A_prior
        C += 1e-3
        self.A = C / C.sum(1, keepdims=True)
        self.pi = np.bincount(Z, minlength=K) / len(Z)
        self._prep()
        return self

    def fit_sequences(self, seqs, A_prior=None):
        """seqs: lista de (X_i, Z_i). No cuenta transiciones entre secuencias."""
        X = np.concatenate([s[0] for s in seqs])
        Z = np.concatenate([s[1] for s in seqs])
        valid = []
        for s in seqs:
            valid += [True] * (len(s[1]) - 1) + [False]
        self._valid = np.array(valid[:-1])
        return self.fit(X, Z, A_prior)

    def _prep(self):
        self.Sinv = np.linalg.inv(self.Sigma)
        sign, logdet = np.linalg.slogdet(self.Sigma)
        F = self.mu.shape[1]
        self.lognorm = -0.5 * (logdet + F * np.log(2 * np.pi))
        self.logA = np.log(self.A)

    # ------------------------------------------------------------ filtro
    def loglik(self, x):
        d = x[None, :] - self.mu
        return self.lognorm - 0.5 * np.einsum("kf,kfg,kg->k", d, self.Sinv, d)

    def init_belief(self):
        return self.pi.copy()

    def step(self, b, x):
        """b_t ∝ N(x; mu, Sigma) ⊙ (b_{t-1} A). Devuelve la nueva creencia."""
        ll = self.loglik(x)
        pred = b @ self.A
        w = np.log(pred + 1e-300) + ll
        w -= w.max()
        bn = np.exp(w)
        return bn / bn.sum()

    # ------------------------------------------------------------ persistencia
    def to_dict(self):
        return {"mu": self.mu, "Sigma": self.Sigma, "A": self.A, "pi": self.pi,
                "phi_ic": np.broadcast_to(getattr(self, "phi_ic", 0.0), (2,)).astype(float),
                "phi_to": np.broadcast_to(getattr(self, "phi_to", 0.6), (2,)).astype(float)}

    def save(self, path):
        np.savez(path, **self.to_dict())

    @classmethod
    def load(cls, path):
        z = np.load(path)
        h = cls()
        h.mu, h.Sigma, h.A, h.pi = z["mu"], z["Sigma"], z["A"], z["pi"]
        h.phi_ic = np.asarray(z["phi_ic"], float)
        h.phi_to = np.asarray(z["phi_to"], float)
        h._prep()
        return h

    def params_dataframe(self, features):
        rows = []
        for g in range(K):
            for i, f in enumerate(features):
                rows.append({"tipo": "mu", "fase": PHASES[g], "fila": f, "col": "", "valor": self.mu[g, i]})
                for j, f2 in enumerate(features):
                    rows.append({"tipo": "Sigma", "fase": PHASES[g], "fila": f, "col": f2,
                                 "valor": self.Sigma[g, i, j]})
            for h in range(K):
                rows.append({"tipo": "A", "fase": PHASES[g], "fila": PHASES[g], "col": PHASES[h],
                             "valor": self.A[g, h]})
            rows.append({"tipo": "pi", "fase": PHASES[g], "fila": "", "col": "", "valor": self.pi[g]})
        for name in ("phi_ic", "phi_to"):
            for k, s_ in enumerate("LR"):
                rows.append({"tipo": name, "fase": "", "fila": s_, "col": "",
                             "valor": float(np.broadcast_to(getattr(self, name, 0.0), (2,))[k])})
        return pd.DataFrame(rows)


# ---------------------------------------------------------------- métricas
def ic_events(z, min_sw=5):
    """Índices de contacto inicial (apoyo de talón): paso de SWING a STANCE o HEEL_STRIKE
    después de al menos min_sw decisiones en SWING (descarta roces de la punta)."""
    z = np.asarray(z)
    out, run = [], 0
    for j in range(1, len(z)):
        run = run + 1 if z[j - 1] == SW else 0
        if run >= min_sw and z[j] in (0, 3):
            out.append(j)
    return np.array(out, int)


def to_events(z, min_st=5):
    """Índices de despegue (toe-off): paso a SWING tras >= min_st decisiones con contacto."""
    z = np.asarray(z)
    out, run = [], 0
    for j in range(1, len(z)):
        run = run + 1 if z[j - 1] != SW else 0
        if run >= min_st and z[j] == SW:
            out.append(j)
    return np.array(out, int)


def circ_mean(p):
    p = np.asarray(p, float)
    return float(np.angle(np.mean(np.exp(2j * np.pi * p))) / (2 * np.pi) % 1) if len(p) else 0.0


def phase_metrics(z_true, z_est, belief, dt, tol_ms, min_sw=5):
    """Exactitud, NLL de la fase real, latencia y tasa de detección del contacto inicial."""
    z_true, z_est = np.asarray(z_true), np.asarray(z_est)
    acc = float((z_true == z_est).mean())
    b = np.asarray(belief)
    nll = float(-np.mean(np.log(b[np.arange(len(z_true)), z_true] + 1e-12)))
    ev_t, ev_e = ic_events(z_true, min_sw), ic_events(z_est, min_sw)
    tol = int(round(tol_ms / 1000 / dt))
    lat, det = [], 0
    for i in ev_t:
        cand = ev_e[np.abs(ev_e - i) <= tol]
        if len(cand):
            j = cand[np.argmin(np.abs(cand - i))]
            lat.append((j - i) * dt * 1000)
            det += 1
    n_fp = max(0, len(ev_e) - det)
    return {"exactitud": acc, "nll": nll,
            "latencia_ic_ms": float(np.mean(lat)) if lat else np.nan,
            "latencia_ic_abs_ms": float(np.mean(np.abs(lat))) if lat else np.nan,
            "tasa_deteccion_ic": det / len(ev_t) if len(ev_t) else np.nan,
            "falsos_ic": n_fp, "n_ic": len(ev_t)}


def confusion(z_true, z_est):
    C = np.zeros((K, K), int)
    for a, b in zip(z_true, z_est):
        C[a, b] += 1
    return C
