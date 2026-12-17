"""Agentes tabulares (Q-learning y SARSA), políticas y evaluación."""
import copy
import numpy as np
import pandas as pd

from .env import ExoEnv, N_STATES, N_ACTIONS


class TabularAgent:
    """Q-learning (kind='q', off-policy) o SARSA (kind='sarsa', on-policy)."""

    def __init__(self, kind, rl):
        assert kind in ("q", "sarsa")
        self.kind = kind
        self.Q = np.zeros((N_STATES, N_ACTIONS))
        self.N = np.zeros((N_STATES, N_ACTIONS))
        self.gamma, self.amin, self.aexp = rl["gamma"], rl["alpha_min"], rl["alpha_exp"]

    def act(self, s, eps, rng):
        if rng.random() < eps:
            return int(rng.integers(N_ACTIONS))
        q = self.Q[s]
        best = np.flatnonzero(q == q.max())
        return int(rng.choice(best))

    def update(self, s, a, r, s2, a2, done):
        self.N[s, a] += 1
        lr = max(self.amin, (1 + self.N[s, a]) ** (-self.aexp))
        if done:
            target = r
        elif self.kind == "q":
            target = r + self.gamma * self.Q[s2].max()
        else:
            target = r + self.gamma * self.Q[s2, a2]
        self.Q[s, a] += lr * (target - self.Q[s, a])


# ------------------------------------------------------------------ políticas
def greedy_policy(Q):
    """Q: (2, 48, 4) -> política codiciosa por pierna."""
    Q = np.asarray(Q)
    return lambda s, env: np.array([int(Q[k][s[k]].argmax()) for k in range(2)])


def fixed_policy(a_idx):
    return lambda s, env: np.array([a_idx, a_idx])


def fsm_policy(table):
    """table: (2, 4) índice de alpha por fase estimada, para cada pierna."""
    table = np.asarray(table, int)
    return lambda s, env: np.array([table[k][s[k] // 12] for k in range(2)])


def table_policy(pi):
    """pi: (2, 48) acción por estado (p. ej. value iteration)."""
    pi = np.asarray(pi, int)
    return lambda s, env: np.array([pi[k][s[k]] for k in range(2)])


def random_policy(seed=0):
    rng = np.random.default_rng(seed)
    return lambda s, env: rng.integers(N_ACTIONS, size=2)


# ------------------------------------------------------------------ evaluación
def run_episode(env, policy, seed, d_aff=None, log=False):
    s = env.reset(seed, d_aff=d_aff, log=log)
    done = False
    while not done:
        s, r, done = env.step(policy(s, env))
    return env.episode_metrics()


def evaluate(env, policy, seeds, **extra):
    rows = []
    for sd in seeds:
        m = run_episode(env, policy, int(sd))
        m.update({"semilla_ep": int(sd), **extra})
        rows.append(m)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ entrenamiento
def train(cfg, hmm, kappa, seed, kind, env=None, verbose=False):
    """Entrena un agente por pierna. Devuelve dict con Q (mejor), curva y evaluaciones."""
    rl = cfg["rl"]
    env = env or ExoEnv(cfg, hmm, kappa)
    rng = np.random.default_rng(seed)
    agents = [TabularAgent(kind, rl), TabularAgent(kind, rl)]
    n_ep = rl["n_episodes"]
    n_decay = max(1, int(rl["eps_frac"] * n_ep))
    eval_seeds = rl["eval_seed0"] + np.arange(rl["n_eval"])
    best = (-np.inf, None, -1)
    curve, evals = [], []

    def do_eval(ep):
        nonlocal best
        Q = np.stack([ag.Q for ag in agents])
        df = evaluate(env, greedy_policy(Q), eval_seeds)
        score = df["retorno_total"].mean()
        evals.append({"episodio": ep, "retorno_eval": score,
                      "rmse_knee_R_eval": df["rmse_knee_R"].mean()})
        if score > best[0]:
            best = (score, Q.copy(), ep)

    for ep in range(n_ep):
        eps = rl["eps_ini"] + (rl["eps_fin"] - rl["eps_ini"]) * min(1.0, ep / n_decay)
        s = env.reset(int(seed * 100_000 + ep))
        a = np.array([agents[k].act(s[k], eps, rng) for k in range(2)])
        done = False
        while not done:
            s2, r, done = env.step(a)
            a2 = np.array([agents[k].act(s2[k], eps, rng) for k in range(2)])
            for k in range(2):
                agents[k].update(s[k], a[k], r[k], s2[k], a2[k], done)
            s, a = s2, a2
        m = env.episode_metrics()
        curve.append({"episodio": ep, "epsilon": eps, "retorno_L": m["retorno_L"],
                      "retorno_R": m["retorno_R"], "retorno_total": m["retorno_total"],
                      "rmse_knee_R": m["rmse_knee_R"], "energia_J_R": m["energia_J_R"],
                      "violaciones_R": m["violaciones_R"]})
        if (ep + 1) % rl["eval_every"] == 0 or ep == n_ep - 1:
            do_eval(ep)
            if verbose:
                print(f"  [{kind} k={kappa} s={seed}] ep {ep+1}/{n_ep} eval={evals[-1]['retorno_eval']:.1f}")
    curve = pd.DataFrame(curve)
    evals = pd.DataFrame(evals)
    return {"Q": best[1], "Q_final": np.stack([ag.Q for ag in agents]),
            "N": np.stack([ag.N for ag in agents]), "mejor_episodio": best[2],
            "curva": curve, "evals": evals}
