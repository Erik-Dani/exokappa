"""Baselines: máquina de estados (FSM) por fase y value iteration con modelo estimado."""
import itertools
import numpy as np
import pandas as pd

from .env import ExoEnv, N_STATES, N_ACTIONS
from .agents import fsm_policy, random_policy, run_episode
from .hmm import PHASES


def fsm_search(cfg, hmm, kappa=1.0, n_eps=None, seed0=70000, env=None):
    """Búsqueda exhaustiva de la tabla fase -> alpha (4^4 = 256 tablas).

    Cada tabla se aplica a ambas piernas; el puntaje se calcula por pierna, así que se
    obtiene la mejor tabla para la pierna sana y para la afectada con las mismas corridas.
    """
    n_eps = n_eps or cfg["rl"]["n_fsm_episodes"]
    env = env or ExoEnv(cfg, hmm, kappa)
    rows = []
    for tab in itertools.product(range(N_ACTIONS), repeat=4):
        pol = fsm_policy([tab, tab])
        mets = [run_episode(env, pol, seed0 + i) for i in range(n_eps)]
        row = {f"alpha_{PHASES[g]}": cfg["exo"]["alpha_levels"][tab[g]] for g in range(4)}
        row["tabla"] = "".join(map(str, tab))
        for s in "LR":
            row[f"retorno_{s}"] = np.mean([m[f"retorno_{s}"] for m in mets])
            row[f"rmse_knee_{s}"] = np.mean([m[f"rmse_knee_{s}"] for m in mets])
            row[f"energia_J_{s}"] = np.mean([m[f"energia_J_{s}"] for m in mets])
        rows.append(row)
    df = pd.DataFrame(rows)
    best = [list(map(int, df.loc[df[f"retorno_{s}"].idxmax(), "tabla"])) for s in "LR"]
    return df, np.array(best)


def estimate_model(cfg, hmm, kappa=1.0, n_eps=None, seed0=80000, env=None):
    """P_hat(s'|s,a) y R_hat(s,a) por conteo, con política aleatoria (una por pierna)."""
    n_eps = n_eps or cfg["rl"]["n_vi_episodes"]
    env = env or ExoEnv(cfg, hmm, kappa)
    C = np.zeros((2, N_STATES, N_ACTIONS, N_STATES))
    Rs = np.zeros((2, N_STATES, N_ACTIONS))
    pol = random_policy(seed0)
    for i in range(n_eps):
        s = env.reset(seed0 + i)
        done = False
        while not done:
            a = pol(s, env)
            s2, r, done = env.step(a)
            for k in range(2):
                C[k, s[k], a[k], s2[k]] += 1
                Rs[k, s[k], a[k]] += r[k]
            s = s2
    n = C.sum(-1)
    P = np.zeros_like(C)
    R = np.zeros_like(Rs)
    for k in range(2):
        rmean = Rs[k].sum() / max(1, n[k].sum())
        for s in range(N_STATES):
            for a in range(N_ACTIONS):
                if n[k, s, a] > 0:
                    P[k, s, a] = C[k, s, a] / n[k, s, a]
                    R[k, s, a] = Rs[k, s, a] / n[k, s, a]
                else:                       # par no visitado: se queda en s con R medio
                    P[k, s, a, s] = 1.0
                    R[k, s, a] = rmean
    return P, R, n


def value_iteration(P, R, gamma, tol=1e-8, max_it=10_000):
    """VI por pierna. Devuelve política (2, 48) y V (2, 48)."""
    pis, Vs = [], []
    for k in range(P.shape[0]):
        V = np.zeros(N_STATES)
        for _ in range(max_it):
            Qsa = R[k] + gamma * P[k] @ V
            Vn = Qsa.max(1)
            if np.max(np.abs(Vn - V)) < tol:
                V = Vn
                break
            V = Vn
        pis.append((R[k] + gamma * P[k] @ V).argmax(1))
        Vs.append(V)
    return np.array(pis), np.array(Vs)


def model_dataframe(P, R, n):
    rows = []
    for k, s_ in enumerate("LR"):
        for s in range(N_STATES):
            for a in range(N_ACTIONS):
                for s2 in np.flatnonzero(P[k, s, a] > 0):
                    rows.append({"pierna": s_, "s": s, "a": a, "s2": int(s2),
                                 "P": P[k, s, a, s2], "R": R[k, s, a], "n_sa": int(n[k, s, a])})
    return pd.DataFrame(rows)
