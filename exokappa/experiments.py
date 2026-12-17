"""Experimentos del artículo. Cada función guarda sus CSV en la carpeta de la corrida.

exp1  Validación del modelo (marcha sana / con déficit / con exo)        -> Sección II
exp2  Calibración y desempeño de la HMM de fases vs kappa                -> Sección III, Fig. 2
exp3  Políticas fijas (alpha constante) vs kappa                         -> ajuste de la recompensa
exp4  Máquina de estados (FSM) por búsqueda exhaustiva a kappa = 1       -> baseline
exp5  Q-learning y SARSA (MVP) a kappa = 1                               -> H1
exp6  Value iteration con P_hat estimado a kappa = 1                     -> H3
exp7  Barrido kappa x semillas x métodos (+ prueba de Welch y kappa*)    -> Tabla I, Fig. 3
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy import stats

from .env import ExoEnv
from .hmm import GaitHMM, prior_A, ic_events, to_events, circ_mean, confusion, PHASES, K
from .sensors import FEATURES
from .agents import (train, evaluate, run_episode, greedy_policy, fixed_policy,
                     fsm_policy, table_policy, random_policy)
from .baselines import fsm_search, estimate_model, value_iteration, model_dataframe


def _t(t0):
    return f"{time.time() - t0:.1f} s"


def test_seeds(cfg):
    return cfg["rl"]["test_seed0"] + np.arange(cfg["rl"]["n_test"])


# =====================================================================  EXP 1
def exp1_validacion(cfg, run, d=0.5, n_seeds=5, seed0=1000):
    """Valida el modelo con fase y reloj reales (oracle) y sensores ideales."""
    t0 = time.time()
    casos = [("sano_sin_exo", 0.0, 0), ("deficit_sin_exo", d, 0),
             ("deficit_alpha_2_3", d, 2), ("deficit_alpha_1", d, 3)]
    env = ExoEnv(cfg, None, kappa=0.0, oracle=True)
    rows = []
    for nombre, dd, a in casos:
        for i in range(n_seeds):
            m = run_episode(env, fixed_policy(a), seed0 + i, d_aff=dd, log=(i == 0))
            if i == 0:
                run.save_csv(env.log_dataframe(), f"exp1_marcha_{nombre}")
            m.update({"caso": nombre, "d": dd, "alpha": cfg["exo"]["alpha_levels"][a],
                      "semilla_ep": seed0 + i})
            rows.append(m)
    df = pd.DataFrame(rows)
    run.save_csv(df, "exp1_resumen")
    cols = ["rmse_hip_R", "rmse_knee_R", "rmse_ankle_R", "rmse_knee_L", "despeje_min_cm_R",
            "energia_J_R", "violaciones_R", "indice_simetria_pct"]
    print(f"exp1 listo ({_t(t0)})")
    return df.groupby("caso", sort=False)[cols].mean().round(2)


# =====================================================================  EXP 2
def calibrate_hmm(cfg, kappa=1.0, n_eps=None, seed0=90000):
    """Datos etiquetados (fase real) con sensores a kappa y acciones aleatorias -> MLE."""
    n_eps = n_eps or cfg["hmm"]["n_cal_episodes"]
    env = ExoEnv(cfg, None, kappa=kappa, oracle=True)
    seqs, ic, to, rows = [], [[], []], [[], []], []
    m_sw = cfg["hmm"]["min_swing_dec"]
    for i in range(n_eps):
        run_episode(env, random_policy(seed0 + i), seed0 + i)
        for k in range(2):
            X = np.array(env.feats_log[k])
            Z = np.array(env.hist_true[k])
            P = np.array(env.hist_phi[k])
            seqs.append((X, Z))
            ic[k] += list(P[ic_events(Z, m_sw)])
            to[k] += list(P[to_events(Z, m_sw)])
            df = pd.DataFrame(X, columns=FEATURES)
            df.insert(0, "fase_real", Z)
            df.insert(0, "phi", P)
            df.insert(0, "pierna", "LR"[k])
            df.insert(0, "episodio", i)
            rows.append(df)
    A0 = prior_A(cfg["hmm"]["fracciones"], cfg["sim"]["cycle_T"], cfg["sim"]["dt_decision"])
    hmm = GaitHMM(cfg["hmm"]["reg"]).fit_sequences(seqs, A0)
    hmm.phi_ic = np.array([circ_mean(p) for p in ic])
    hmm.phi_to = np.array([circ_mean(p) for p in to])
    return hmm, pd.concat(rows, ignore_index=True)


def exp2_hmm(cfg, run, policy_alpha=None):
    """Calibra la HMM a kappa=1 y mide la estimación de fase para cada kappa."""
    t0 = time.time()
    hmm, data = calibrate_hmm(cfg)
    hmm.save(run.dir / "modelos" / "hmm_k1.npz")
    run.save_csv(hmm.params_dataframe(FEATURES), "exp2_hmm_parametros")
    run.save_csv(data, "exp2_calibracion_datos")
    rows, n_ep = [], cfg["hmm"]["n_eval_episodes"]
    for kappa in cfg["sensors"]["kappas"]:
        env = ExoEnv(cfg, hmm, kappa=kappa)
        C = np.zeros((K, K), int)
        for seed in cfg["rl"]["seeds"]:
            for i in range(n_ep):
                ep_seed = 60000 + 1000 * seed % 997 + i
                pol = random_policy(ep_seed) if policy_alpha is None else fixed_policy(policy_alpha)
                m = run_episode(env, pol, ep_seed, log=(seed == cfg["rl"]["seeds"][0] and i == 0))
                if seed == cfg["rl"]["seeds"][0] and i == 0:
                    run.save_csv(env.log_dataframe(), f"exp2_traza_k{kappa}", verbose=False)
                for k, s in enumerate("LR"):
                    zt, ze = np.array(env.hist_true[k]), np.array(env.hist_est[k])
                    C += confusion(zt, ze)
                    # clasificador por muestra (sin la matriz A) como referencia
                    X = np.array(env.feats_log[k])
                    z_frame = np.array([np.argmax(hmm.loglik(x)) for x in X])
                    rows.append({"kappa": kappa, "semilla": seed, "episodio": i, "pierna": s,
                                 "exactitud": m[f"exactitud_{s}"], "nll": m[f"nll_{s}"],
                                 "latencia_ic_ms": m[f"latencia_ic_ms_{s}"],
                                 "latencia_ic_abs_ms": m[f"latencia_ic_abs_ms_{s}"],
                                 "tasa_deteccion_ic": m[f"tasa_deteccion_ic_{s}"],
                                 "falsos_ic": m[f"falsos_ic_{s}"], "n_ic": m[f"n_ic_{s}"],
                                 "exactitud_sin_A": float((z_frame == zt).mean())})
        cdf = pd.DataFrame(C, index=PHASES, columns=PHASES).reset_index(names="real\\estimada")
        run.save_csv(cdf, f"exp2_confusion_k{kappa}", verbose=False)
    df = pd.DataFrame(rows)
    run.save_csv(df, "exp2_fase_kappa")
    print(f"exp2 listo ({_t(t0)}); trazas y matrices de confusión por kappa guardadas")
    res = df.groupby("kappa")[["exactitud", "exactitud_sin_A", "nll", "latencia_ic_abs_ms",
                               "tasa_deteccion_ic", "falsos_ic"]].mean().round(3)
    return hmm, res


# =====================================================================  EXP 3
def exp3_politicas_fijas(cfg, hmm, run, n_eps=None):
    t0 = time.time()
    n_eps = n_eps or 2 * cfg["hmm"]["n_eval_episodes"]
    seeds = 65000 + np.arange(n_eps)
    dfs = []
    for kappa in cfg["sensors"]["kappas"]:
        env = ExoEnv(cfg, hmm, kappa=kappa)
        for a in range(4):
            dfs.append(evaluate(env, fixed_policy(a), seeds, kappa=kappa,
                                politica=f"alpha_{cfg['exo']['alpha_levels'][a]:.2f}"))
        dfs.append(evaluate(env, random_policy(1), seeds, kappa=kappa, politica="aleatoria"))
    env = ExoEnv(cfg, None, kappa=0.0, oracle=True)
    for a in range(4):
        dfs.append(evaluate(env, fixed_policy(a), seeds, kappa=0,
                            politica=f"oracle_alpha_{cfg['exo']['alpha_levels'][a]:.2f}"))
    df = pd.concat(dfs, ignore_index=True)
    run.save_csv(df, "exp3_politicas_fijas")
    print(f"exp3 listo ({_t(t0)})")
    return df.pivot_table(index="politica", columns="kappa", values="retorno_total").round(1), \
        df.pivot_table(index="politica", columns="kappa", values="rmse_knee_R").round(2)


# =====================================================================  EXP 4
def exp4_fsm(cfg, hmm, run):
    t0 = time.time()
    df, best = fsm_search(cfg, hmm, kappa=1.0)
    run.save_csv(df, "exp4_fsm_busqueda")
    tab = pd.DataFrame(best, columns=[f"alpha_idx_{p}" for p in PHASES])
    tab.insert(0, "pierna", ["L", "R"])
    for g, p in enumerate(PHASES):
        tab[f"alpha_{p}"] = [cfg["exo"]["alpha_levels"][i] for i in best[:, g]]
    run.save_csv(tab, "exp4_fsm_mejor")
    run.save_npz("fsm_tabla", tabla=best)
    env = ExoEnv(cfg, hmm, kappa=1.0)
    ev = evaluate(env, fsm_policy(best), test_seeds(cfg)[:max(4, cfg["rl"]["n_test"] // 4)],
                  kappa=1, metodo="FSM")
    run.save_csv(ev, "exp4_fsm_eval")
    print(f"exp4 listo ({_t(t0)})")
    return best, tab


# =====================================================================  EXP 5
def exp5_rl_mvp(cfg, hmm, run, fsm_table, seed=None, verbose=True):
    t0 = time.time()
    seed = seed or cfg["rl"]["seeds"][0]
    out, evs = {}, []
    env = ExoEnv(cfg, hmm, kappa=1.0)
    seeds = test_seeds(cfg)[:max(4, cfg["rl"]["n_test"] // 4)]
    for kind in ("q", "sarsa"):
        t1 = time.time()
        res = train(cfg, hmm, 1.0, seed, kind, env=env, verbose=verbose)
        res["curva"].insert(0, "agente", kind)
        run.save_csv(res["curva"], f"exp5_curva_{kind}_s{seed}")
        run.save_csv(res["evals"], f"exp5_evals_{kind}_s{seed}")
        run.save_npz(f"Q_{kind}_k1_s{seed}", Q=res["Q"], Q_final=res["Q_final"], N=res["N"])
        evs.append(evaluate(env, greedy_policy(res["Q"]), seeds, metodo=kind))
        out[kind] = res
        print(f"  {kind}: {_t(t1)} (mejor política en el episodio {res['mejor_episodio']})")
    evs.append(evaluate(env, fsm_policy(fsm_table), seeds, metodo="FSM"))
    evs.append(evaluate(env, fixed_policy(0), seeds, metodo="sin_asistencia"))
    evs.append(evaluate(env, fixed_policy(3), seeds, metodo="asistencia_total"))
    df = pd.concat(evs, ignore_index=True)
    run.save_csv(df, "exp5_eval")
    print(f"exp5 listo ({_t(t0)})")
    cols = ["retorno_total", "rmse_knee_R", "rmse_knee_L", "energia_J_R", "violaciones_R"]
    return out, df.groupby("metodo", sort=False)[cols].mean().round(2)


# =====================================================================  EXP 6
def exp6_vi(cfg, hmm, run):
    t0 = time.time()
    P, R, n = estimate_model(cfg, hmm, kappa=1.0)
    pi, V = value_iteration(P, R, cfg["rl"]["gamma"])
    run.save_csv(model_dataframe(P, R, n), "exp6_P_hat")
    pol = pd.DataFrame({"s": np.arange(48), "fase": [PHASES[s // 12] for s in range(48)],
                        "bin_error": [(s % 12) // 4 for s in range(48)],
                        "alpha_prev_idx": [s % 4 for s in range(48)],
                        "accion_L": pi[0], "accion_R": pi[1], "V_L": V[0], "V_R": V[1],
                        "visitas_L": n[0].sum(1), "visitas_R": n[1].sum(1)})
    run.save_csv(pol, "exp6_vi_politica")
    run.save_npz("vi_politica", pi=pi, V=V)
    env = ExoEnv(cfg, hmm, kappa=1.0)
    ev = evaluate(env, table_policy(pi), test_seeds(cfg)[:max(4, cfg["rl"]["n_test"] // 4)],
                  kappa=1, metodo="VI")
    run.save_csv(ev, "exp6_vi_eval")
    print(f"exp6 listo ({_t(t0)})")
    return pi, ev[["retorno_total", "rmse_knee_R", "energia_J_R"]].mean().round(2)


# =====================================================================  EXP 7
_G = {}


def _init_worker(cfg, hmm_path):
    _G["cfg"] = cfg
    _G["hmm"] = GaitHMM.load(hmm_path)


def _job(job):
    cfg, hmm = _G["cfg"], _G["hmm"]
    kappa, kind, seed, extra = job
    env = ExoEnv(cfg, hmm, kappa=kappa)
    seeds = test_seeds(cfg)
    t0 = time.time()
    if kind in ("q", "sarsa"):
        res = train(cfg, hmm, kappa, seed, kind, env=env)
        ev = evaluate(env, greedy_policy(res["Q"]), seeds)
        curva = res["curva"]
        curva.insert(0, "semilla", seed); curva.insert(0, "kappa", kappa); curva.insert(0, "metodo", kind)
        Q = res["Q"]
    else:
        pol = {"FSM": lambda: fsm_policy(extra), "VI": lambda: table_policy(extra),
               "sin_asistencia": lambda: fixed_policy(0),
               "asistencia_total": lambda: fixed_policy(3)}[kind]()
        ev = evaluate(env, pol, seeds)
        curva, Q = None, None
    ev.insert(0, "semilla", seed); ev.insert(0, "kappa", kappa); ev.insert(0, "metodo", kind)
    return job[:3], ev, curva, Q, time.time() - t0


def exp7_barrido(cfg, hmm_path, run, fsm_table, vi_pi, n_jobs=None, metodos_rl=("q", "sarsa")):
    """Entrena y prueba todos los métodos para cada kappa y semilla (en paralelo)."""
    t0 = time.time()
    n_jobs = n_jobs or os.cpu_count()
    jobs = []
    for kappa in cfg["sensors"]["kappas"]:
        for kind in metodos_rl:
            for seed in cfg["rl"]["seeds"]:
                jobs.append((kappa, kind, seed, None))
        jobs += [(kappa, "FSM", 0, fsm_table), (kappa, "VI", 0, vi_pi),
                 (kappa, "sin_asistencia", 0, None), (kappa, "asistencia_total", 0, None)]
    # Reanudación: cada trabajo terminado se guarda en exp7_parciales/; si Colab se
    # desconecta, al volver a correr la celda solo se ejecutan los que faltan.
    part = run.dir / "exp7_parciales"
    part.mkdir(exist_ok=True)
    tag = lambda j: f"k{j[0]}_{j[1]}_s{j[2]}"
    pend = [j for j in jobs if not (part / f"ev_{tag(j)}.csv").exists()]
    print(f"exp7: {len(jobs)} trabajos ({len(jobs) - len(pend)} ya hechos) en {n_jobs} procesos …")
    if pend:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(n_jobs, mp_context=ctx, initializer=_init_worker,
                                 initargs=(cfg, str(hmm_path))) as ex:
            for i, (key, ev, curva, Q, dt) in enumerate(ex.map(_job, pend)):
                ev.to_csv(part / f"ev_{tag(key)}.csv", index=False)
                if curva is not None:
                    curva.to_csv(part / f"curva_{tag(key)}.csv", index=False)
                    run.save_npz(f"Q_{key[1]}_k{key[0]}_s{key[2]}", Q=Q)
                print(f"  [{i+1}/{len(pend)}] kappa={key[0]} {key[1]} semilla={key[2]}: {dt:.0f} s")
    evs = [pd.read_csv(part / f"ev_{tag(j)}.csv") for j in jobs]
    curvas = [pd.read_csv(part / f"curva_{tag(j)}.csv") for j in jobs
              if (part / f"curva_{tag(j)}.csv").exists()]
    ep = pd.concat(evs, ignore_index=True)
    run.save_csv(ep, "exp7_barrido_episodios")
    if curvas:
        run.save_csv(pd.concat(curvas, ignore_index=True), "exp7_curvas")
    resumen = summarize(ep)
    run.save_csv(resumen, "exp7_resumen")
    welch, kstar = welch_tests(ep, cfg)
    run.save_csv(welch, "exp7_welch")
    run.save_csv(kstar, "exp7_kappa_estrella")
    print(f"exp7 listo ({_t(t0)})")
    return ep, resumen, welch, kstar


METRICAS = ["retorno_total", "rmse_knee_R", "rmse_hip_R", "rmse_ankle_R", "rmse_knee_L",
            "energia_J_R", "energia_J_L", "violaciones_R", "despeje_min_cm_R",
            "indice_simetria_pct", "exactitud_R", "latencia_ic_abs_ms_R", "tasa_deteccion_ic_R"]


def summarize(ep):
    """Media y desviación entre semillas (de las medias por semilla)."""
    cols = [c for c in METRICAS if c in ep.columns]
    per_seed = ep.groupby(["metodo", "kappa", "semilla"])[cols].mean().reset_index()
    g = per_seed.groupby(["metodo", "kappa"])[cols]
    m, s = g.mean(), g.std().fillna(0.0)
    s.columns = [f"{c}_sd" for c in s.columns]
    out = pd.concat([m, s], axis=1).reset_index()
    out["n_semillas"] = g.size().values
    return out


def welch_tests(ep, cfg, metrica="rmse_knee_R", ref="FSM", alpha=0.05):
    """Welch (episodio a episodio) de cada método RL frente a la FSM, por kappa.

    kappa* = menor kappa donde el RL deja de ser significativamente mejor (menor error)."""
    rows = []
    for kappa in sorted(ep["kappa"].unique()):
        b = ep[(ep.kappa == kappa) & (ep.metodo == ref)]
        for met in sorted(set(ep.metodo) - {ref}):
            a = ep[(ep.kappa == kappa) & (ep.metodo == met)]
            for col in (metrica, "retorno_total"):
                if len(a) < 2 or len(b) < 2:
                    continue
                t, p = stats.ttest_ind(a[col], b[col], equal_var=False)
                better = a[col].mean() < b[col].mean() if col.startswith("rmse") else \
                    a[col].mean() > b[col].mean()
                rows.append({"kappa": kappa, "metodo": met, "referencia": ref, "metrica": col,
                             "media_metodo": a[col].mean(), "media_ref": b[col].mean(),
                             "diferencia": a[col].mean() - b[col].mean(), "t": t, "p": p,
                             "mejor_significativo": bool(better and p < alpha)})
    w = pd.DataFrame(rows)
    ks = []
    for met in ("q", "sarsa"):
        for col in (metrica, "retorno_total"):
            sub = w[(w.metodo == met) & (w.metrica == col)].sort_values("kappa")
            if sub.empty:
                continue
            fail = sub[~sub.mejor_significativo]
            ks.append({"metodo": met, "metrica": col,
                       "kappa_estrella": float(fail.kappa.min()) if len(fail) else np.nan,
                       "nota": "" if len(fail) else "mejor que la FSM en todo el rango",
                       "mejor_en_kappa_1": bool(sub.iloc[0].mejor_significativo)})
    return w, pd.DataFrame(ks)
