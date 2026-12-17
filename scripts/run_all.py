"""Corre todos los experimentos desde la terminal.

    python scripts/run_all.py --out resultados            # configuración completa
    python scripts/run_all.py --out resultados --rapido   # prueba de humo (minutos)
"""
import argparse
import exokappa as ek
from exokappa import experiments as X, plots

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="resultados")
ap.add_argument("--rapido", action="store_true")
ap.add_argument("--jobs", type=int, default=None)
a = ap.parse_args()

cfg = ek.quick_config() if a.rapido else ek.default_config()
run = ek.Run(a.out)
run.save_config(cfg)
print(X.exp1_validacion(cfg, run, n_seeds=2 if a.rapido else 5))
hmm, r2 = X.exp2_hmm(cfg, run); print(r2)
for t in X.exp3_politicas_fijas(cfg, hmm, run): print(t)
fsm, tab = X.exp4_fsm(cfg, hmm, run); print(tab)
_, r5 = X.exp5_rl_mvp(cfg, hmm, run, fsm); print(r5)
vi, r6 = X.exp6_vi(cfg, hmm, run); print(r6)
ep, res, w, ks = X.exp7_barrido(cfg, run.dir / "modelos" / "hmm_k1.npz", run, fsm, vi, n_jobs=a.jobs)
print(ks)
import pandas as pd
plots.fig_fase_kappa(pd.read_csv(run.path("exp2_fase_kappa.csv")), run.dir / "figuras" / "fig2_fase_kappa.pdf")
plots.fig_barrido(res, run.dir / "figuras" / "fig3_barrido_kappa.pdf")
plots.fig_curvas(pd.read_csv(run.path("exp7_curvas.csv")), run.dir / "figuras" / "fig_curvas.pdf")
print(plots.tabla_latex(res, run.dir / "figuras" / "tabla1.tex"))
run.zip()
