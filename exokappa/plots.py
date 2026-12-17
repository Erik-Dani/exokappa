"""Figuras y tabla para el artículo, generadas a partir de los CSV."""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

COLORES = {"q": "#1f77b4", "sarsa": "#ff7f0e", "FSM": "#2ca02c", "VI": "#9467bd",
           "sin_asistencia": "#7f7f7f", "asistencia_total": "#8c564b"}
NOMBRES = {"q": "Q-learning", "sarsa": "SARSA", "FSM": "FSM", "VI": "Value iteration",
           "sin_asistencia": "No assistance", "asistencia_total": "Full assistance"}

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150})


def fig_fase_kappa(df2, path=None):
    """Fig. 2: exactitud de fase y latencia del contacto inicial vs kappa."""
    g = df2.groupby(["kappa", "semilla"]).mean(numeric_only=True).reset_index()
    m = g.groupby("kappa").mean(numeric_only=True)
    s = g.groupby("kappa").std(numeric_only=True).fillna(0)
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.6))
    k = m.index.values
    ax[0].errorbar(k, 100 * m["exactitud"], 100 * s["exactitud"], marker="o", ms=3, capsize=2,
                   label="HMM")
    ax[0].errorbar(k, 100 * m["exactitud_sin_A"], 100 * s["exactitud_sin_A"], marker="s", ms=3,
                   capsize=2, ls="--", label="Frame-wise")
    ax[0].set_xlabel(r"$\kappa$"); ax[0].set_ylabel("Phase accuracy [%]"); ax[0].legend(frameon=False)
    ax[1].errorbar(k, m["latencia_ic_abs_ms"], s["latencia_ic_abs_ms"], marker="o", ms=3, capsize=2,
                   color="C3")
    ax2 = ax[1].twinx()
    ax2.plot(k, 100 * m["tasa_deteccion_ic"], marker="^", ms=3, color="C2", ls=":")
    ax[1].set_xlabel(r"$\kappa$"); ax[1].set_ylabel("|IC latency| [ms]", color="C3")
    ax2.set_ylabel("IC detection [%]", color="C2"); ax2.spines["right"].set_visible(True)
    for a in ax:
        a.set_xticks(k)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def fig_barrido(resumen, path=None, metodos=("q", "sarsa", "FSM", "VI", "sin_asistencia")):
    """Fig. 3: RMSE de rodilla (pierna afectada) y violaciones vs kappa por método."""
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.6))
    for met in metodos:
        d = resumen[resumen.metodo == met].sort_values("kappa")
        if d.empty:
            continue
        kw = dict(marker="o", ms=3, capsize=2, color=COLORES[met], label=NOMBRES[met])
        ax[0].errorbar(d.kappa, d.rmse_knee_R, d.rmse_knee_R_sd, **kw)
        ax[1].errorbar(d.kappa, d.retorno_total, d.retorno_total_sd, **kw)
    ax[0].set_ylabel("Knee RMSE, affected [deg]")
    ax[1].set_ylabel("Return")
    for a in ax:
        a.set_xlabel(r"$\kappa$"); a.set_xticks(sorted(resumen.kappa.unique()))
    ax[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def fig_curvas(curvas, path=None, ventana=50):
    """Curvas de aprendizaje (media entre semillas, suavizadas)."""
    fig, ax = plt.subplots(1, len(curvas.kappa.unique()), figsize=(7, 1.6), sharey=True)
    ax = np.atleast_1d(ax)
    for i, kappa in enumerate(sorted(curvas.kappa.unique())):
        for met in ("q", "sarsa"):
            d = curvas[(curvas.kappa == kappa) & (curvas.metodo == met)]
            if d.empty:
                continue
            y = d.groupby("episodio").retorno_total.mean().rolling(ventana, min_periods=1).mean()
            ax[i].plot(y.index, y.values, color=COLORES[met], label=NOMBRES[met])
        ax[i].set_title(rf"$\kappa={kappa}$"); ax[i].set_xlabel("Episode")
    ax[0].set_ylabel("Return"); ax[0].legend(frameon=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def tabla_latex(resumen, path=None, kappas=None,
                metodos=("sin_asistencia", "asistencia_total", "FSM", "VI", "q", "sarsa")):
    """Tabla I del artículo: RMSE de rodilla y energía a kappa mínimo y máximo."""
    ks = kappas or [resumen.kappa.min(), resumen.kappa.max()]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & \multicolumn{2}{c}{Knee RMSE [$^\circ$]} & \multicolumn{2}{c}{Energy [J]}\\",
             rf" & $\kappa={ks[0]:g}$ & $\kappa={ks[1]:g}$ & $\kappa={ks[0]:g}$ & $\kappa={ks[1]:g}$\\",
             r"\midrule"]
    for met in metodos:
        cells = []
        for col in ("rmse_knee_R", "energia_J_R"):
            for k in ks:
                d = resumen[(resumen.metodo == met) & (resumen.kappa == k)]
                if d.empty:
                    cells.append("--")
                else:
                    m, s = d[col].values[0], d[f"{col}_sd"].values[0]
                    cells.append(f"{m:.2f}" if s == 0 else f"{m:.2f}$\\pm${s:.2f}")
        lines.append(f"{NOMBRES[met]} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tex = "\n".join(lines)
    if path:
        with open(path, "w") as f:
            f.write(tex)
    return tex
