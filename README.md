# ExoKappa

**¿Qué tan buenos deben ser los sensores?** Medición bayesiana de la fase de marcha y asistencia por
aprendizaje por refuerzo en un exoesqueleto simulado de miembros inferiores (cadera + dos piernas).
Proyecto para **IEEE MeMeA 2027** — Universidad de Antioquia.

Autores: Miguel Ángel Álvarez Guzmán, Erik Danilo Chavaco Hurtado.

## Idea
El controlador de asistencia se trata como el último eslabón de una **cadena de medición**:

```
humano (déficit d) ─┐
                    ├─► pierna MuJoCo ─► sensores + ruido(κ) ─► HMM de fases ─► estado ─► política ─► α
exoesqueleto (α) ───┘                    IMU, encoders, contacto
```

Barriendo un solo factor de ruido **κ** se mide (1) la calidad de la estimación de fase y (2) la
calidad de la asistencia de cada método (Q-learning, SARSA, máquina de estados, value iteration).
El cruce de las curvas da un **requisito de calidad de sensores κ\***.

## Estructura
```
exokappa/
  config.py       todos los parámetros (default_config, quick_config)
  gait.py         referencias de marcha sana / con déficit y cinemática plana
  model.py        XML de MuJoCo: pelvis + 2 piernas (cadera, rodilla, tobillo), motores, sensores
  sim.py          simulación con torques humano (τ_hum) + exo (τ_exo), fase real por contacto
  sensors.py      ruido de sensores escalado por κ (encoders, IMU con sesgo, contacto)
  hmm.py          HMM cíclica: calibración MLE, filtro hacia adelante, métricas de medición
  env.py          MDP bilateral: 48 estados y 4 niveles de α por pierna, recompensa, métricas
  agents.py       Q-learning, SARSA, políticas y evaluación
  baselines.py    FSM (búsqueda exhaustiva) y value iteration con P̂ estimado
  experiments.py  exp1 … exp7, cada uno exporta sus CSV
  plots.py        figuras y tabla LaTeX del artículo
  results.py      carpeta de corrida, CSV, zip
  viz.py          video de un episodio
notebooks/ExoKappa_MeMeA2027.ipynb   notebook de Colab que orquesta todo
scripts/run_all.py                   lo mismo desde la terminal
tests/test_smoke.py
```

## Uso en Colab
1. Abrir `notebooks/ExoKappa_MeMeA2027.ipynb` en Colab.
2. En la celda F0.1 poner `REPO_URL` con la URL de este repositorio.
3. Correr en orden. `RAPIDO = True` hace una prueba de humo de ~5 min; `False` corre todo (~1,5 h).
4. Los resultados quedan en `Drive/exo_memea/resultados/<fecha_hora>/` (CSV, modelos, figuras, zip).

Si Colab se desconecta durante F7, poner `RUN_ID` con el nombre de la carpeta y volver a correr:
el barrido se reanuda donde iba.

## Uso local
```bash
pip install -e .
python scripts/run_all.py --out resultados --rapido   # prueba de humo
python scripts/run_all.py --out resultados            # experimentos completos
```

## CSV que se generan
| Archivo | Contenido |
|---|---|
| `config.csv/json` | todos los parámetros de la corrida |
| `exp1_marcha_<caso>.csv` | serie de tiempo (q, referencia, τ_hum, τ_exo, contactos, despeje) |
| `exp1_resumen.csv` | RMSE, despeje, energía, simetría por caso |
| `exp2_hmm_parametros.csv` | μ, Σ, A, π, fase de contacto inicial y despegue |
| `exp2_calibracion_datos.csv` | datos etiquetados usados para la MLE |
| `exp2_fase_kappa.csv` | exactitud, NLL, latencia y detección del contacto inicial por κ, semilla y pierna |
| `exp2_confusion_k<κ>.csv`, `exp2_traza_k<κ>.csv` | matriz de confusión y traza temporal |
| `exp3_politicas_fijas.csv` | α fija, aleatoria y oracle por κ (un episodio por fila) |
| `exp4_fsm_busqueda.csv`, `exp4_fsm_mejor.csv` | las 256 tablas de la FSM y la mejor por pierna |
| `exp5_curva_*.csv`, `exp5_eval.csv` | curvas de aprendizaje y evaluación a κ=1 |
| `exp6_P_hat.csv`, `exp6_vi_politica.csv` | modelo estimado y política de VI |
| `exp7_barrido_episodios.csv` | **datos crudos**: un episodio de prueba por fila, todos los métodos, κ y semillas |
| `exp7_resumen.csv` | media ± d.e. entre semillas |
| `exp7_welch.csv`, `exp7_kappa_estrella.csv` | pruebas frente a la FSM y κ\* |
