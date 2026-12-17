"""Configuración global del proyecto ExoKappa.

Todos los parámetros viven en un diccionario anidado (fácil de exportar a JSON/CSV).
Use ``default_config()`` para obtener una copia nueva y modifíquela en el notebook.
"""
import copy
import json

_CFG = {
    # --- Simulación ---
    "sim": {
        "dt": 0.004,               # paso de física [s] (RK4)
        "dt_decision": 0.02,       # periodo de decisión del agente [s] (50 Hz)
        "cycle_T": 1.25,           # duración del ciclo de marcha [s]
        "n_cycles": 4,             # ciclos por episodio (5 s)
        "v_forward": "auto",       # velocidad del soporte pélvico [m/s]; "auto" = sin deslizamiento medio
        "penetration": 0.0,        # ajuste fino de la altura de referencia de la pelvis [m]
        "pelvis_kp": 40000.0,      # rigidez horizontal del arnés (avance impuesto por la caminadora)
        "pelvis_kv": 2500.0,
        "pelvis_kp_z": 2500.0,     # rigidez vertical del soporte de peso (compliante) [N/m]
        "pelvis_kv_z": 200.0,
        "pelvis_preload": 0.01,    # la consigna vertical está 1 cm por debajo: carga sobre el pie
    },
    # --- Geometría y masas (adulto ~70 kg, valores antropométricos aproximados) ---
    "geom": {
        "L_thigh": 0.48, "L_shank": 0.48,
        "heel_back": 0.05, "toe_front": 0.17, "foot_drop": 0.06, "contact_r": 0.02,
        "hip_halfwidth": 0.10,
        "m_pelvis": 10.0, "m_thigh": 7.0, "m_shank": 3.3, "m_foot": 1.0,
    },
    # --- Humano: tau_hum = (1-d)[Kp(q*-q)+Kd(qd*-qd) + g(q)] + eta (AR1) ---
    "human": {
        "Kp": {"hip": 440.0, "knee": 320.0, "ankle": 180.0},  # [Nm/rad]
        "Kd": {"hip": 20.0, "knee": 12.0, "ankle": 6.0},      # [Nm s/rad]
        "grav_comp": 1.0,          # fracción de prealimentación (dinámica inversa) del humano
        "ar_rho": 0.96, "ar_sigma": 1.5,                      # ruido AR(1) [Nm]
        "leg_afectada": "R",       # déficit unilateral (hemiparesia)
        "d_range": [0.3, 0.7],     # severidad del déficit por episodio
        "cadence_var": 0.08,       # variación de la duración del ciclo por episodio (±8 %)
        "knee_flex_loss_deg": 20.0,   # pérdida de flexión de rodilla en balanceo (x d)
        "hip_flex_loss_deg": 5.0,     # pérdida de flexión de cadera (x d)
        "pushoff_loss_deg": 10.0,     # pérdida de plantiflexión en push-off (x d)
    },
    # --- Exoesqueleto: tau_exo = sat(alpha [Ke(q_nom-q)+Be(qd_nom-qd)]) ---
    "exo": {
        "Ke": {"hip": 250.0, "knee": 250.0, "ankle": 150.0},
        "Be": {"hip": 10.0, "knee": 8.0, "ankle": 4.0},
        "tau_max": {"hip": 50.0, "knee": 50.0, "ankle": 40.0},
        "alpha_levels": [0.0, 1 / 3, 2 / 3, 1.0],
    },
    # --- Sensores: o = h(x) + b + nu,  nu ~ N(0, kappa^2 Sigma0) ---
    "sensors": {
        "kappas": [1, 2, 3, 4],
        "sigma_gyro": 0.05,        # rad/s
        "sigma_acc": 0.10,         # m/s^2
        "sigma_enc": 0.003,        # rad
        "sigma_vel": 0.05,         # rad/s (velocidad derivada del encoder)
        "bias_rw": 0.0005,         # random walk del sesgo del giroscopio por decisión (x kappa)
        "p0_contact": 0.03,        # prob. base de lectura errónea del contacto (x kappa)
        "contact_thr": 1.0,        # umbral de fuerza para contacto [N]
    },
    # --- HMM de fases (una por pierna) ---
    "hmm": {
        "fases": ["STANCE", "PUSH_OFF", "SWING", "HEEL_STRIKE"],
        "fracciones": [0.45, 0.15, 0.30, 0.10],   # prior de A (se refina por conteo)
        "reg": 1e-3,               # regularización de la covarianza
        "n_cal_episodes": 30,      # episodios de calibración a kappa=1
        "n_eval_episodes": 10,     # episodios de evaluación por (kappa, semilla)
        "hs_tol_ms": 60.0,         # tolerancia de detección del contacto inicial [ms]
        "min_swing_dec": 5,        # decisiones mínimas en SWING antes de aceptar un contacto inicial
    },
    # --- MDP (por pierna): estado = fase(4) x error(3) x alpha_prev(4) = 48 ---
    "mdp": {
        "err_bins_deg": [3.0, 8.0],
        "w_e": 0.01,               # peso del error de seguimiento [1/deg^2]
        "w_u": 0.0005,             # peso del esfuerzo del exo [1/Nm^2]
        "w_j": 0.05,               # penalización por cambiar de alpha
        "C_viol": 2.0,             # penalización por violación (tropiezo / límite articular)
        "swing_window": [0.68, 0.88],  # ventana de balanceo medio para detectar tropiezos
    },
    # --- RL ---
    "rl": {
        "gamma": 0.95, "eps_ini": 1.0, "eps_fin": 0.05, "eps_frac": 0.7,
        "alpha_min": 0.02, "alpha_exp": 0.6,
        "n_episodes": 1500,
        "eval_every": 150, "n_eval": 10, "eval_seed0": 31000,
        "seeds": [42, 101, 2026, 777, 999],
        "test_seed0": 50000, "n_test": 200,
        "n_vi_episodes": 200, "n_fsm_episodes": 4,
    },
}


def default_config():
    """Copia nueva de la configuración por defecto."""
    return copy.deepcopy(_CFG)


def quick_config(cfg=None):
    """Versión reducida para probar el flujo completo en pocos minutos."""
    cfg = copy.deepcopy(cfg or _CFG)
    cfg["hmm"]["n_cal_episodes"] = 6
    cfg["hmm"]["n_eval_episodes"] = 2
    cfg["rl"].update({"n_episodes": 60, "eval_every": 30, "n_eval": 2,
                      "seeds": [42, 101], "n_test": 4,
                      "n_vi_episodes": 20, "n_fsm_episodes": 1})
    return cfg


def save_json(cfg, path):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def flatten(cfg, prefix=""):
    """Convierte el diccionario anidado en filas {parametro, valor}."""
    rows = []
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            rows += flatten(v, key + ".")
        else:
            rows.append({"parametro": key, "valor": json.dumps(v)})
    return rows
