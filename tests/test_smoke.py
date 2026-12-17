"""Prueba rápida: un episodio del entorno con HMM calibrada (python -m pytest tests)."""
import numpy as np
import exokappa as ek
from exokappa import experiments as X
from exokappa.agents import run_episode, fixed_policy


def test_episodio():
    cfg = ek.quick_config()
    hmm, _ = X.calibrate_hmm(cfg, n_eps=2)
    env = ek.ExoEnv(cfg, hmm, kappa=2)
    m = run_episode(env, fixed_policy(1), seed=1)
    assert np.isfinite(m["retorno_total"])
    assert 0 <= m["exactitud_R"] <= 1
