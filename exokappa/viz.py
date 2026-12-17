"""Render de episodios (video) con MuJoCo."""
import numpy as np
import mujoco

from .env import ExoEnv


def render_episode(cfg, policy, seed=1, hmm=None, kappa=0.0, oracle=True, d_aff=None,
                   width=640, height=360, fps=30, seconds=None):
    """Simula un episodio y devuelve la lista de cuadros (RGB) vistos desde el lateral."""
    env = ExoEnv(cfg, hmm, kappa=kappa, oracle=oracle)
    s = env.reset(seed, d_aff=d_aff)
    model, data = env.sim.model, env.sim.data
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = model.camera("side").id
    frames, t_next = [], 0.0
    t_end = seconds if seconds else np.inf
    done = False
    while not done and env.sim.t < t_end:
        s, r, done = env.step(policy(s, env))
        if env.sim.t >= t_next:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
            t_next += 1.0 / fps
    renderer.close()
    return frames
