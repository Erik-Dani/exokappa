"""ExoKappa: medición bayesiana de la fase de marcha y asistencia por aprendizaje por refuerzo
en un exoesqueleto simulado de miembros inferiores (cadera + dos piernas) en MuJoCo."""
__version__ = "0.1.0"

from .config import default_config, quick_config
from .results import Run
from .sim import ExoSim
from .env import ExoEnv
from .hmm import GaitHMM
from . import experiments, plots, agents, baselines
