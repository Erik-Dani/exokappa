"""Modelo de sensores con ruido escalado por kappa.

    o_t = h(x_t) + b_t + nu_t,   nu_t ~ N(0, kappa^2 Sigma0)
- Encoders (posición y velocidad articular): ruido gaussiano en cada paso de control.
- IMU: giroscopio con sesgo b_t que deriva como paseo aleatorio (intensidad x kappa).
- Contacto (talón / punta): lectura binaria invertida con probabilidad min(0.5, p0 kappa).
kappa = 0 desactiva todo el ruido (sensores ideales).
"""
import numpy as np

from .model import IMU_SITES

# Orden de las características de fase por pierna (entrada de la HMM)
FEATURES = ["gyro_shank", "knee", "heel", "toe", "contra"]


class SensorModel:
    def __init__(self, cfg, kappa, sim):
        sc = cfg["sensors"]
        self.k = float(kappa)
        self.s_enc = sc["sigma_enc"] * self.k
        self.s_vel = sc["sigma_vel"] * self.k
        self.s_gyro = sc["sigma_gyro"] * self.k
        self.s_acc = sc["sigma_acc"] * self.k
        self.s_bias = sc["bias_rw"] * self.k
        self.p_flip = min(0.5, sc["p0_contact"] * self.k)
        self.sim = sim
        si = sim.sidx
        self.gyro_sl = [si[f"gyro_{s}"] for s in IMU_SITES]
        self.acc_sl = [si[f"acc_{s}"] for s in IMU_SITES]

    def reset(self, rng):
        self.rng = rng
        self.bias = np.zeros((len(IMU_SITES), 3))

    # ---------------------------------------------------------- encoders (cada paso)
    def encoders(self):
        q, qd = self.sim.q(), self.sim.qd()
        if self.k > 0:
            q = q + self.s_enc * self.rng.standard_normal(6)
            qd = qd + self.s_vel * self.rng.standard_normal(6)
        return q, qd

    # ---------------------------------------------------------- lectura de decisión
    def read(self, q_meas):
        """Lectura completa en un instante de decisión.

        Devuelve (features (2,5), contactos medidos (4,), gyro (5,3), acc (5,3)).
        """
        sd = self.sim.data.sensordata
        gyro = np.array([sd[s] for s in self.gyro_sl])
        acc = np.array([sd[s] for s in self.acc_sl])
        c = self.sim.contacts().astype(float)
        if self.k > 0:
            self.bias += self.s_bias * self.rng.standard_normal(self.bias.shape)
            gyro = gyro + self.bias + self.s_gyro * self.rng.standard_normal(gyro.shape)
            acc = acc + self.s_acc * self.rng.standard_normal(acc.shape)
            flip = self.rng.random(4) < self.p_flip
            c = np.where(flip, 1 - c, c)
        feats = np.empty((2, len(FEATURES)))
        for k, (shank, ci, co) in enumerate([(2, 0, 2), (4, 2, 0)]):
            feats[k] = [gyro[shank, 1], q_meas[3 * k + 1], c[ci], c[ci + 1],
                        max(c[co], c[co + 1])]
        return feats, c, gyro, acc
