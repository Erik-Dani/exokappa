"""Modelo MuJoCo bilateral de la zona baja: pelvis + dos piernas (cadera, rodilla, tobillo).

Plano sagital. La pelvis se desliza en x y z con un soporte de alta rigidez (caminadora con
soporte de peso). Cada articulación tiene un motor de torque donde se suman humano + exo.
Sensores: IMU (giroscopio + acelerómetro) en pelvis, muslos y pantorrillas; posición y
velocidad articular; contacto en talón y punta de cada pie.
"""
import mujoco

SIDES = ("L", "R")
JOINT_NAMES = [f"{j}_{s}" for s in SIDES for j in ("hip", "knee", "ankle")]
IMU_SITES = ["pelvis", "thigh_L", "shank_L", "thigh_R", "shank_R"]
CONTACTS = ["heel_L", "toe_L", "heel_R", "toe_R"]


def _leg_xml(s, y, g):
    L1, L2 = g["L_thigh"], g["L_shank"]
    hb, tf, fd, r = g["heel_back"], g["toe_front"], g["foot_drop"], g["contact_r"]
    col = "0.85 0.55 0.35 1" if s == "R" else "0.45 0.65 0.85 1"
    return f"""
      <body name="thigh_{s}" pos="0 {y} 0">
        <joint name="hip_{s}" axis="0 -1 0" range="-0.6 1.1"/>
        <inertial pos="0 0 {-0.43*L1:.3f}" mass="{g['m_thigh']}" diaginertia="0.12 0.12 0.02"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-L1}" size="0.055" rgba="{col}"/>
        <site name="imu_thigh_{s}" pos="0 0 {-0.4*L1:.3f}" size="0.015"/>
        <body name="shank_{s}" pos="0 0 {-L1}">
          <joint name="knee_{s}" axis="0 1 0" range="-0.05 1.9"/>
          <inertial pos="0 0 {-0.43*L2:.3f}" mass="{g['m_shank']}" diaginertia="0.05 0.05 0.005"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-L2}" size="0.045" rgba="{col}"/>
          <site name="imu_shank_{s}" pos="0 0 {-0.4*L2:.3f}" size="0.015"/>
          <body name="foot_{s}" pos="0 0 {-L2}">
            <joint name="ankle_{s}" axis="0 -1 0" range="-0.6 0.45"/>
            <inertial pos="{(tf-hb)/2:.3f} 0 {-fd*0.6:.3f}" mass="{g['m_foot']}" diaginertia="0.004 0.004 0.001"/>
            <geom type="box" pos="{(tf-hb)/2:.3f} 0 {-fd+r*0.2:.3f}" size="{(tf+hb)/2:.3f} 0.045 0.018" rgba="0.25 0.25 0.25 1"/>
            <geom name="heel_{s}" type="sphere" pos="{-hb} 0 {-fd}" size="{r}" contype="1" conaffinity="1" rgba="0.9 0.2 0.2 1"/>
            <geom name="toe_{s}" type="sphere" pos="{tf} 0 {-fd}" size="{r}" contype="1" conaffinity="1" rgba="0.2 0.8 0.2 1"/>
            <site name="s_heel_{s}" type="sphere" pos="{-hb} 0 {-fd}" size="{1.6*r}" rgba="0 0 0 0"/>
            <site name="s_toe_{s}" type="sphere" pos="{tf} 0 {-fd}" size="{1.6*r}" rgba="0 0 0 0"/>
          </body>
        </body>
      </body>"""


def build_xml(cfg, z0=0.95):
    g, sim = cfg["geom"], cfg["sim"]
    w = g["hip_halfwidth"]
    sensors = []
    for s in IMU_SITES:
        sensors.append(f'<gyro name="gyro_{s}" site="imu_{s}"/>')
        sensors.append(f'<accelerometer name="acc_{s}" site="imu_{s}"/>')
    for j in JOINT_NAMES:
        sensors.append(f'<jointpos name="pos_{j}" joint="{j}"/>')
    for j in JOINT_NAMES:
        sensors.append(f'<jointvel name="vel_{j}" joint="{j}"/>')
    for c in CONTACTS:
        sensors.append(f'<touch name="touch_{c}" site="s_{c}"/>')
    motors = "\n".join(f'<motor name="m_{j}" joint="{j}" gear="1"/>' for j in JOINT_NAMES)
    return f"""
<mujoco model="exokappa_bilateral">
  <compiler angle="radian"/>
  <option timestep="{sim['dt']}" integrator="RK4"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <default>
    <geom contype="0" conaffinity="0" friction="1 0.005 0.0001"/>
    <joint damping="0.5" armature="0.01" limited="true"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".92 .92 .92" rgb2=".78 .78 .78" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 4" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0 -2 3" dir="0 1 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="60 3 0.1" material="grid" contype="1" conaffinity="1"/>
    <body name="pelvis" pos="0 0 {z0}" gravcomp="1">
      <joint name="pelvis_x" type="slide" axis="1 0 0" limited="false" damping="0"/>
      <joint name="pelvis_z" type="slide" axis="0 0 1" limited="false" damping="0"/>
      <inertial pos="0 0 0" mass="{g['m_pelvis']}" diaginertia="0.1 0.1 0.1"/>
      <geom type="box" size="0.07 {w+0.06} 0.05" rgba="0.3 0.3 0.45 1"/>
      <site name="imu_pelvis" pos="0 0 0" size="0.015"/>
      <camera name="side" mode="track" pos="0 -2.6 -0.35" xyaxes="1 0 0 0 0 1"/>
      {_leg_xml('L', w, g)}
      {_leg_xml('R', -w, g)}
    </body>
  </worldbody>
  <actuator>
    <position name="a_pelvis_x" joint="pelvis_x" kp="{sim['pelvis_kp']}" kv="{sim['pelvis_kv']}"/>
    <position name="a_pelvis_z" joint="pelvis_z" kp="{sim['pelvis_kp_z']}" kv="{sim['pelvis_kv_z']}"/>
    {motors}
  </actuator>
  <sensor>
    {chr(10).join('    ' + s for s in sensors)}
  </sensor>
</mujoco>"""


def build_model(cfg, z0=0.95):
    return mujoco.MjModel.from_xml_string(build_xml(cfg, z0))


def sensor_index(model):
    """Diccionario nombre -> slice en data.sensordata."""
    out = {}
    for i in range(model.nsensor):
        s = model.sensor(i)
        out[s.name] = slice(int(s.adr[0]), int(s.adr[0] + s.dim[0]))
    return out
