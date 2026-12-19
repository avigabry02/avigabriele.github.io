"""Write sim/scene_web.xml: Go2-W + a heightfield playground."""
import numpy as np
from pathlib import Path

N, R, ZMAX = 121, 6.0, 0.4            # 121x121 grid over 12 x 12 m, 10 cm cells
xs = np.linspace(-R, R, N)
X, Y = np.meshgrid(xs, xs)            # row = y, col = x (MuJoCo hfield layout)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# banked lane along x at y in [-1.7, -0.5]: rises toward -y (about 11 deg)
taper = smooth(0.8, 1.8, X) * (1 - smooth(4.2, 5.2, X))
# rises from y=-0.5 to y=-1.7, then falls back gently to y=-2.9 (a smooth ridge, no cliff)
up = np.clip((-0.5 - Y) / 1.2, 0, 1)
down = np.clip((Y + 2.9) / 1.2, 0, 1)
bank = 0.24 * np.minimum(up, down) * taper
# hill
hill = 0.25 * np.exp(-((X + 2.6) ** 2 + (Y - 2.2) ** 2) / (2 * 0.75 ** 2))
H = np.maximum(bank, hill)
ZMAX = float(H.max())
elev = " ".join(f"{v:.4f}" for v in (H[::-1] / ZMAX).ravel())

xml = f"""<mujoco model="go2w playground">
  <include file="go2w_web.xml"/>
  <option timestep="0.002"/>
  <asset>
    <hfield name="terrain" nrow="{N}" ncol="{N}" size="{R} {R} {ZMAX} 0.05" elevation="{elev}"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05" pos="0 0 -0.0005" rgba="0.2 0.3 0.4 1" friction="0.9 0.005 0.0005"/>
    <geom name="terrain" type="hfield" hfield="terrain" rgba="0.85 0.45 0.15 1" friction="0.9 0.005 0.0005"/>
    <geom name="bump1" type="capsule" fromto="-1.0 -3.6 0 -1.0 -2.6 0" size="0.035" rgba="0.92 0.92 0.92 1"/>
    <geom name="bump2" type="capsule" fromto="-0.4 -3.6 0 -0.4 -2.6 0" size="0.035" rgba="0.92 0.92 0.92 1"/>
    <geom name="bump3" type="capsule" fromto="0.2 -3.6 0 0.2 -2.6 0" size="0.035" rgba="0.92 0.92 0.92 1"/>
    <body name="cone1" pos="1.8 1.2 0.15"><freejoint/><geom type="cylinder" size="0.06 0.15" mass="0.25" rgba="1 0.42 0.1 1"/></body>
    <body name="cone2" pos="2.1 1.6 0.15"><freejoint/><geom type="cylinder" size="0.06 0.15" mass="0.25" rgba="1 0.42 0.1 1"/></body>
    <body name="cone3" pos="2.4 1.2 0.15"><freejoint/><geom type="cylinder" size="0.06 0.15" mass="0.25" rgba="1 0.42 0.1 1"/></body>
    <body name="ball" pos="-1.5 -1.2 0.15"><freejoint/><geom type="sphere" size="0.15" mass="0.4" rgba="0.95 0.95 0.95 1"/></body>
  </worldbody>
</mujoco>
"""
Path("sim/scene_web.xml").write_text(xml)
print("max height", H.max().round(3), "file kB", len(xml) // 1024)
