"""Controller v2 (to be ported to JS): stiffer legs, body damping through the
legs, optional leveling (P+I on roll/pitch), yaw-rate feedback, wheel torque
and acceleration limits. Run: python ctrl2.py  -> scenario table."""
import itertools, sys
import numpy as np
import mujoco

L1, L2, RW = 0.213, 0.2264, 0.086
HMIN, HMAX = 0.17, 0.36
LEGS = ["FL", "FR", "RL", "RR"]
HIP = {"FL": (0.1934, 0.142), "FR": (0.1934, -0.142), "RL": (-0.1934, 0.142), "RR": (-0.1934, -0.142)}
P = dict(KP=100.0, KD=3.0, KW=2.0, TW=8.0, FY=2.5, KYAW=1.5, ACC=1.2, YACC=2.0,
         KA=1.2, KAD=0.12, KI=3.0, TC=2.0, TD=6.0, KWD=2.0, VMAX=1.0, WMAX=1.5, ALAT=0.8, LEAN=-1.0, KV=1.0, MEQ=20.0, TCB=3.0)


def ik(h):
    D = np.clip((h * h - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1)
    c = -np.arccos(D)
    return np.arctan2(-L2 * np.sin(c), L1 + L2 * np.cos(c)), c


def quat_rp(q):
    w, x, y, z = q
    return (np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))


class Ctrl:
    def __init__(s, m, p=P):
        s.m, s.p = m, dict(p)
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        s.idx = {L + j: (m.jnt_qposadr[jid(f"{L}_{j}_joint")], m.jnt_dofadr[jid(f"{L}_{j}_joint")],
                         mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{L}_{j}"))
                 for L in LEGS for j in ["hip", "thigh", "calf", "wheel"]}
        s.h, s.roll_cmd, s.pitch_cmd, s.level = 0.30, 0.0, 0.0, True

    def reset(s, d, x=0, y=0, yaw=0):
        mujoco.mj_resetData(s.m, d)
        s.v = s.w = s.ri = s.pi = 0.0
        t, c = ik(s.h)
        d.qpos[0:3] = [x, y, s.h + RW + 0.01]
        d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for L in LEGS:
            d.qpos[s.idx[L + "thigh"][0]] = t
            d.qpos[s.idx[L + "calf"][0]] = c
        mujoco.mj_forward(s.m, d)

    def step(s, d, v_cmd, w_cmd, dt, lon=None):
        """lon=(v_ref, a_ref): longitudinal tracking mode (brake test): feedforward from a_ref
        plus feedback on body speed, instead of the rate-limited key command."""
        p = s.p
        if lon is None:
            s.v += np.clip(v_cmd - s.v, -p["ACC"] * dt, p["ACC"] * dt)
        else:
            s.v = lon[0]
        s.w += np.clip(w_cmd - s.w, -p["YACC"] * dt, p["YACC"] * dt)
        roll, pitch = quat_rp(d.qpos[3:7])
        wx, wy, wz = d.qvel[3], d.qvel[4], d.qvel[5]
        er, ep = s.roll_cmd - roll, s.pitch_cmd - pitch
        ri_prev, pi_prev = s.ri, s.pi
        if s.level:
            s.ri = np.clip(s.ri + p["KI"] * er * dt, -0.4, 0.4)
            s.pi = np.clip(s.pi + p["KI"] * ep * dt, -0.4, 0.4)
            r = s.roll_cmd + p["KA"] * er + s.ri - p["KAD"] * wx
            pt = s.pitch_cmd + p["KA"] * ep + s.pi - p["KAD"] * wy
        else:
            s.ri *= 1 - 2 * dt; s.pi *= 1 - 2 * dt
            r = s.roll_cmd + s.ri - p["KAD"] * wx
            pt = s.pitch_cmd + s.pi - p["KAD"] * wy
        r, pt = np.clip(r, -0.45, 0.45), np.clip(pt, -0.45, 0.45)
        # leg heights; anti-windup: if a leg is at its limit, undo this step's integration
        hs = {}
        sat = False
        for L in LEGS:
            hx, hy = HIP[L]
            h_raw = s.h + hy * np.tan(r) - hx * np.tan(pt)
            hs[L] = np.clip(h_raw, HMIN, HMAX)
            sat |= hs[L] != h_raw
        if sat and s.level:
            s.ri, s.pi = ri_prev, pi_prev
        w_ref = s.w + p["KYAW"] * (s.w - wz)
        # wheel speeds: common (drive) and differential (steer) parts, limited separately
        wl = [d.qvel[s.idx[L + "wheel"][1]] for L in LEGS]          # FL FR RL RR
        left, right = (wl[0] + wl[2]) / 2, (wl[1] + wl[3]) / 2
        common_err = s.v / RW - (left + right) / 2
        diff_des = w_ref * 0.142 * p["FY"] / RW                       # right minus left, per side
        diff_err = diff_des - (right - left) / 2
        if lon is None:
            tc = np.clip(p["KW"] * common_err, -p["TC"], p["TC"])
        else:
            v_ref, a_ref = lon
            yaw = np.arctan2(2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]), 1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2))
            v_body = d.qvel[0] * np.cos(yaw) + d.qvel[1] * np.sin(yaw)
            w_wheel_ref = (v_ref + p["KV"] * (v_ref - v_body)) / RW
            tc = p["KW"] * (w_wheel_ref - (left + right) / 2) + p["MEQ"] * a_ref * RW / 4
            tc = np.clip(tc, -p["TCB"], p["TCB"])
        td = np.clip(p["KWD"] * diff_err, -p["TD"], p["TD"])
        for L in LEGS:
            hx, hy = HIP[L]
            t, c = ik(hs[L])
            for j, q_des in (("hip", 0.0), ("thigh", t), ("calf", c)):
                qa, da, a = s.idx[L + j]
                d.ctrl[a] = p["KP"] * (q_des - d.qpos[qa]) - p["KD"] * d.qvel[da]
            side = 1 if hy > 0 else -1                                 # +1 left
            d.ctrl[s.idx[L + "wheel"][2]] = tc - side * td
        return roll, pitch


def scenario(m, d, p, name):
    c = Ctrl(m, p); dt = m.opt.timestep
    S = {
        "fast":  dict(T=6, f=lambda t: (1.6 if t < 4 else 0.0, 0.0)),
        "turn":  dict(T=6, f=lambda t: (1.0, 1.2 if t > 1 else 0.0)),
        "spin":  dict(T=4, f=lambda t: (0.0, 1.5)),
        "slalom": dict(T=8, f=lambda t: (1.2, 1.2 * np.sign(np.sin(t * 1.5)))),
        "lean":  dict(T=3, f=lambda t: (0.0, 0.0), roll=np.radians(10)),
        "bankOFF": dict(T=9, f=lambda t: (0.0 if t < 1 else 0.8, 0.0), x=-0.5, y=-1.1, level=False),
        "bankON":  dict(T=9, f=lambda t: (0.0 if t < 1 else 0.8, 0.0), x=-0.5, y=-1.1, level=True),
        "hill":  dict(T=8, f=lambda t: (1.0, 0.0), x=-4.6, y=2.2),
        "bumps": dict(T=4, f=lambda t: (1.2, 0.0), x=-1.6, y=-3.1),
    }[name]
    c.level = S.get("level", True); c.roll_cmd = S.get("roll", 0.0)
    c.reset(d, S.get("x", 0), S.get("y", 0))
    maxp = maxr = 0; fell = False; rolls = []; wzs = []
    for k in range(int(S["T"] / dt)):
        t = k * dt
        v, w = S["f"](t)
        r, pt = c.step(d, v, w, dt); mujoco.mj_step(m, d)
        maxp = max(maxp, abs(pt)); maxr = max(maxr, abs(r))
        if d.qpos[2] < 0.2 or abs(r) > 1.0 or abs(pt) > 1.0:
            fell = True; break
        if name.startswith("bank") and 2.2 < d.qpos[0] < 3.8: rolls.append(abs(r))
        if name == "turn" and t > 3: wzs.append(d.qvel[5])
    extra = ""
    if rolls: extra = f"bank roll {np.degrees(np.mean(rolls)):.1f}"
    if wzs: extra = f"yaw {np.mean(wzs):.2f}"
    if name == "lean": extra = f"roll {np.degrees(r):.1f}"
    if name == "fast": extra = f"x {d.qpos[0]:.1f}"
    return fell, np.degrees(maxp), np.degrees(maxr), extra


if __name__ == "__main__":
    m = mujoco.MjModel.from_xml_path("sim/scene_web.xml"); d = mujoco.MjData(m)
    names = ["fast", "turn", "spin", "slalom", "lean", "bankOFF", "bankON", "hill", "bumps"]
    for n in names:
        fell, mp, mr, ex = scenario(m, d, P, n)
        print(f"{n:8s} {'FELL' if fell else 'ok  '} max pitch {mp:5.1f} max roll {mr:5.1f}  {ex}")
