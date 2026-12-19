import sys, numpy as np, mujoco
import ctrl2 as C
scene=sys.argv[1]; T=float(sys.argv[2])
m=mujoco.MjModel.from_xml_path(scene); d=mujoco.MjData(m); dt=m.opt.timestep
p=dict(C.P)
falls=runs=0
for seed in range(4):
  for level in (True,False):
    for h,rc,pc in [(0.28,0,0),(0.22,0,0),(0.30,6,-6),(0.26,-6,6)]:
      rng=np.random.default_rng(seed); runs+=1
      c=C.Ctrl(m,p); c.h,c.level=h,level
      c.reset(d,x=rng.uniform(-1,1),y=rng.uniform(-1,1),yaw=rng.uniform(-3,3))
      kv=kw=0; tnext=0; fell=None
      for k in range(int(T/dt)):
        t=k*dt
        if t>=tnext: kv,kw=rng.integers(-1,2),rng.integers(-1,2); tnext=t+rng.uniform(0.2,1.5)
        wl=min(p['WMAX'],p['ALAT']/max(abs(c.v),0.3))
        c.roll_cmd=np.radians(rc)+(p['LEAN']*np.arctan(c.v*c.w/9.81) if level else 0)
        c.pitch_cmd=np.radians(pc)
        c.step(d,kv*p['VMAX'],kw*wl,dt); mujoco.mj_step(m,d)
        r,pt=C.quat_rp(d.qpos[3:7])
        if d.qpos[2]<0.15 or abs(r)>1 or abs(pt)>1: fell=t; break
        if abs(d.qpos[0])>5.5 or abs(d.qpos[1])>5.5: c.reset(d)
      if fell is not None:
        falls+=1; print(f'fell seed{seed} lev{level} h{h} rc{rc} pc{pc} t{fell:.1f} at x{d.qpos[0]:.2f} y{d.qpos[1]:.2f} roll{np.degrees(r):.0f} pitch{np.degrees(pt):.0f}',flush=True)
print(scene,'falls',falls,'/',runs,flush=True)
