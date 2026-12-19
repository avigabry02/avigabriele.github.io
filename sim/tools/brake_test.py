import numpy as np, mujoco, ctrl2 as C
m=mujoco.MjModel.from_xml_path('sim/scene_web.xml'); d=mujoco.MjData(m); dt=m.opt.timestep
def profile(t, V=1.0, a_up=1.0, cruise=1.5, a_br=2.5):
    t1=V/a_up; t2=t1+cruise; t3=t2+V/a_br
    if t<t1: return a_up*t, a_up
    if t<t2: return V, 0.0
    if t<t3: return V-a_br*(t-t2), -a_br
    return 0.0, 0.0
def run(a_br, level, V=1.0, x0=-2.5, y0=0.5):
    p=dict(C.P); c=C.Ctrl(m,p); c.level=level; c.reset(d,x=x0,y=y0)
    for k in range(int(0.5/dt)): c.step(d,0,0,dt); mujoco.mj_step(m,d)
    T=V/1.0+1.5+V/a_br+1.5; t2=V+1.5
    errs=[]; maxp=0; xb=None; vs=[]
    for k in range(int(T/dt)):
        t=k*dt; vr,ar=profile(t,V,1.0,1.5,a_br)
        r,pt=c.step(d,0,0,dt,lon=(vr,ar)); mujoco.mj_step(m,d)
        vb=np.hypot(d.qvel[0],d.qvel[1]); errs.append(vr-vb)
        if t>=t2 and xb is None: xb=d.qpos[0]
        if t>=t2-0.2: maxp=max(maxp,abs(pt))
        if d.qpos[2]<0.15 or abs(r)>1 or abs(pt)>1: return 'FELL'
    stop=d.qpos[0]-xb; ideal=V*V/(2*a_br)
    return f"rms err {np.sqrt(np.mean(np.square(errs))):.3f} m/s, stop {stop:.2f} m (ideal {ideal:.2f}), max pitch while braking {np.degrees(maxp):.1f} deg"
for a in [1.5,2.5,3.5]:
    for lev in [False,True]:
        print(f"brake {a} m/s2 leveling {'ON ' if lev else 'OFF'}:", run(a,lev))
