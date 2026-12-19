// Go2-W playground: MuJoCo (WebAssembly) physics + three.js rendering.
// Model: Unitree Go2-W (BSD-3, unitree_mujoco), meshes simplified for the web.
// Controller: leg PD on an inverse-kinematics stance (ride height, roll, pitch),
// optional leveling (P+I on body roll/pitch), body damping through the legs,
// wheel speed control with skid steering and yaw-rate feedback.
// The same controller was tested in Python MuJoCo before being ported here.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import loadMujoco from './lib/mujoco.js';

const BASE = new URL('.', import.meta.url).href;
const MESHES = ['base_0', 'base_1', 'base_2', 'base_3', 'base_4', 'hip_0', 'hip_1', 'thigh_0', 'thigh_1',
  'thigh_mirror_0', 'thigh_mirror_1', 'calf_mirror_0', 'calf_mirror_1', 'calf', 'calf_mirror', 'foot', 'wheel'];

// ---------- controller (port of ctrl2.py) ----------
const L1 = 0.213, L2 = 0.2264, RW = 0.086, HALF_TRACK = 0.142, HMIN = 0.17, HMAX = 0.36;
const LEGS = ['FL', 'FR', 'RL', 'RR'];
const HIP = { FL: [0.1934, 0.142], FR: [0.1934, -0.142], RL: [-0.1934, 0.142], RR: [-0.1934, -0.142] };
export const P = {
  KP: 100, KD: 3, KW: 2, FY: 2.5, KYAW: 1.5, ACC: 1.2, YACC: 2.0,
  KA: 1.2, KAD: 0.12, KI: 3.0, TC: 2.0, TD: 6.0, KWD: 2.0,
  VMAX: 1.0, WMAX: 1.5, ALAT: 0.8, LEAN: -1.0,
  KV: 1.0, MEQ: 20, TCB: 3.0,           // brake test: speed feedback, feedforward mass, torque limit
};
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

function ik(h) {
  const D = clamp((h * h - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1);
  const c = -Math.acos(D);
  return [Math.atan2(-L2 * Math.sin(c), L1 + L2 * Math.cos(c)), c];
}
function quatRP(q0, q1, q2, q3) {
  return [Math.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2)),
          Math.asin(clamp(2 * (q0 * q2 - q3 * q1), -1, 1))];
}

export class Controller {
  constructor(mj, m) {
    this.idx = {};
    const J = mj.mjtObj.mjOBJ_JOINT.value, A = mj.mjtObj.mjOBJ_ACTUATOR.value;
    for (const L of LEGS) for (const j of ['hip', 'thigh', 'calf', 'wheel']) {
      const jid = mj.mj_name2id(m, J, `${L}_${j}_joint`);
      this.idx[L + j] = [m.jnt_qposadr[jid], m.jnt_dofadr[jid], mj.mj_name2id(m, A, `${L}_${j}`)];
    }
    this.h = 0.28; this.rollCmd = 0; this.pitchCmd = 0; this.level = true;
    this.v = this.w = this.ri = this.pi = 0;
  }
  resetState() { this.v = this.w = this.ri = this.pi = 0; }
  pose(d, x, y, yaw) {
    const [t, c] = ik(this.h);
    d.qpos[0] = x; d.qpos[1] = y; d.qpos[2] = this.h + RW + 0.01;
    d.qpos[3] = Math.cos(yaw / 2); d.qpos[4] = 0; d.qpos[5] = 0; d.qpos[6] = Math.sin(yaw / 2);
    for (const L of LEGS) { d.qpos[this.idx[L + 'thigh'][0]] = t; d.qpos[this.idx[L + 'calf'][0]] = c; }
  }
  // lon = [vRef, aRef]: longitudinal tracking (brake test) instead of the key command
  step(d, vKey, wKey, dt, lon = null) {
    const p = P;
    const vCmd = vKey * p.VMAX;
    const wLim = Math.min(p.WMAX, p.ALAT / Math.max(Math.abs(this.v), 0.3));
    const wCmd = wKey * wLim;
    if (lon) this.v = lon[0];
    else this.v += clamp(vCmd - this.v, -p.ACC * dt, p.ACC * dt);
    this.w += clamp(wCmd - this.w, -p.YACC * dt, p.YACC * dt);
    const [roll, pitch] = quatRP(d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6]);
    const wx = d.qvel[3], wy = d.qvel[4], wz = d.qvel[5];
    const lean = this.level ? p.LEAN * Math.atan(this.v * this.w / 9.81) : 0;
    const rTarget = this.rollCmd + lean, pTarget = this.pitchCmd;
    const er = rTarget - roll, ep = pTarget - pitch;
    let r, pt;
    const riPrev = this.ri, piPrev = this.pi;
    if (this.level) {
      this.ri = clamp(this.ri + p.KI * er * dt, -0.4, 0.4);
      this.pi = clamp(this.pi + p.KI * ep * dt, -0.4, 0.4);
      r = rTarget + p.KA * er + this.ri - p.KAD * wx;
      pt = pTarget + p.KA * ep + this.pi - p.KAD * wy;
    } else {
      this.ri *= 1 - 2 * dt; this.pi *= 1 - 2 * dt;
      r = rTarget + this.ri - p.KAD * wx;
      pt = pTarget + this.pi - p.KAD * wy;
    }
    r = clamp(r, -0.45, 0.45); pt = clamp(pt, -0.45, 0.45);
    // leg heights; anti-windup: if a leg is at its limit, undo this step's integration
    const hs = {};
    let sat = false;
    for (const L of LEGS) {
      const [hx, hy] = HIP[L];
      const raw = this.h + hy * Math.tan(r) - hx * Math.tan(pt);
      hs[L] = clamp(raw, HMIN, HMAX);
      if (hs[L] !== raw) sat = true;
    }
    if (sat && this.level) { this.ri = riPrev; this.pi = piPrev; }
    const wRef = this.w + p.KYAW * (this.w - wz);
    // wheel torque = drive part (common) + steer part (differential), limited separately:
    // a large drive torque makes the body pitch up (wheelie), steering needs more.
    const wl = LEGS.map((L) => d.qvel[this.idx[L + 'wheel'][1]]);   // FL FR RL RR
    const left = (wl[0] + wl[2]) / 2, right = (wl[1] + wl[3]) / 2;
    let tc;
    if (!lon) tc = clamp(p.KW * (this.v / RW - (left + right) / 2), -p.TC, p.TC);
    else {
      // longitudinal controller: feedforward from the reference acceleration (m a r / 4 per wheel)
      // + feedback on the body speed, through the wheel speed loop
      const [vRef, aRef] = lon;
      const yaw = Math.atan2(2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]), 1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2));
      const vBody = d.qvel[0] * Math.cos(yaw) + d.qvel[1] * Math.sin(yaw);
      const wWheelRef = (vRef + p.KV * (vRef - vBody)) / RW;
      tc = clamp(p.KW * (wWheelRef - (left + right) / 2) + p.MEQ * aRef * RW / 4, -p.TCB, p.TCB);
    }
    const diffDes = wRef * HALF_TRACK * p.FY / RW;
    const td = clamp(p.KWD * (diffDes - (right - left) / 2), -p.TD, p.TD);
    for (const L of LEGS) {
      const [, hy] = HIP[L];
      const [t, c] = ik(hs[L]);
      const targets = [['hip', 0], ['thigh', t], ['calf', c]];
      for (const [j, qd] of targets) {
        const [qa, da, a] = this.idx[L + j];
        d.ctrl[a] = p.KP * (qd - d.qpos[qa]) - p.KD * d.qvel[da];
      }
      const side = hy > 0 ? 1 : -1;                                  // +1 left
      d.ctrl[this.idx[L + 'wheel'][2]] = tc - side * td;
    }
    return [roll, pitch];
  }
}

// ---------- rendering helpers ----------
function gridTexture(dark) {
  const c = document.createElement('canvas'); c.width = c.height = 256;
  const g = c.getContext('2d');
  const a = dark ? '#1c2a3a' : '#cfd8e3', b = dark ? '#223246' : '#dbe3ec';
  g.fillStyle = a; g.fillRect(0, 0, 256, 256);
  g.fillStyle = b; g.fillRect(0, 0, 128, 128); g.fillRect(128, 128, 128, 128);
  g.strokeStyle = dark ? 'rgba(255,255,255,0.10)' : 'rgba(20,30,50,0.12)'; g.lineWidth = 2;
  g.strokeRect(0, 0, 256, 256);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function meshGeometry(m, id) {
  const va = m.mesh_vertadr[id], vn = m.mesh_vertnum[id], fa = m.mesh_faceadr[id], fn = m.mesh_facenum[id];
  const pos = new Float32Array(fn * 9);
  for (let f = 0; f < fn; f++) for (let k = 0; k < 3; k++) {
    const v = va + m.mesh_face[3 * (fa + f) + k];
    pos[9 * f + 3 * k] = m.mesh_vert[3 * v]; pos[9 * f + 3 * k + 1] = m.mesh_vert[3 * v + 1]; pos[9 * f + 3 * k + 2] = m.mesh_vert[3 * v + 2];
  }
  let geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo = mergeVertices(geo, 1e-5);        // shared vertices -> smooth shading
  geo.computeVertexNormals();
  return geo;
}

function hfieldGeometry(m, id, groundColor, rampColor) {
  const nr = m.hfield_nrow[id], nc = m.hfield_ncol[id];
  const sx = m.hfield_size[4 * id], sy = m.hfield_size[4 * id + 1], sz = m.hfield_size[4 * id + 2];
  const adr = m.hfield_adr[id];
  const pos = new Float32Array(nr * nc * 3), col = new Float32Array(nr * nc * 3), uv = new Float32Array(nr * nc * 2);
  const c0 = new THREE.Color(groundColor), c1 = new THREE.Color(rampColor), tmp = new THREE.Color();
  for (let r = 0; r < nr; r++) for (let c = 0; c < nc; c++) {
    const i = r * nc + c, z = m.hfield_data[adr + i] * sz;
    const x = -sx + (2 * sx * c) / (nc - 1), y = -sy + (2 * sy * r) / (nr - 1);
    pos.set([x, y, z + 0.002], 3 * i);
    uv.set([x, y], 2 * i);
    tmp.copy(c0).lerp(c1, Math.min(1, z / 0.04)); col.set([tmp.r, tmp.g, tmp.b], 3 * i);
  }
  const idx = [];
  for (let r = 0; r < nr - 1; r++) for (let c = 0; c < nc - 1; c++) {
    const a = r * nc + c, b = a + 1, d = a + nc, e = d + 1;
    idx.push(a, b, e, a, e, d);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(idx); geo.computeVertexNormals();
  return geo;
}

// ---------- main ----------
export async function startPlayground(root, { onProgress = () => {}, onReady = () => {} } = {}) {
  const canvasHost = root.querySelector('.pg-canvas');
  onProgress('Loading MuJoCo (WebAssembly)…');
  const mj = await loadMujoco({ locateFile: (f) => BASE + 'lib/' + f });

  onProgress('Loading the Go2-W model…');
  mj.FS.mkdir('/w'); mj.FS.mkdir('/w/meshes');
  const getText = async (f) => (await fetch(BASE + 'model/' + f)).text();
  mj.FS.writeFile('/w/scene_web.xml', await getText('scene_web.xml'));
  mj.FS.writeFile('/w/go2w_web.xml', await getText('go2w_web.xml'));
  await Promise.all(MESHES.map(async (n) => {
    const buf = await (await fetch(BASE + `model/meshes/${n}.stl`)).arrayBuffer();
    mj.FS.writeFile(`/w/meshes/${n}.stl`, new Uint8Array(buf));
  }));
  const m = mj.MjModel.from_xml_path('/w/scene_web.xml');
  const d = new mj.MjData(m);
  const ctrl = new Controller(mj, m);
  const dt = m.opt.timestep;

  const startPose = () => { mj.mj_resetData(m, d); ctrl.resetState(); ctrl.pose(d, 0, 0, 0); mj.mj_forward(m, d); };
  startPose();

  // three.js scene
  const dark = () => document.documentElement.getAttribute('data-theme') !== 'light';
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  canvasHost.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 80);
  camera.up.set(0, 0, 1);
  camera.position.set(-1.6, -1.9, 1.1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0, 0.3);
  controls.enableDamping = true; controls.maxPolarAngle = Math.PI * 0.49;
  controls.minDistance = 0.8; controls.maxDistance = 8; controls.enablePan = false;
  controls.update();

  const hemi = new THREE.HemisphereLight(0xdfe9ff, 0x2a2018, 1.4); scene.add(hemi);
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3, near: 0.1, far: 20 });
  sun.shadow.bias = -0.0005; scene.add(sun); scene.add(sun.target);

  const floorTex = gridTexture(true);
  const floorMat = new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.9 });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(80, 80), floorMat);
  floorTex.repeat.set(80, 80); floor.receiveShadow = true; scene.add(floor);

  // geoms
  const objs = [];                       // {obj, gid, dynamic}
  const geomOfMesh = new Map();
  const matCache = new Map();
  const material = (rgba, opts = {}) => {
    const key = rgba.join(',') + JSON.stringify(opts);
    if (!matCache.has(key)) {
      const mat = new THREE.MeshStandardMaterial({ color: new THREE.Color(rgba[0], rgba[1], rgba[2]),
        roughness: 0.62, metalness: 0.0, ...opts });
      mat.color.convertSRGBToLinear();
      matCache.set(key, mat);
    }
    return matCache.get(key);
  };
  for (let g = 0; g < m.ngeom; g++) {
    if (m.geom_group[g] === 3) continue;          // collision-only geoms
    const type = m.geom_type[g], s = [m.geom_size[3 * g], m.geom_size[3 * g + 1], m.geom_size[3 * g + 2]];
    const mid = m.geom_matid[g];
    const rgba = mid >= 0 ? Array.from(m.mat_rgba.slice(4 * mid, 4 * mid + 4)) : Array.from(m.geom_rgba.slice(4 * g, 4 * g + 4));
    let geo = null, mat = material(rgba);
    if (type === 0) continue;                               // plane: drawn as the floor
    else if (type === 1) {                                  // hfield
      geo = hfieldGeometry(m, m.geom_dataid[g], 0xffffff, 0xf08a4b);
      const tex = gridTexture(true); tex.repeat.set(1, 1);
      mat = new THREE.MeshStandardMaterial({ map: tex, vertexColors: true, roughness: 0.9 });
      floor.userData.hfieldMat = mat;
    }
    else if (type === 2) geo = new THREE.SphereGeometry(s[0], 32, 16);
    else if (type === 3) { geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 24); geo.rotateX(Math.PI / 2); }
    else if (type === 5) { geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 32); geo.rotateX(Math.PI / 2); }
    else if (type === 6) geo = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
    else if (type === 7) geo = meshGeometry(m, m.geom_dataid[g]);
    else continue;
    const obj = new THREE.Mesh(geo, mat);
    obj.castShadow = type !== 1; obj.receiveShadow = true;
    obj.matrixAutoUpdate = false;
    obj.userData.body = m.geom_bodyid[g];
    scene.add(obj);
    objs.push({ obj, g, dynamic: m.geom_bodyid[g] !== 0 });
  }
  const syncGeoms = (all) => {
    for (const { obj, g, dynamic } of objs) {
      if (!dynamic && !all) continue;
      const p = d.geom_xpos, R = d.geom_xmat;
      obj.matrix.set(R[9 * g], R[9 * g + 1], R[9 * g + 2], p[3 * g],
                     R[9 * g + 3], R[9 * g + 4], R[9 * g + 5], p[3 * g + 1],
                     R[9 * g + 6], R[9 * g + 7], R[9 * g + 8], p[3 * g + 2],
                     0, 0, 0, 1);
      obj.matrixWorldNeedsUpdate = true;
    }
  };
  syncGeoms(true);

  const applyTheme = () => {
    const dk = true;                     // the simulator stays dark in both site themes
    const bg = new THREE.Color(dk ? 0x0d1117 : 0xe9eef4);
    scene.background = bg; scene.fog = new THREE.Fog(bg, 7, 22);
    const t = gridTexture(dk); t.repeat.set(80, 80);
    floorMat.map = t; floorMat.needsUpdate = true;
    if (floor.userData.hfieldMat) { const h = gridTexture(dk); floor.userData.hfieldMat.map = h; floor.userData.hfieldMat.needsUpdate = true; }
  };
  applyTheme();
  new MutationObserver(applyTheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  // ---------- input ----------
  const keys = new Set();
  let active = false;
  root.addEventListener('pointerenter', () => { active = true; });
  root.addEventListener('pointerleave', () => { active = false; });
  const keyMap = { ArrowUp: 'up', KeyW: 'up', ArrowDown: 'down', KeyS: 'down', ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right' };
  window.addEventListener('keydown', (e) => {
    const k = keyMap[e.code];
    if (!k || !(active || root.contains(document.activeElement))) return;
    if (e.target.matches && e.target.matches('input, textarea')) return;
    keys.add(k); e.preventDefault();
    root.classList.add('pg-driving');
  });
  window.addEventListener('keyup', (e) => { const k = keyMap[e.code]; if (k) keys.delete(k); });
  window.addEventListener('blur', () => keys.clear());
  root.querySelectorAll('[data-drive]').forEach((b) => {
    const k = b.dataset.drive;
    const on = (e) => { e.preventDefault(); keys.add(k); b.classList.add('on'); b.setPointerCapture?.(e.pointerId); root.classList.add('pg-driving'); };
    const off = () => { keys.delete(k); b.classList.remove('on'); };
    b.addEventListener('pointerdown', on); b.addEventListener('pointerup', off);
    b.addEventListener('pointercancel', off); b.addEventListener('lostpointercapture', off);
  });

  // UI controls
  const $ = (s) => root.querySelector(s);
  const levelBox = $('#pg-level'), hSl = $('#pg-height'), rSl = $('#pg-roll'), pSl = $('#pg-pitch');
  const syncUI = () => {
    ctrl.level = levelBox.checked;
    ctrl.h = parseFloat(hSl.value) / 100;
    ctrl.rollCmd = parseFloat(rSl.value) * Math.PI / 180;
    ctrl.pitchCmd = parseFloat(pSl.value) * Math.PI / 180;
    $('#pg-height-v').textContent = `${hSl.value} cm`;
    $('#pg-roll-v').textContent = `${rSl.value}°`;
    $('#pg-pitch-v').textContent = `${pSl.value}°`;
  };
  [levelBox, hSl, rSl, pSl].forEach((el) => el.addEventListener('input', syncUI));
  syncUI();
  const teleport = (x, y, yaw) => {
    const dx = x - d.qpos[0], dy = y - d.qpos[1];
    mj.mj_resetData(m, d); ctrl.resetState(); ctrl.pose(d, x, y, yaw); mj.mj_forward(m, d);
    camera.position.x += dx; camera.position.y += dy; controls.target.x += dx; controls.target.y += dy;
    trace.length = 0;
  };
  $('#pg-reset').addEventListener('click', () => { test = null; setAttitudeMode(); resultEl.textContent = ''; teleport(0, 0, 0); });
  // ---------- brake test ----------
  // speed profile: accelerate at 1 m/s2 to V, cruise 1.5 s, brake at the chosen deceleration
  const decelSl = $('#pg-decel'), resultEl = $('#pg-result'), traceLabel = $('#pg-trace-label');
  const syncDecel = () => { $('#pg-decel-v').textContent = `${parseFloat(decelSl.value).toFixed(1)} m/s²`; };
  decelSl.addEventListener('input', syncDecel); syncDecel();
  let test = null, traceMode = 'attitude';
  const speedTrace = [];
  const profile = (t, V, aBr) => {
    const t1 = V, t2 = t1 + 1.5, t3 = t2 + V / aBr;
    if (t < t1) return [t, 1];
    if (t < t2) return [V, 0];
    if (t < t3) return [V - aBr * (t - t2), -aBr];
    return [0, 0];
  };
  const setAttitudeMode = () => {
    traceMode = 'attitude';
    traceLabel.textContent = 'body roll (orange) and pitch (blue), last 10 s, ±20°';
  };
  setAttitudeMode();
  $('#pg-brake').addEventListener('click', () => {
    teleport(-3.2, 0.3, 0);
    camera.position.set(-2.4, -2.3, 0.9); controls.target.set(-2.2, 0.3, 0.3);
    const V = 1.2, aBr = parseFloat(decelSl.value);
    test = { t: 0, V, aBr, tBrake: V + 1.5, tEnd: V + 1.5 + V / aBr + 1.0, start: null, peak: 0 };
    speedTrace.length = 0; traceMode = 'speed';
    traceLabel.textContent = 'speed: reference (dashed) and measured (orange), m/s';
    resultEl.textContent = `Brake test: 1.2 m/s, then ${aBr.toFixed(1)} m/s² to a stop…`;
    root.classList.add('pg-driving');
  });

  $('#pg-bank').addEventListener('click', () => {
    test = null; setAttitudeMode(); resultEl.textContent = '';
    teleport(0.2, -1.1, 0);
    camera.position.set(0.2 + 2.2, -1.1 - 2.4, 1.0); controls.target.set(0.2, -1.1, 0.3);
  });

  // ---------- drag to push ----------
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  let drag = null;                                 // {body, local, plane, target}
  const dragLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({ color: 0xe8590c }));
  dragLine.visible = false; dragLine.frustumCulled = false; scene.add(dragLine);
  const toNDC = (e) => {
    const r = renderer.domElement.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  };
  const bodyPoint = (b, local) => {           // world position of a body-fixed point
    const R = d.xmat, p = d.xpos;
    return new THREE.Vector3(
      p[3 * b] + R[9 * b] * local.x + R[9 * b + 1] * local.y + R[9 * b + 2] * local.z,
      p[3 * b + 1] + R[9 * b + 3] * local.x + R[9 * b + 4] * local.y + R[9 * b + 5] * local.z,
      p[3 * b + 2] + R[9 * b + 6] * local.x + R[9 * b + 7] * local.y + R[9 * b + 8] * local.z);
  };
  renderer.domElement.addEventListener('pointerdown', (e) => {
    toNDC(e); ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObjects(objs.filter((o) => o.dynamic).map((o) => o.obj))[0];
    if (!hit) return;
    let b = hit.object.userData.body;
    while (m.body_parentid[b] !== 0) b = m.body_parentid[b];      // push the whole robot from its root
    const R = d.xmat, p = d.xpos, w = hit.point.clone().sub(new THREE.Vector3(p[3 * b], p[3 * b + 1], p[3 * b + 2]));
    const local = new THREE.Vector3(R[9 * b] * w.x + R[9 * b + 3] * w.y + R[9 * b + 6] * w.z,
      R[9 * b + 1] * w.x + R[9 * b + 4] * w.y + R[9 * b + 7] * w.z, R[9 * b + 2] * w.x + R[9 * b + 5] * w.y + R[9 * b + 8] * w.z);
    const normal = new THREE.Vector3(); camera.getWorldDirection(normal);
    drag = { body: b, local, plane: new THREE.Plane().setFromNormalAndCoplanarPoint(normal, hit.point), target: hit.point.clone(), last: null };
    controls.enabled = false; renderer.domElement.setPointerCapture(e.pointerId);
    root.classList.add('pg-driving');
  });
  renderer.domElement.addEventListener('pointermove', (e) => {
    if (!drag) return;
    toNDC(e); ray.setFromCamera(ndc, camera); ray.ray.intersectPlane(drag.plane, drag.target);
  });
  const endDrag = () => {
    if (!drag) return;
    for (let i = 0; i < 6; i++) d.xfrc_applied[6 * drag.body + i] = 0;
    drag = null; controls.enabled = true; dragLine.visible = false;
  };
  renderer.domElement.addEventListener('pointerup', endDrag);
  renderer.domElement.addEventListener('pointercancel', endDrag);

  const applyDrag = () => {
    if (!drag) return;
    const b = drag.body, mass = m.body_subtreemass[b];
    const pw = bodyPoint(b, drag.local);
    const vel = drag.last ? pw.clone().sub(drag.last).divideScalar(dt) : new THREE.Vector3();
    drag.last = pw;
    const k = 60 * mass, c = 2 * Math.sqrt(k * mass) * 0.6;
    const F = drag.target.clone().sub(pw).multiplyScalar(k).sub(vel.multiplyScalar(c));
    const maxF = 25 * mass; if (F.length() > maxF) F.setLength(maxF);
    const com = new THREE.Vector3(d.xipos[3 * b], d.xipos[3 * b + 1], d.xipos[3 * b + 2]);
    const T = pw.clone().sub(com).cross(F);
    d.xfrc_applied.set([F.x, F.y, F.z, T.x, T.y, T.z], 6 * b);
    dragLine.geometry.setFromPoints([pw, drag.target]); dragLine.visible = true;
  };

  // ---------- HUD + trace ----------
  const hud = { v: $('#pg-speed'), r: $('#pg-rollv'), p: $('#pg-pitchv') };
  const traceCanvas = $('#pg-trace'), tg = traceCanvas.getContext('2d');
  const trace = [];
  const drawTrace = () => {
    const W = traceCanvas.width = traceCanvas.clientWidth * devicePixelRatio;
    const H = traceCanvas.height = traceCanvas.clientHeight * devicePixelRatio;
    tg.clearRect(0, 0, W, H);
    if (traceMode === 'speed') {
      const vmax = 1.4, y = (v) => H - 4 - (v / vmax) * (H - 8);
      const n = Math.max(speedTrace.length, Math.round((test ? test.tEnd : 5) * 30));
      tg.strokeStyle = 'rgba(255,255,255,0.12)'; tg.lineWidth = 1;
      tg.beginPath(); tg.moveTo(0, y(0)); tg.lineTo(W, y(0)); tg.moveTo(0, y(1.2)); tg.lineTo(W, y(1.2)); tg.stroke();
      const line = (k, color, dash) => {
        tg.setLineDash(dash); tg.strokeStyle = color; tg.lineWidth = 2 * devicePixelRatio; tg.beginPath();
        speedTrace.forEach((s, i) => { const x = (i / (n - 1)) * W; i ? tg.lineTo(x, y(s[k])) : tg.moveTo(x, y(s[k])); });
        tg.stroke(); tg.setLineDash([]);
      };
      line(0, 'rgba(255,255,255,0.75)', [6, 5]); line(1, '#e8590c', []);
      return;
    }
    const deg = 20, y = (a) => H / 2 - (a / deg) * (H / 2 - 4);
    tg.strokeStyle = 'rgba(255,255,255,0.18)'; tg.lineWidth = 1;
    tg.beginPath(); tg.moveTo(0, H / 2); tg.lineTo(W, H / 2); tg.stroke();
    const n = 300;
    const line = (key, color) => {
      tg.strokeStyle = color; tg.lineWidth = 2 * devicePixelRatio; tg.beginPath();
      trace.forEach((s, i) => { const x = W - ((trace.length - 1 - i) / (n - 1)) * W; i ? tg.lineTo(x, y(s[key])) : tg.moveTo(x, y(s[key])); });
      tg.stroke();
    };
    line(1, '#4cc2ff'); line(0, '#e8590c');
  };

  // ---------- loop ----------
  const resize = () => {
    const w = canvasHost.clientWidth, h = canvasHost.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(canvasHost); resize();

  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }, { threshold: 0.05 }).observe(root);
  let last = performance.now(), traceAcc = 0;
  const prevBase = new THREE.Vector3(d.qpos[0], d.qpos[1], 0);

  function frame(now) {
    requestAnimationFrame(frame);
    if (!visible || document.hidden) { last = now; return; }
    const elapsed = Math.min((now - last) / 1000, 1 / 20); last = now;
    const vKey = (keys.has('up') ? 1 : 0) - (keys.has('down') ? 1 : 0);
    const wKey = (keys.has('left') ? 1 : 0) - (keys.has('right') ? 1 : 0);
    const n = Math.max(1, Math.round(elapsed / dt));
    if (test && (vKey || wKey)) { test = null; resultEl.textContent = 'Brake test stopped: you took the controls.'; }
    if (!test && traceMode === 'speed' && (vKey || wKey)) { setAttitudeMode(); resultEl.textContent = ''; }
    let rp = [0, 0], ref = null;
    for (let i = 0; i < n; i++) {
      if (test) {
        ref = profile(test.t, test.V, test.aBr);
        rp = ctrl.step(d, 0, 0, dt, ref);
        if (test.t >= test.tBrake && !test.start) test.start = [d.qpos[0], d.qpos[1]];
        if (test.t >= test.tBrake - 0.2) test.peak = Math.max(test.peak, Math.abs(rp[1]));
        test.t += dt;
      } else rp = ctrl.step(d, vKey, wKey, dt);
      applyDrag();
      mj.mj_step(m, d);
    }
    if (test && test.t >= test.tEnd) {
      const dist = Math.hypot(d.qpos[0] - test.start[0], d.qpos[1] - test.start[1]);
      const ideal = test.V * test.V / (2 * test.aBr);
      resultEl.innerHTML = `Stopped in <b>${dist.toFixed(2)} m</b> (ideal ${ideal.toFixed(2)} m) · nose dive <b>${(test.peak * 180 / Math.PI).toFixed(1)}°</b> with leveling ${ctrl.level ? 'on' : 'off'}`;
      test = null;
    }
    // fallen over? stand it back up where it is
    if (d.qpos[2] < 0.16 || Math.abs(rp[0]) > 1.1 || Math.abs(rp[1]) > 1.1) {
      const yaw = Math.atan2(2 * (d.qpos[3] * d.qpos[6] + d.qpos[4] * d.qpos[5]), 1 - 2 * (d.qpos[5] ** 2 + d.qpos[6] ** 2));
      teleport(d.qpos[0], d.qpos[1], yaw);
    }
    // out of the playground? bring it back
    if (Math.abs(d.qpos[0]) > 9 || Math.abs(d.qpos[1]) > 9) teleport(0, 0, 0);

    // camera follows the robot
    const base = new THREE.Vector3(d.qpos[0], d.qpos[1], 0);
    const delta = base.clone().sub(prevBase); prevBase.copy(base);
    camera.position.add(delta); controls.target.add(delta);
    controls.target.z += (d.qpos[2] - 0.08 - controls.target.z) * 0.05;
    sun.position.set(base.x + 2, base.y - 1.5, 4); sun.target.position.copy(base);
    controls.update();
    syncGeoms(false);
    renderer.render(scene, camera);

    const speed = Math.hypot(d.qvel[0], d.qvel[1]);
    hud.v.textContent = speed.toFixed(2);
    hud.r.textContent = (rp[0] * 180 / Math.PI).toFixed(1);
    hud.p.textContent = (rp[1] * 180 / Math.PI).toFixed(1);
    traceAcc += elapsed;
    if (traceAcc > 1 / 30) {
      traceAcc = 0;
      trace.push([rp[0] * 180 / Math.PI, rp[1] * 180 / Math.PI]); if (trace.length > 300) trace.shift();
      if (test && ref) speedTrace.push([ref[0], speed]);
      drawTrace();
    }
  }
  onReady();
  requestAnimationFrame(frame);
}
