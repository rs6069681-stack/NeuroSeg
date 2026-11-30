// Procedural 3D brain for the NeuroSeg landing page.
// Two hemispheres (shaped ellipsoids with a flat medial face) whose surface is
// indented along meandering noise "sulci", plus a striped cerebellum and a
// brainstem. Pure geometry: no external model files are needed.
import * as THREE from 'three';

// --- 3D simplex noise (after Stefan Gustavson, public domain) ---------------
const GRAD = [[1,1,0],[-1,1,0],[1,-1,0],[-1,-1,0],[1,0,1],[-1,0,1],[1,0,-1],[-1,0,-1],[0,1,1],[0,-1,1],[0,1,-1],[0,-1,-1]];
export function makeNoise(seed = 7) {
  const p = new Uint8Array(256);
  for (let i = 0; i < 256; i++) p[i] = i;
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  for (let i = 255; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); const t = p[i]; p[i] = p[j]; p[j] = t; }
  const perm = new Uint8Array(512), pm = new Uint8Array(512);
  for (let i = 0; i < 512; i++) { perm[i] = p[i & 255]; pm[i] = perm[i] % 12; }
  const F3 = 1 / 3, G3 = 1 / 6;
  const dot = (g, x, y, z) => g[0] * x + g[1] * y + g[2] * z;
  return (x, y, z) => {
    const s0 = (x + y + z) * F3;
    const i = Math.floor(x + s0), j = Math.floor(y + s0), k = Math.floor(z + s0);
    const t = (i + j + k) * G3;
    const x0 = x - (i - t), y0 = y - (j - t), z0 = z - (k - t);
    let i1, j1, k1, i2, j2, k2;
    if (x0 >= y0) {
      if (y0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
      else if (x0 >= z0) { i1 = 1; j1 = 0; k1 = 0; i2 = 1; j2 = 0; k2 = 1; }
      else { i1 = 0; j1 = 0; k1 = 1; i2 = 1; j2 = 0; k2 = 1; }
    } else {
      if (y0 < z0) { i1 = 0; j1 = 0; k1 = 1; i2 = 0; j2 = 1; k2 = 1; }
      else if (x0 < z0) { i1 = 0; j1 = 1; k1 = 0; i2 = 0; j2 = 1; k2 = 1; }
      else { i1 = 0; j1 = 1; k1 = 0; i2 = 1; j2 = 1; k2 = 0; }
    }
    const x1 = x0 - i1 + G3, y1 = y0 - j1 + G3, z1 = z0 - k1 + G3;
    const x2 = x0 - i2 + 2 * G3, y2 = y0 - j2 + 2 * G3, z2 = z0 - k2 + 2 * G3;
    const x3 = x0 - 1 + 3 * G3, y3 = y0 - 1 + 3 * G3, z3 = z0 - 1 + 3 * G3;
    const ii = i & 255, jj = j & 255, kk = k & 255;
    let n = 0, tt;
    tt = 0.6 - x0 * x0 - y0 * y0 - z0 * z0; if (tt > 0) { tt *= tt; n += tt * tt * dot(GRAD[pm[ii + perm[jj + perm[kk]]]], x0, y0, z0); }
    tt = 0.6 - x1 * x1 - y1 * y1 - z1 * z1; if (tt > 0) { tt *= tt; n += tt * tt * dot(GRAD[pm[ii + i1 + perm[jj + j1 + perm[kk + k1]]]], x1, y1, z1); }
    tt = 0.6 - x2 * x2 - y2 * y2 - z2 * z2; if (tt > 0) { tt *= tt; n += tt * tt * dot(GRAD[pm[ii + i2 + perm[jj + j2 + perm[kk + k2]]]], x2, y2, z2); }
    tt = 0.6 - x3 * x3 - y3 * y3 - z3 * z3; if (tt > 0) { tt *= tt; n += tt * tt * dot(GRAD[pm[ii + 1 + perm[jj + 1 + perm[kk + 1]]]], x3, y3, z3); }
    return 32 * n;
  };
}

const smooth = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
const DEEP = new THREE.Color('#686c70');
const MID = new THREE.Color('#c4c6c7');
const RIDGE = new THREE.Color('#f6f4f0');

function colorFor(f, out) {
  // f: 0 in the depth of a sulcus, 1 on top of a gyrus.
  if (f < 0.5) out.copy(DEEP).lerp(MID, Math.pow(f / 0.5, 0.7));
  else out.copy(MID).lerp(RIDGE, (f - 0.5) / 0.5 * 0.7);
  return out;
}

// One cerebral hemisphere. side = +1 (right) or -1 (left).
export function hemisphere(side, detail, noise, warp) {
  const geo = new THREE.SphereGeometry(1, detail, Math.round(detail * 0.75));
  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  const v = new THREE.Vector3(), n = new THREE.Vector3(), c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    // Shape: long front-to-back (z), flat towards the midline, flatter underneath.
    let lx = v.x * 0.6;
    if (side * lx < 0) lx *= 0.3; // medial face
    let y = v.y * 0.68 * (1 + 0.1 * v.z);
    const temporal = smooth(-0.3, -0.05, v.z) * (1 - smooth(0.4, 0.68, v.z));
    if (y < -0.25) y = -0.25 + (y + 0.25) * (0.55 + 0.3 * temporal); // temporal lobe hangs lower
    const z = v.z * 0.98 * (1 - 0.08 * smooth(0.0, 0.3, -v.y) * smooth(0.0, 0.3, -v.z));
    const x = side * 0.2 + lx;

    // Folding: narrow, meandering valleys (sulci) along the zero lines of
    // domain-warped noise, with rounded ridges (gyri) between them.
    const sx = x * 4.3, sy = y * 4.3, sz = z * 4.3;
    const wx = warp(sx * 0.45, sy * 0.45, sz * 0.45) * 0.95;
    const wy = warp(sx * 0.45 + 17, sy * 0.45, sz * 0.45) * 0.95;
    const nv = noise(sx + wx, sy + wy, sz - wx * 0.6) + noise(sx * 2.2 + 31, sy * 2.2, sz * 2.2) * 0.18;
    const a = Math.abs(nv);
    const f = smooth(0.0, 0.075, a);
    const round = smooth(0.075, 0.42, a);
    // Lateral (Sylvian) fissure on the outer face of the hemisphere.
    const outer = side * lx > 0.22 ? 1 : 0;
    const syl = outer * (1 - smooth(0.0, 0.035, Math.abs(y - (-0.12 + 0.3 * z)))) * smooth(-0.55, -0.2, z) * (1 - smooth(0.5, 0.72, z));
    const depth = (1 - f) * 0.05 + syl * 0.075 - round * 0.012;
    n.set(x - side * 0.2, y, z).normalize();
    pos.setXYZ(i, x - n.x * depth, y - n.y * depth, z - n.z * depth);
    colorFor(Math.max(0, Math.min(1, f * (0.55 + 0.45 * round)) - syl), c);
    colors[i * 3] = c.r; colors[i * 3 + 1] = c.g; colors[i * 3 + 2] = c.b;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return geo;
}

export function cerebellum(detail, noise) {
  const geo = new THREE.SphereGeometry(1, detail, Math.round(detail * 0.7));
  const pos = geo.attributes.position;
  const colors = new Float32Array(pos.count * 3);
  const v = new THREE.Vector3(), c = new THREE.Color();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    const x = v.x * 0.5, y = v.y * 0.26, z = v.z * 0.3;
    const stripe = 0.5 + 0.5 * Math.sin(y * 95 + noise(x * 4, y * 4, z * 4) * 2.2);
    const d = (1 - smooth(0.15, 0.6, stripe)) * 0.018;
    const len = Math.hypot(x, y, z) || 1;
    pos.setXYZ(i, x - (x / len) * d, y - (y / len) * d, z - (z / len) * d);
    colorFor(smooth(0.1, 0.7, stripe) * 0.85, c);
    colors[i * 3] = c.r; colors[i * 3 + 1] = c.g; colors[i * 3 + 2] = c.b;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return geo;
}

export function brainstem(detail) {
  const geo = new THREE.CylinderGeometry(0.11, 0.075, 0.55, Math.max(16, detail / 4), 8);
  const colors = new Float32Array(geo.attributes.position.count * 3);
  const c = new THREE.Color().copy(MID).lerp(DEEP, 0.3);
  for (let i = 0; i < colors.length; i += 3) { colors[i] = c.r; colors[i + 1] = c.g; colors[i + 2] = c.b; }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return geo;
}

// Shared brain material: vertex colours, soft pearl fresnel rim and a moving scan band.
export function brainMaterial(uniforms) {
  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.4, metalness: 0.16, transparent: true });
  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vObjPos;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvObjPos = (modelMatrix * vec4(transformed, 1.0)).xyz;');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform float uGlow;\nuniform float uScanY;\nuniform float uScan;\nvarying vec3 vObjPos;')
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        float fres = pow(1.0 - abs(dot(normal, normalize(vViewPosition))), 3.0);
        totalEmissiveRadiance += vec3(0.96, 0.88, 0.82) * fres * uGlow;
        float band = smoothstep(0.09, 0.0, abs(vObjPos.y - uScanY));
        totalEmissiveRadiance += vec3(0.47, 0.60, 0.68) * band * uScan;`);
  };
  return mat;
}
