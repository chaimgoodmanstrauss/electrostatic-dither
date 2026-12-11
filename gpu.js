// gpu.js — the electrostatic particles (Schmaltz et al. 2010) on WebGPU. Same steps as the CPU version in index.html,
// all on the GPU, nothing read back:
//   Lucas–Kanade optical flow (half resolution) -> target field T = blur(rho * darkness), one per layer
//   -> advect particles by the flow, count them per 8×8 block and layer -> deaths, then births, per block and layer
//   -> free-slot bookkeeping (a new dot grows in and a retired one shrinks away over ~8 frames, so dots come and go smoothly)
//   -> 2 × [density of particles per layer, blurred, minus T = phi; 4×4-cell buckets; force = -grad phi + short-range repulsion; move]
//   -> draw every live particle as a round dot in its layer's ink (instanced quads, count from an indirect buffer).
// Layers (halftone, colour): NL particle families on one grid, each with its own darkness and ink, in one system: every dot
// carries its layer (oKind). Each dot is pulled by its own layer's phi. Repulsion: apart (tog = 0) only within a layer, so the
// layers lie over each other independently; together (tog = 1) every dot pushes every other, whatever its layer, and the
// reach comes from all the layers' targets added up. Drawn 'mul' (translucent ink multiplied onto what is under it) or 'over'.
// Memory: F = every float field at offsets; A = atomics (block counts, who-dies, density counts, bucket counts, counters);
//         B = buckets, free list, state per slot (0 free, 1 live, 2 shrinking away), layer per slot; F also holds each dot's
//         size (life 0..1); POS/POS2 = positions (ping, pong); ARGS = indirect dispatch + draw counts.
// makeGpuEngine(canvas, rho) -> null (no WebGPU) or
//   { resize(W, H, layers = [{ ink:[r,g,b] 0..1, a: opacity, blend:'mul'|'over' }] (≤ 4), together),
//     step(Ls, prevL) -> false if still busy, setDot(k), draw(), busy, lost }

const DITHER_WGSL = /* wgsl */`
struct U { W:u32, H:u32, MW:u32, MH:u32, nbx:u32, nby:u32, gx:u32, gy:u32, cap:u32, K:u32, frame:u32, hasFlow:u32,
  rho:f32, oL:u32, oPrev:u32, oH:u32, oP6:u32, oUV:u32, oTs:u32, oT:u32, oDf:u32, oPhi:u32,
  oCnt:u32, oWho:u32, oDens:u32, oBc:u32, oCtr:u32, oBk:u32, oFree:u32, oAlive:u32, oLife:u32,
  oKind:u32, NL:u32, tog:u32, oTt:u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read_write> F: array<f32>;
@group(0) @binding(2) var<storage, read_write> A: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> B: array<u32>;
@group(0) @binding(4) var<storage, read_write> POS: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> POS2: array<vec2f>;
@group(0) @binding(6) var<storage, read_write> ARGS: array<u32>;
struct BP { W:u32, H:u32, r:i32, dir:u32, sigma:f32, layers:u32, src:u32, dst:u32 }
@group(1) @binding(0) var<uniform> bp: BP;

fn pcg(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn rnd(a: u32, b: u32) -> f32 { return f32(pcg(a ^ pcg(b + 0x9e3779b9u)) >> 8u) / 16777216.0; }
fn nn() -> u32 { return u.W * u.H; }
fn Dat(k: u32, i: u32) -> f32 { return 1.0 - F[u.oL + k * nn() + i]; }   // layer k's darkness
fn bil(o: u32, W: u32, H: u32, x0: f32, y0: f32) -> f32 {
  let x = clamp(x0, 0.0, f32(W) - 1.001); let y = clamp(y0, 0.0, f32(H) - 1.001);
  let i = u32(x); let j = u32(y); let fx = x - f32(i); let fy = y - f32(j); let p = o + j * W + i;
  return (F[p] * (1.0 - fx) + F[p + 1u] * fx) * (1.0 - fy) + (F[p + W] * (1.0 - fx) + F[p + W + 1u] * fx) * fy;
}
const LSTEP = 0.125;                         // a dot grows in / shrinks away over 8 frames
const NBIRTH = 3u;                           // at most this many new dots per 8×8 block per frame
const POLY = 0.15;                           // each dot's own fixed reach, ±15%: stops hexagonal packing (lines); see index.html
fn reach(p: u32) -> f32 { return 1.0 + POLY * (2.0 * rnd(p, 0x5eedu) - 1.0); }
fn hw() -> u32 { return min(atomicLoad(&A[u.oCtr]), u.cap); }

// separable gaussian, clamped edges; layers are stacked W*H apart
@compute @workgroup_size(64) fn blur(@builtin(global_invocation_id) g: vec3u) {
  let n = bp.W * bp.H; let t = g.x; if (t >= n * bp.layers) { return; }
  let l = t / n; let i = t % n; let x = i32(i % bp.W); let y = i32(i / bp.W);
  var a = 0.0; var s = 0.0;
  for (var k = -bp.r; k <= bp.r; k++) {
    let w = exp(-f32(k * k) / (2.0 * bp.sigma * bp.sigma)); s += w;
    var xx = x; var yy = y;
    if (bp.dir == 0u) { xx = clamp(x + k, 0, i32(bp.W) - 1); } else { yy = clamp(y + k, 0, i32(bp.H) - 1); }
    a += w * F[bp.src + l * n + u32(yy) * bp.W + u32(xx)];
  }
  F[bp.dst + l * n + i] = a / s;
}

// ---- optical flow (of layer 0's lightness) ----
@compute @workgroup_size(64) fn down(@builtin(global_invocation_id) g: vec3u) {
  let m = u.MW * u.MH; let q = g.x; if (q >= m) { return; }
  let x = q % u.MW; let y = q / u.MW; let p = 2u * y * u.W + 2u * x;
  F[u.oH + q]     = (F[u.oPrev + p] + F[u.oPrev + p + 1u] + F[u.oPrev + p + u.W] + F[u.oPrev + p + u.W + 1u]) / 4.0;
  F[u.oH + m + q] = (F[u.oL + p] + F[u.oL + p + 1u] + F[u.oL + p + u.W] + F[u.oL + p + u.W + 1u]) / 4.0;
}
@compute @workgroup_size(64) fn prods(@builtin(global_invocation_id) g: vec3u) {
  let m = u.MW * u.MH; let q = g.x; if (q >= m) { return; }
  let x = q % u.MW; let y = q / u.MW;
  let xm = select(q - 1u, q, x == 0u); let xp = select(q + 1u, q, x + 1u >= u.MW);
  let ym = select(q - u.MW, q, y == 0u); let yp = select(q + u.MW, q, y + 1u >= u.MH);
  let h0 = u.oH; let h1 = u.oH + m;
  let ix = (F[h0 + xp] + F[h1 + xp] - F[h0 + xm] - F[h1 + xm]) / 4.0;
  let iy = (F[h0 + yp] + F[h1 + yp] - F[h0 + ym] - F[h1 + ym]) / 4.0;
  let it = F[h1 + q] - F[h0 + q];
  F[u.oP6 + q] = ix * ix; F[u.oP6 + m + q] = ix * iy; F[u.oP6 + 2u * m + q] = iy * iy;
  F[u.oP6 + 3u * m + q] = ix * it; F[u.oP6 + 4u * m + q] = iy * it; F[u.oP6 + 5u * m + q] = it * it;
}
@compute @workgroup_size(64) fn solve(@builtin(global_invocation_id) g: vec3u) {
  let m = u.MW * u.MH; let q = g.x; if (q >= m) { return; }
  let lam = 5e-5;
  let a11 = F[u.oP6 + q] + lam; let a12 = F[u.oP6 + m + q]; let a22 = F[u.oP6 + 2u * m + q] + lam;
  let b1 = F[u.oP6 + 3u * m + q]; let b2 = F[u.oP6 + 4u * m + q]; let e = F[u.oP6 + 5u * m + q];
  let det = a11 * a22 - a12 * a12;
  var f = vec2f(-(a22 * b1 - a12 * b2) / det, -(a11 * b2 - a12 * b1) / det);
  let mg = length(f); if (mg > 3.0) { f *= 3.0 / mg; }
  f *= e / (e + 3e-4);                       // no motion energy, no flow (camera noise)
  F[u.oUV + q] = f.x; F[u.oUV + m + q] = f.y;
}

// ---- target fields: one per layer, and (together) their sum, which sets the reach ----
@compute @workgroup_size(64) fn ts(@builtin(global_invocation_id) g: vec3u) {
  let t = g.x; if (t >= nn() * u.NL) { return; } F[u.oTs + t] = u.rho * (1.0 - F[u.oL + t]);
}
@compute @workgroup_size(64) fn tsum(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= nn()) { return; } var s = 0.0;
  for (var k = 0u; k < u.NL; k++) { s += F[u.oT + k * nn() + i]; }
  F[u.oTt + i] = s;
}

// ---- particles: advect, count per block and layer, pick one per block and layer that may die ----
@compute @workgroup_size(64) fn advect(@builtin(global_invocation_id) g: vec3u) {
  let p = g.x; if (p >= hw()) { return; }
  let st = B[u.oAlive + p]; if (st == 0u) { return; }
  var life = F[u.oLife + p];
  if (st == 2u) {                            // shrinking away: free the slot when gone
    life -= LSTEP; if (life <= 0.0) { F[u.oLife + p] = 0.0; B[u.oAlive + p] = 0u; let f = atomicAdd(&A[u.oCtr + 1u], 1u); B[u.oFree + f] = p; return; }
  } else { life = min(1.0, life + LSTEP); }
  F[u.oLife + p] = life;
  var q = POS[p];
  if (u.hasFlow == 1u) {
    let m = u.MW * u.MH; let sx = q.x / 2.0 - 0.25; let sy = q.y / 2.0 - 0.25;
    q += 2.0 * vec2f(bil(u.oUV, u.MW, u.MH, sx, sy), bil(u.oUV + m, u.MW, u.MH, sx, sy));
  }
  q = clamp(q, vec2f(0.0), vec2f(f32(u.W) - 0.01, f32(u.H) - 0.01)); POS[p] = q;
  if (st != 1u) { return; }                  // shrinking dots no longer count
  let b = B[u.oKind + p] * u.nbx * u.nby + u32(q.y / 8.0) * u.nbx + u32(q.x / 8.0);
  atomicAdd(&A[u.oCnt + b], 1u);
  atomicMax(&A[u.oWho + b], (((pcg(p ^ (u.frame * 2654435761u)) & 0x7FFu) | 0x800u) << 20u) | p);
}
fn tgt(b: u32) -> f32 {                      // b = layer * blocks + block
  let nb = u.nbx * u.nby; let k = b / nb; let bb = b % nb;
  let bx = (bb % u.nbx) * 8u; let by = (bb / u.nbx) * 8u; var s = 0.0;
  for (var y = by; y < min(by + 8u, u.H); y++) { for (var x = bx; x < min(bx + 8u, u.W); x++) { s += Dat(k, y * u.W + x); } }
  return u.rho * s;
}
@compute @workgroup_size(64) fn deaths(@builtin(global_invocation_id) g: vec3u) {
  let b = g.x; if (b >= u.nbx * u.nby * u.NL) { return; }
  if (tgt(b) - f32(atomicLoad(&A[u.oCnt + b])) < -0.7) {
    let k = atomicLoad(&A[u.oWho + b]);
    if (k != 0u) { B[u.oAlive + (k & 0xFFFFFu)] = 2u; }
  }
}
@compute @workgroup_size(64) fn births(@builtin(global_invocation_id) g: vec3u) {
  let b = g.x; if (b >= u.nbx * u.nby * u.NL) { return; }
  let want = tgt(b) - f32(atomicLoad(&A[u.oCnt + b])); if (want <= 0.7) { return; }
  let nb = u.nbx * u.nby; let k = b / nb; let bb = b % nb;
  let nbirth = min(NBIRTH, u32(want + 0.3)); var made = 0u;
  let bx = f32((bb % u.nbx) * 8u); let by = f32((bb / u.nbx) * 8u);
  for (var t = 0u; t < 16u; t++) {
    let s = b * 64u + t * 3u;                // b includes the layer: each layer has its own random births
    let x = bx + rnd(s, u.frame) * 8.0; let y = by + rnd(s + 1u, u.frame) * 8.0;
    if (x < f32(u.W) && y < f32(u.H) && rnd(s + 2u, u.frame) < Dat(k, u32(y) * u.W + u32(x))) {
      var slot = 0xFFFFFFFFu;
      let j = atomicAdd(&A[u.oCtr + 2u], 1u);
      if (j < atomicLoad(&A[u.oCtr + 1u])) { slot = B[u.oFree + j]; }
      else { let h = atomicAdd(&A[u.oCtr], 1u); if (h < u.cap) { slot = h; } else { atomicSub(&A[u.oCtr], 1u); } }
      if (slot != 0xFFFFFFFFu) { POS[slot] = vec2f(x, y); B[u.oAlive + slot] = 1u; B[u.oKind + slot] = k; F[u.oLife + slot] = 0.0; }
      made++; if (made >= nbirth) { return; }
    }
  }
}
// one thread: close up the free list, write the indirect counts for the particle passes and the draw
@compute @workgroup_size(1) fn compact() {
  let fc = atomicLoad(&A[u.oCtr + 1u]); let used = min(atomicLoad(&A[u.oCtr + 2u]), fc); let rem = fc - used;
  for (var i = 0u; i < rem; i++) { B[u.oFree + i] = B[u.oFree + used + i]; }
  atomicStore(&A[u.oCtr + 1u], rem); atomicStore(&A[u.oCtr + 2u], 0u);
  let h = hw();
  ARGS[0] = (h + 63u) / 64u; ARGS[1] = 1u; ARGS[2] = 1u; ARGS[3] = 6u; ARGS[4] = h; ARGS[5] = 0u; ARGS[6] = 0u;
}

// ---- one relaxation step ----
fn bucketLayer(k: u32) -> u32 { return select(k, 0u, u.tog == 1u); }   // together: one set of buckets for all
@compute @workgroup_size(64) fn scatter(@builtin(global_invocation_id) g: vec3u) {
  let p = g.x; if (p >= hw() || B[u.oAlive + p] != 1u) { return; }
  let q = POS[p]; let k = B[u.oKind + p];
  atomicAdd(&A[u.oDens + k * nn() + u32(q.y) * u.W + u32(q.x)], 1u);
  let c = bucketLayer(k) * u.gx * u.gy + u32(q.y / 4.0) * u.gx + u32(q.x / 4.0); let j = atomicAdd(&A[u.oBc + c], 1u);
  if (j < u.K) { B[u.oBk + c * u.K + j] = p; }
}
@compute @workgroup_size(64) fn dens2f(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= nn() * u.NL) { return; } F[u.oDf + i] = f32(atomicLoad(&A[u.oDens + i]));
}
@compute @workgroup_size(64) fn phi(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x; if (i >= nn() * u.NL) { return; } F[u.oPhi + i] = F[u.oDf + i] - F[u.oT + i];
}
@compute @workgroup_size(64) fn forces(@builtin(global_invocation_id) g: vec3u) {
  let p = g.x; if (p >= hw()) { return; }
  var q = POS[p];
  if (B[u.oAlive + p] != 1u) { POS2[p] = q; return; }   // free or shrinking: only the flow moves it
  let k = B[u.oKind + p]; let oP = u.oPhi + k * nn();
  var f = vec2f(-4.0 * (bil(oP, u.W, u.H, q.x + 1.0, q.y) - bil(oP, u.W, u.H, q.x - 1.0, q.y)),
                -4.0 * (bil(oP, u.W, u.H, q.x, q.y + 1.0) - bil(oP, u.W, u.H, q.x, q.y - 1.0)));
  let oT = select(u.oT + k * nn(), u.oTt, u.tog == 1u);
  let R = min(4.0, 1.15 / sqrt(max(bil(oT, u.W, u.H, q.x, q.y), 0.02)));
  let cx = i32(q.x / 4.0); let cy = i32(q.y / 4.0); let sp = reach(p); let c0 = bucketLayer(k) * u.gx * u.gy;
  for (var j = cy - 1; j <= cy + 1; j++) {
    for (var i = cx - 1; i <= cx + 1; i++) {
      if (i < 0 || j < 0 || i >= i32(u.gx) || j >= i32(u.gy)) { continue; }
      let c = c0 + u32(j) * u.gx + u32(i); let nc = min(atomicLoad(&A[u.oBc + c]), u.K);
      for (var e = 0u; e < nc; e++) {
        let o = B[u.oBk + c * u.K + e]; if (o == p) { continue; }
        let dd = q - POS[o]; let d = length(dd);
        let Rq = min(4.0, R * 0.5 * (sp + reach(o))); if (d < Rq && d > 1e-4) { f += 0.35 * (1.0 - d / Rq) / d * dd; }
      }
    }
  }
  let mg = length(f);
  if (mg >= 0.06) { q += f * (select(1.0, 0.4 / mg, mg > 0.4) * (1.0 - 0.06 / mg)); }   // dead zone: settled dots stay put
  POS2[p] = clamp(q, vec2f(0.0), vec2f(f32(u.W) - 0.01, f32(u.H) - 0.01));
}
`;

const DOTS_WGSL = /* wgsl */`
struct RU { W:f32, H:f32, r:f32, oAlive:u32, oLife:u32, oKind:u32, p1:u32, p2:u32, ink:array<vec4f, 4> }
@group(0) @binding(0) var<uniform> ru: RU;
@group(0) @binding(1) var<storage, read> P: array<vec2f>;
@group(0) @binding(2) var<storage, read> Bv: array<u32>;
@group(0) @binding(3) var<storage, read> Fv: array<f32>;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) ink: vec4f }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var corners = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(-1, 1), vec2f(1, -1), vec2f(1, 1));
  let c = corners[vi] * 1.15; var o: VO; o.uv = c; o.ink = ru.ink[min(Bv[ru.oKind + ii], 3u)];
  if (Bv[ru.oAlive + ii] == 0u) { o.pos = vec4f(2.0, 2.0, 0.0, 1.0); return o; }
  let l = Fv[ru.oLife + ii]; let k = sqrt(l * l * (3.0 - 2.0 * l));   // area eases in/out
  let q = P[ii] + c * ru.r * k;
  o.pos = vec4f(q.x / ru.W * 2.0 - 1.0, 1.0 - q.y / ru.H * 2.0, 0.0, 1.0); return o;
}
fn cover(uv: vec2f) -> f32 { let d = length(uv); let aa = fwidth(d); return 1.0 - smoothstep(1.0 - aa, 1.0 + aa, d); }
@fragment fn fsOver(i: VO) -> @location(0) vec4f { return vec4f(i.ink.rgb, cover(i.uv) * i.ink.a); }
@fragment fn fsMul(i: VO) -> @location(0) vec4f { return vec4f(mix(vec3f(1.0), i.ink.rgb, cover(i.uv) * i.ink.a), 1.0); }   // blended as src × dst
`;

async function makeGpuEngine(canvas, RHO) {
  if (!navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter(); if (!adapter) return null;
  const big = Math.min(adapter.limits.maxStorageBufferBindingSize, adapter.limits.maxBufferSize, 1 << 30);
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: big, maxBufferSize: big } });
  const mod = device.createShaderModule({ code: DITHER_WGSL }), rmod = device.createShaderModule({ code: DOTS_WGSL });
  for (const m of [mod, rmod]) { const info = await m.getCompilationInfo(); const errs = info.messages.filter(x => x.type === 'error');
    if (errs.length) { console.error('WGSL:', errs.map(e => `${e.lineNum}:${e.linePos} ${e.message}`).join('\n')); return null; } }
  const ctx = canvas.getContext('webgpu'), format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });

  const C = GPUShaderStage.COMPUTE, st = { type: 'storage' };
  const bgl0 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: 'uniform' } },
    ...[1, 2, 3, 4, 5, 6].map(binding => ({ binding, visibility: C, buffer: st }))] });
  const bgl1 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } }] });
  const mainL = device.createPipelineLayout({ bindGroupLayouts: [bgl0] }), blurL = device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1] });
  const pipe = (entryPoint, layout = mainL) => device.createComputePipeline({ layout, compute: { module: mod, entryPoint } });
  const K = {}; for (const e of ['down', 'prods', 'solve', 'ts', 'tsum', 'advect', 'deaths', 'births', 'compact', 'scatter', 'dens2f', 'phi', 'forces']) K[e] = pipe(e);
  K.blur = pipe('blur', blurL);
  const rbgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
    ...[1, 2, 3].map(binding => ({ binding, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }))] });
  const rpipe = (entryPoint, blend) => device.createRenderPipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [rbgl] }), primitive: { topology: 'triangle-list' },
    vertex: { module: rmod, entryPoint: 'vs' }, fragment: { module: rmod, entryPoint, targets: [{ format, blend }] } });
  const DOTP = {
    over: rpipe('fsOver', { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } }),
    mul: rpipe('fsMul', { color: { srcFactor: 'dst', dstFactor: 'zero', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'zero', operation: 'add' } }) };

  const SB = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  let g = null;   // everything that depends on the grid size and the layers
  const eng = { busy: false, lost: false, frames: 0 };   // frames: steps finished (for measuring)
  device.lost.then(() => { eng.lost = true; });
  let dotR = Math.sqrt(1 / (Math.PI * RHO));

  eng.resize = (W, H, layers = [{ ink: [22 / 255, 24 / 255, 29 / 255], a: 1, blend: 'over' }], together = false) => {
    if (g) for (const b of g.bufs) b.destroy();
    const NL = Math.min(4, layers.length);
    const MW = W >> 1, MH = H >> 1, n = W * H, m = MW * MH, nbx = Math.ceil(W / 8), nby = Math.ceil(H / 8), nb = nbx * nby;
    const gx = Math.ceil(W / 4), gy = Math.ceil(H / 4), nc = gx * gy, KB = 16, cap = Math.min(n * NL, 1 << 20);   // who-dies packs the slot in 20 bits
    let o = 0; const off = k => { const r = o; o += k; return r; };
    const oL = off(n * NL), oPrev = off(n), oH = off(2 * m), oP6 = off(6 * m), oUV = off(2 * m), oTs = off(n * NL), oT = off(n * NL), oTt = off(n),
      oDf = off(n * NL), oPhi = off(n * NL), oBt = off(Math.max(6 * m, n * NL)), oLife = off(cap), nF = o;
    o = 0; const oCnt = off(nb * NL), oWho = off(nb * NL), oDens = off(n * NL), oBc = off(nc * NL), oCtr = off(4), nA = o;
    o = 0; const oBk = off(nc * NL * KB), oFree = off(cap), oAlive = off(cap), oKind = off(cap), nB = o;
    const buf = (size, usage) => device.createBuffer({ size: Math.ceil(size / 16) * 16, usage });
    const Ub = buf(192, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST), Fb = buf(nF * 4, SB), Ab = buf(nA * 4, SB), Bb = buf(nB * 4, SB);
    const Pb = buf(cap * 8, SB), P2b = buf(cap * 8, SB), Gb = buf(32, SB), Ib = buf(32, GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST);   // compact writes Gb; dispatches and the draw read the copy in Ib
    const BPb = buf(8 * 256, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST), RUb = buf(96, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const u = new Uint32Array(48), uf = new Float32Array(u.buffer);
    u.set([W, H, MW, MH, nbx, nby, gx, gy, cap, KB, 0, 0]); uf[12] = RHO;
    u.set([oL, oPrev, oH, oP6, oUV, oTs, oT, oDf, oPhi, oCnt, oWho, oDens, oBc, oCtr, oBk, oFree, oAlive, oLife, oKind, NL, together ? 1 : 0, oTt], 13);
    // blur settings, one per 256-byte slot: [W, H, r, dir, sigma, layers, src, dst]
    const bpa = new ArrayBuffer(8 * 256), bset = (k, w, h, r, dir, sg, layers, src, dst) => {
      const v = new DataView(bpa, k * 256); [w, h, r, dir].forEach((x, i) => v.setUint32(i * 4, x, true)); v.setFloat32(16, sg, true);
      [layers, src, dst].forEach((x, i) => v.setUint32(20 + i * 4, x, true)); };
    bset(0, MW, MH, 2, 0, 1, 2, oH, oBt); bset(1, MW, MH, 2, 1, 1, 2, oBt, oH);
    bset(2, MW, MH, 4, 0, 2.5, 6, oP6, oBt); bset(3, MW, MH, 4, 1, 2.5, 6, oBt, oP6);
    bset(4, W, H, 6, 0, 2.5, NL, oTs, oBt); bset(5, W, H, 6, 1, 2.5, NL, oBt, oT);
    bset(6, W, H, 6, 0, 2.5, NL, oDf, oBt); bset(7, W, H, 6, 1, 2.5, NL, oBt, oDf);
    device.queue.writeBuffer(BPb, 0, bpa);
    const ru = new ArrayBuffer(96), rv = new DataView(ru); rv.setFloat32(0, W, true); rv.setFloat32(4, H, true);
    rv.setFloat32(8, dotR, true); rv.setUint32(12, oAlive, true); rv.setUint32(16, oLife, true); rv.setUint32(20, oKind, true);
    layers.slice(0, 4).forEach((ly, k) => [...ly.ink, ly.a].forEach((x, i) => rv.setFloat32(32 + 16 * k + 4 * i, x, true)));
    device.queue.writeBuffer(RUb, 0, ru);
    const bg0 = device.createBindGroup({ layout: bgl0, entries: [Ub, Fb, Ab, Bb, Pb, P2b, Gb].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const bg1 = device.createBindGroup({ layout: bgl1, entries: [{ binding: 0, resource: { buffer: BPb, size: 32 } }] });
    const rbg = device.createBindGroup({ layout: rbgl, entries: [RUb, Pb, Bb, Fb].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    g = { dots: DOTP[layers[0].blend] || DOTP.over, NL, together, RUb, W, H, n, m, nb, nc, cap, oL, oPrev, oDens, u, Ub, Fb, Ab, Pb, P2b, Gb, Ib, bg0, bg1, rbg, frame: 0,
      bufs: [Ub, Fb, Ab, Bb, Pb, P2b, Gb, Ib, BPb, RUb] };
  };

  const render = enc => {
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), clearValue: { r: 1, g: 1, b: 1, a: 1 }, loadOp: 'clear', storeOp: 'store' }] });
    pass.setPipeline(g.dots); pass.setBindGroup(0, g.rbg); pass.drawIndirect(g.Ib, 12); pass.end();
  };
  // dot radius = the full-coverage radius × k (the density slider makes dots smaller)
  eng.setDot = k => { dotR = Math.sqrt(1 / (Math.PI * RHO)) * k; if (g) device.queue.writeBuffer(g.RUb, 8, new Float32Array([dotR])); };
  eng.draw = () => { if (!g || eng.lost) return; const enc = device.createCommandEncoder(); render(enc); device.queue.submit([enc.finish()]); };

  // Ls[k]: layer k's lightness (1 − its darkness); prevL: layer 0's last one (only for the optical flow), or null
  eng.step = (Ls, prevL) => {
    if (!g || eng.busy || eng.lost) return false;
    const { n, m, nb, nc, cap, NL } = g, flow = prevL ? 1 : 0;
    for (let k = 0; k < NL; k++) device.queue.writeBuffer(g.Fb, (g.oL + k * n) * 4, Ls[k]);
    if (prevL) device.queue.writeBuffer(g.Fb, g.oPrev * 4, prevL);
    g.u[10] = ++g.frame; g.u[11] = flow; device.queue.writeBuffer(g.Ub, 0, g.u);
    const enc = device.createCommandEncoder();
    enc.clearBuffer(g.Ab, 0, nb * NL * 8);                  // block counts + who-dies
    let pass;
    const run = (k, count, blur) => { pass.setPipeline(K[k]); pass.setBindGroup(0, g.bg0); if (blur != null) pass.setBindGroup(1, g.bg1, [blur * 256]);
      pass.dispatchWorkgroups(Math.ceil(count / 64)); };
    const runI = k => { pass.setPipeline(K[k]); pass.setBindGroup(0, g.bg0); pass.dispatchWorkgroupsIndirect(g.Ib, 0); };
    pass = enc.beginComputePass();
    if (flow) { run('down', m); run('blur', 2 * m, 0); run('blur', 2 * m, 1); run('prods', m); run('blur', 6 * m, 2); run('blur', 6 * m, 3); run('solve', m); }
    run('ts', n * NL); run('blur', n * NL, 4); run('blur', n * NL, 5); if (g.together) run('tsum', n);
    runI('advect'); run('deaths', nb * NL); run('births', nb * NL); pass.setPipeline(K.compact); pass.setBindGroup(0, g.bg0); pass.dispatchWorkgroups(1);
    pass.end();
    enc.copyBufferToBuffer(g.Gb, 0, g.Ib, 0, 32);
    for (let it = 0; it < 2; it++) {
      enc.clearBuffer(g.Ab, g.oDens * 4, (n + nc) * NL * 4);   // density counts + bucket counts (adjacent)
      pass = enc.beginComputePass();
      runI('scatter'); run('dens2f', n * NL); run('blur', n * NL, 6); run('blur', n * NL, 7); run('phi', n * NL); runI('forces');
      pass.end();
      enc.copyBufferToBuffer(g.P2b, 0, g.Pb, 0, cap * 8);
    }
    render(enc);
    device.queue.submit([enc.finish()]);
    eng.busy = true; device.queue.onSubmittedWorkDone().then(() => { eng.busy = false; eng.frames++; });
    return true;
  };
  return eng;
}
