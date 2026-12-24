const $ = id => document.getElementById(id), canvas = $('stage'), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const W = 192, H = 96, N = W * H, FINE = 384, LEFT = 22, RIGHT = 108, TOP = 19, BOTTOM = 77; // squares; people may build between the last four
const gl = canvas.getContext('webgl2', {antialias: false, powerPreference: 'high-performance'}); if (!gl) $('hint').textContent = 'This page needs WebGL 2.'; gl.getExtension('EXT_color_buffer_float'); gl.getExtension('OES_texture_float_linear');

// ---- shaders ----
const COMMON = `#version 300 es
precision highp float; precision highp sampler2D;
vec3 ramp(float s) { // from still air to fast air
  vec3 a = vec3(.10, .03, .34), b = vec3(.02, .20, .95), c = vec3(.05, .72, 1.), d = vec3(.72, 1., .93), e = vec3(1., .48, .10);
  return s < .45 ? mix(a, b, s / .45) : s < .95 ? mix(b, c, (s - .45) / .5) : s < 1.25 ? mix(c, d, (s - .95) / .3) : mix(d, e, min(1., (s - 1.25) / .4));
}`;
const program = (vertex, fragment) => {
  const p = gl.createProgram(); for (const [type, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) { const s = gl.createShader(type); gl.shaderSource(s, COMMON + text); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); gl.attachShader(p, s); }
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); const at = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; at[n] = gl.getUniformLocation(p, n); } return {p, at};
};
const FULL = `out vec2 uv; void main() { uv = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.; gl_Position = vec4(uv * 2. - 1., 0., 1.); }`;
const streak = program(`layout(location = 0) in vec3 a; uniform vec2 size; out float s; void main() { s = a.z; gl_Position = vec4(a.x / 96. - 1., 1. - a.y / 48., 0., 1.); gl_PointSize = size.x / 1400.; }`, `in float s; uniform float power; out vec4 o; void main() { o = vec4(ramp(s) * power * (.25 + .8 * smoothstep(.1, 1.3, s)), 1.); }`);
const fade = program(FULL, `uniform float keep; out vec4 o; void main() { o = vec4(0., 0., 0., 1. - keep); }`);
const scene = program(FULL, `in vec2 uv; uniform sampler2D trails, air, shape, before, locks; uniform float time, ghost, busy; uniform vec2 size; out vec4 o;
vec4 soft(sampler2D t, vec2 p) { // a smooth surface through the squares of the grid
  vec2 g = p * vec2(192., 96.) - .5, i = floor(g), f = g - i, a = (1. - f) * (1. - f) * (1. - f) / 6., b = (4. - 6. * f * f + 3. * f * f * f) / 6., c = (1. + 3. * f + 3. * f * f - 3. * f * f * f) / 6., d = f * f * f / 6., s = a + b, t2 = c + d;
  vec2 u = (i - .5 + b / s) / vec2(192., 96.), v = (i + 1.5 + d / t2) / vec2(192., 96.); return s.y * (s.x * texture(t, vec2(u.x, u.y)) + t2.x * texture(t, vec2(v.x, u.y))) + t2.y * (s.x * texture(t, vec2(u.x, v.y)) + t2.x * texture(t, vec2(v.x, v.y)));
}
void main() {
  vec2 p = vec2(uv.x, 1. - uv.y), e = vec2(1. / 192., 1. / 96.); vec3 c = texture(trails, uv).rgb;
  vec2 l = soft(air, p - vec2(e.x, 0.)).xy, r = soft(air, p + vec2(e.x, 0.)).xy, u = soft(air, p - vec2(0., e.y)).xy, d = soft(air, p + vec2(0., e.y)).xy; float whirl = (r.y - l.y) - (d.x - u.x), speed = length(soft(air, p).xy);
  c += ramp(speed) * .030 + (whirl > 0. ? vec3(1., .22, .10) : vec3(.10, .32, 1.)) * min(.34, abs(whirl) * .20);
  float s = soft(shape, p).r, dot1 = fwidth(s); vec2 n = vec2(soft(shape, p + vec2(e.x * .7, 0.)).r - soft(shape, p - vec2(e.x * .7, 0.)).r, soft(shape, p + vec2(0., e.y * .7)).r - soft(shape, p - vec2(0., e.y * .7)).r); n /= max(length(n), 1e-3);
  float body = smoothstep(dot1, -dot1, s), deep = clamp(-s / 5., 0., 1.), lift = sqrt(1. - (1. - deep) * (1. - deep)); vec3 normal = normalize(vec3(n * (1. - deep) , .35 + lift));
  float push = soft(air, p + n * e * 1.6).z; vec3 light = normalize(vec3(-.5, -.75, .75)); float shine = pow(max(0., dot(reflect(-light, normal), vec3(0., 0., 1.))), 24.);
  vec3 skin = vec3(.030, .038, .050) + vec3(.10, .12, .15) * max(0., dot(normal, light)) + shine * .35; skin += (push > 0. ? vec3(1., .16, .05) : vec3(.06, .35, 1.)) * min(1.3, abs(push) * .9) * exp(s * .55) * 1.1;
  float gold = soft(locks, p).r; vec2 q = gl_FragCoord.xy; skin = mix(skin, vec3(.95, .66, .14) * (.32 + .5 * step(.5, fract((q.x + q.y) / 14.))), smoothstep(.45, .55, gold) * .8);
  c = mix(c, skin, body); c += vec3(.75, .95, 1.) * smoothstep(dot1 * 2.4, 0., abs(s)) * .55;
  float old = soft(before, p).r; c += vec3(1., .85, .6) * smoothstep(fwidth(old) * 1.4, 0., abs(old)) * ghost * step(.35, fract((q.x - q.y) / 16.)) * .6;
  vec2 g = p * vec2(192., 96.), lo = vec2(22., 19.), hi = vec2(108., 77.), near = min(abs(g - lo), abs(g - hi)); bool in1 = all(greaterThan(g, lo - .3)) && all(lessThan(g, hi + .3)); vec2 corner = min(abs(g - lo), abs(hi - g));
  if (in1 && min(near.x, near.y) < .14 && max(corner.x, corner.y) < 5.) c += vec3(.35, .55, .7) * .5;
  float beam = fract(time * .55) * 100. + 15.; c += vec3(.2, 1., .85) * busy * exp(-abs(g.x - beam) * 1.3) * .22 * (in1 ? 1. : 0.);
  o = vec4(c, 1.);
}`);
const blur = program(FULL, `in vec2 uv; uniform sampler2D image; uniform vec2 way; uniform float least; out vec4 o; void main() { vec3 c = vec3(0.); float all = 0.; for (int i = -6; i <= 6; i++) { float w = exp(-float(i * i) / 14.); c += w * max(texture(image, uv + way * float(i)).rgb - least, 0.); all += w; } o = vec4(c / all, 1.); }`);
const finish = program(FULL, `in vec2 uv; uniform sampler2D image, glow; out vec4 o; void main() { vec3 c = texture(image, uv).rgb + texture(glow, uv).rgb * .75; vec2 v = uv - .5; c *= 1. - dot(v, v) * .55; c = 1. - exp(-c * 1.5); o = vec4(pow(c, vec3(1. / 1.9)) + (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - .5) / 255., 1.); }`);

const texture = (w, h, inside, format, type, data = null, t = gl.createTexture()) => { gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, inside, w, h, 0, format, type, data); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR); for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE); return t; };
const target = (w, h) => { const t = texture(w, h, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT), f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); return {t, f, w, h}; };
let trails, light, small = [], wide = 0, high = 0; const drop = o => { gl.deleteTexture(o.t); gl.deleteFramebuffer(o.f); };
const resize = () => { const k = Math.min(devicePixelRatio, 2), w = Math.round(canvas.clientWidth * k), h = Math.round(w / 2); if (w === wide || !w) return; if (trails) [trails, light, ...small].forEach(drop); wide = canvas.width = w; high = canvas.height = h; trails = target(w, h); light = target(w, h); small = [4, 4].map(d => target(Math.ceil(w / d), Math.ceil(h / d))); };

// ---- what is in the tunnel ----
const air = new Float32Array(3 * N), airGoal = new Float32Array(3 * N), packed = new Float32Array(4 * N), shape = new Float32Array(N).fill(50), shapeGoal = new Float32Array(N).fill(50); for (let i = 0; i < N; i++) air[i] = airGoal[i] = 1;
const guessAir = new Float32Array(3 * N); let haveReal = false, start = null, startDrag = 0, sculpting = false, checking = 0, view = 2, showReal = false, quiet = 0, ghost = 0;
const airTexture = texture(W, H, gl.RGBA32F, gl.RGBA, gl.FLOAT, packed), shapeTexture = texture(W, H, gl.R32F, gl.RED, gl.FLOAT, shape), beforeTexture = texture(W, H, gl.R32F, gl.RED, gl.FLOAT, shape), lockTexture = texture(W, H, gl.R32F, gl.RED, gl.FLOAT, new Float32Array(N));
const mask = () => { const c = new OffscreenCanvas(FINE, FINE / 2), p = c.getContext('2d', {willReadFrequently: true}); p.lineCap = p.lineJoin = 'round'; return p; }, walls = mask(), locks = mask();

// ---- dust in the wind ----
const COUNT = 15000, px = new Float32Array(COUNT), py = new Float32Array(COUNT), age = new Float32Array(COUNT), segments = new Float32Array(COUNT * 6), vao = gl.createVertexArray(), buffer = gl.createBuffer(), nothing = gl.createVertexArray();
gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, segments.byteLength, gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
const born = (i, anywhere) => { px[i] = anywhere ? Math.random() * W : Math.random() * 2; py[i] = Math.random() * H; age[i] = Math.random() * 260; }; for (let i = 0; i < COUNT; i++) born(i, true);
const fly = dt => {
  const step = 34 * dt;
  for (let i = 0; i < COUNT; i++) {
    let x = px[i], y = py[i]; const gx = Math.min(W - 1.001, Math.max(0, x - .5)), gy = Math.min(H - 1.001, Math.max(0, y - .5)), k = (gy | 0) * W + (gx | 0), a = gx % 1, b = gy % 1, w0 = (1 - a) * (1 - b), w1 = a * (1 - b), w2 = (1 - a) * b, w3 = a * b;
    const u = air[k] * w0 + air[k + 1] * w1 + air[k + W] * w2 + air[k + W + 1] * w3, v = air[N + k] * w0 + air[N + k + 1] * w1 + air[N + k + W] * w2 + air[N + k + W + 1] * w3, d = shape[k] * w0 + shape[k + 1] * w1 + shape[k + W] * w2 + shape[k + W + 1] * w3, s = Math.hypot(u, v), o = i * 6;
    segments[o] = x; segments[o + 1] = y; x += u * step; y += v * step; segments[o + 3] = x; segments[o + 4] = y; segments[o + 2] = segments[o + 5] = s; px[i] = x; py[i] = y;
    if (x > W || x < -1 || y < 0 || y > H || d < .2 || (age[i] += 1) > 300) { segments[o + 3] = segments[o]; segments[o + 4] = segments[o + 1]; segments[o + 2] = segments[o + 5] = 0; born(i, d < .2 || age[i] > 300 || Math.random() < .25); }
  }
};

// ---- one picture ----
const image = (q, name, slot, t) => { gl.activeTexture(gl.TEXTURE0 + slot); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(q.at[name], slot); }, into = o => { gl.bindFramebuffer(gl.FRAMEBUFFER, o?.f ?? null); gl.viewport(0, 0, o?.w ?? wide, o?.h ?? high); }, all = () => { gl.bindVertexArray(nothing); gl.drawArrays(gl.TRIANGLES, 0, 3); };
let before = 0, clock = 0;
const frame = ms => {
  const dt = Math.min(.04, (ms - before) / 1000); before = ms; clock += dt; resize();
  const real = view === 1 || view === 2 && !sculpting && haveReal && ms - quiet > 900; if (real !== showReal) { showReal = real; $('mode').className = real ? 'real' : ''; } $('mode').textContent = showReal ? 'Real air, 40 steps of physics for each picture' : 'What the network expects, averaged over time';
  if (!showReal) airGoal.set(guessAir); const k = 1 - Math.exp(-dt * (showReal ? 26 : 13)), q = 1 - Math.exp(-dt * 22); for (let i = 0; i < 3 * N; i++) air[i] += (airGoal[i] - air[i]) * k; for (let i = 0; i < N; i++) shape[i] += (shapeGoal[i] - shape[i]) * q;
  for (let i = 0; i < N; i++) { packed[4 * i] = air[i]; packed[4 * i + 1] = air[N + i]; packed[4 * i + 2] = air[2 * N + i]; } gl.activeTexture(gl.TEXTURE0); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.bindTexture(gl.TEXTURE_2D, airTexture); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, W, H, gl.RGBA, gl.FLOAT, packed); gl.bindTexture(gl.TEXTURE_2D, shapeTexture); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, W, H, gl.RED, gl.FLOAT, shape);
  fly(calm ? 0 : dt); into(trails); gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.ZERO, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE); gl.useProgram(fade.p); gl.uniform1f(fade.at.keep, Math.exp(-dt * 3.4)); all();
  gl.blendFunc(gl.ONE, gl.ONE); gl.useProgram(streak.p); gl.uniform2f(streak.at.size, wide, high); gl.uniform1f(streak.at.power, .17); gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferSubData(gl.ARRAY_BUFFER, 0, segments); gl.drawArrays(gl.LINES, 0, COUNT * 2); gl.disable(gl.BLEND);
  ghost += ((start ? 1 : 0) - ghost) * .08; into(light); gl.useProgram(scene.p); image(scene, 'trails', 0, trails.t); image(scene, 'air', 1, airTexture); image(scene, 'shape', 2, shapeTexture); image(scene, 'before', 3, beforeTexture); image(scene, 'locks', 4, lockTexture); gl.uniform1f(scene.at.time, clock); gl.uniform1f(scene.at.ghost, ghost); gl.uniform1f(scene.at.busy, sculpting ? 1 : 0); all();
  small.forEach((o, i) => { into(o); gl.useProgram(blur.p); image(blur, 'image', 0, i ? small[0].t : light.t); gl.uniform1f(blur.at.least, i ? 0 : .42); gl.uniform2f(blur.at.way, i ? 0 : 1.3 / o.w, i ? 1.3 / o.h : 0); all(); });
  into(null); gl.useProgram(finish.p); image(finish, 'image', 0, light.t); image(finish, 'glow', 1, small[1].t); all(); needle(); requestAnimationFrame(frame);
};

// ---- the server ----
let socket, number = 0, known = 0, dirty = false, sentAt = 0; const GUESS = 0, AIR = 1, MORPH = 2, MEASURED = 3, BEST = 4;
const bits = pen => { const d = pen.getImageData(0, 0, FINE, FINE / 2).data, b = new Uint8Array(FINE * FINE / 16); for (let i = 0; i < d.length / 4; i++) if (d[4 * i + 3] > 127) b[i >> 3] |= 1 << (i & 7); return b; };
const send = (kind, ...parts) => { if (socket?.readyState !== 1) return false; const m = new Uint8Array(8 + parts.reduce((s, p) => s + p.length, 0)), v = new DataView(m.buffer); v.setInt32(0, ++number, true); v.setInt32(4, kind, true); let at = 8; for (const p of parts) { m.set(p, at); at += p.length; } socket.send(m); return true; };
const changed = () => { dirty = true; haveReal = false; quiet = performance.now(); if (sculpting) end(); start = null; $('saved').textContent = ''; $('chart').hidden = true; $('real').textContent = '–'; hint(''); };
setInterval(() => { if (dirty && (known === number || performance.now() - sentAt > 400) && send(0, bits(walls))) { dirty = false; sentAt = performance.now(); } }, 12);
let shown = 0, wantDrag = 0; const needle = () => { shown += (wantDrag - shown) * .16; $('drag').textContent = shown.toFixed(2); };
const curve = [], dots = [];
const receive = ({data}) => {
  const v = new DataView(data), kind = v.getInt32(0, true), of = v.getInt32(4, true), drag = v.getFloat32(8, true), step = v.getInt32(16, true), more = v.getFloat32(20, true), ms = v.getFloat32(24, true), f = new Int16Array(data, 32);
  if (kind !== AIR) known = Math.max(known, of);
  if (kind === AIR) { checking = more; if (!dirty && of === number) { haveReal = true; if (showReal) { for (let i = 0; i < 2 * N; i++) airGoal[i] = f[i] / 256; for (let i = 2 * N; i < 3 * N; i++) airGoal[i] = guessAir[i]; } } if (more < 1 && !sculpting) $('real').textContent = `${Math.round(more * 100)}%`; return; }
  if (of < number) return;
  if (kind === MEASURED) { $('real').textContent = drag.toFixed(2); if (f.length) { for (let i = 0; i < f.length; i += 2) dots.push([i / 2, f[i] / 256, f[i + 1] / 256]); const saved = 1 - drag / dots[0][2]; wantDrag = drag; $('saved').textContent = saved > .005 ? `${Math.round(saved * 100)}% less, measured` : 'no better: it was good already'; $('label').textContent = 'Drag, measured'; chart(); document.body.dataset.done = saved.toFixed(3); hint(saved > .005 ? 'Same size, less drag. The dashed line is where you began.' : ''); } return; }
  for (let i = 0; i < N; i++) shapeGoal[i] = f[i] / 256; for (let i = 0; i < 3 * N; i++) guessAir[i] = f[N + i] / 256; $('guess').textContent = drag.toFixed(2); $('speed').textContent = `${ms.toFixed(1)} ms for the network's answer`; quiet = performance.now();
  if (kind === GUESS) { wantDrag = more > 20 ? drag : 0; $('label').textContent = 'Drag'; }
  if (kind === MORPH) { wantDrag = drag; curve.push(drag); $('saved').textContent = `${Math.round(100 * (1 - drag / startDrag))}% less, it thinks`; chart(); if (step === 72) { hint('Now the real air checks eight of these shapes'); end(); } }
  if (kind === BEST) { wantDrag = drag; toWalls(); }
};
const connect = () => { socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/tunnel`); socket.binaryType = 'arraybuffer'; socket.onmessage = receive; socket.onopen = () => { known = number; dirty = true; }; socket.onclose = () => { $('server').className = 'server down'; $('server-name').textContent = 'Quarkus has stopped'; end(); setTimeout(connect, 1500); }; };
const toWalls = () => { const d = walls.createImageData(FINE, FINE / 2); for (let y = 0; y < FINE / 2; y++) for (let x = 0; x < FINE; x++) { const gx = Math.min(W - 2, Math.max(0, (x - .5) / 2)), gy = Math.min(H - 2, Math.max(0, (y - .5) / 2)), k = (gy | 0) * W + (gx | 0), a = gx % 1, b = gy % 1; if ((1 - b) * ((1 - a) * shapeGoal[k] + a * shapeGoal[k + 1]) + b * ((1 - a) * shapeGoal[k + W] + a * shapeGoal[k + W + 1]) < 0) d.data[4 * (y * FINE + x) + 3] = 255; } walls.putImageData(d, 0, 0); };
const end = () => { sculpting = false; $('better').className = ''; $('better').textContent = 'Less drag'; };
$('better').onclick = () => { if (sculpting) { send(2); toWalls(); end(); hint(''); return; } if (!wantDrag) { hint('Draw something first'); return; } start = Float32Array.from(shapeGoal); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, beforeTexture); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, W, H, gl.RED, gl.FLOAT, start); startDrag = Number($('guess').textContent); curve.length = dots.length = 0; curve.push(startDrag); if (send(1, bits(walls), bits(locks))) { sculpting = true; dirty = false; delete document.body.dataset.done; $('better').className = 'busy'; $('better').textContent = 'Stop'; $('real').textContent = '–'; hint('Following the slope of the network, back to the shape'); } };
const chart = () => {
  $('chart').hidden = false; const p = $('chart').firstElementChild.getContext('2d'), most = Math.max(...curve, ...dots.map(d => d[2])) * 1.08, X = i => 12 + 576 * i / 72, Y = v => 248 - 232 * v / most; p.clearRect(0, 0, 600, 260); p.strokeStyle = '#223246'; p.lineWidth = 2; p.beginPath(); p.moveTo(12, 248); p.lineTo(588, 248); p.stroke();
  p.strokeStyle = '#35d6ff'; p.lineWidth = 5; p.beginPath(); curve.forEach((v, i) => p.lineTo(X(i), Y(v))); p.stroke(); p.fillStyle = '#ff9b3d'; dots.forEach(([i, , v]) => { p.beginPath(); p.arc(X(Math.min(72, i * 11)), Y(v), 9, 0, 7); p.fill(); });
};

// ---- hands ----
let tool = 'draw', last = null; const place = e => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * FINE, (e.clientY - r.top) / r.height * FINE / 2]; };
const lockPicture = () => { const d = locks.getImageData(0, 0, FINE, FINE / 2).data, t = new Float32Array(N); for (let i = 0; i < N; i++) { const at = 4 * ((i / W | 0) * 2 * FINE + i % W * 2); t[i] = (d[at + 3] + d[at + 7] + d[at + 4 * FINE + 3] + d[at + 4 * FINE + 7]) / 1020; } gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, lockTexture); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, W, H, gl.RED, gl.FLOAT, t); };
const paint = to => { const from = last ?? to; last = to; const line = (p, erase, width) => { p.globalCompositeOperation = erase ? 'destination-out' : 'source-over'; p.lineWidth = width; p.beginPath(); p.moveTo(...from); p.lineTo(to[0] + .01, to[1]); p.stroke(); p.globalCompositeOperation = 'source-over'; }; if (tool === 'lock') { line(locks, false, 13); locks.globalCompositeOperation = 'destination-in'; locks.drawImage(walls.canvas, 0, 0); locks.globalCompositeOperation = 'source-over'; lockPicture(); return; } line(walls, tool === 'erase', tool === 'erase' ? 20 : 15); if (tool === 'erase') { line(locks, true, 20); lockPicture(); } changed(); };
canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); last = null; paint(place(e)); }; canvas.onpointermove = e => { if (last) for (const c of e.getCoalescedEvents?.().length ? e.getCoalescedEvents() : [e]) paint(place(c)); }; canvas.onpointerup = canvas.onpointercancel = () => { last = null; };
const wipe = () => { walls.clearRect(0, 0, FINE, FINE); locks.clearRect(0, 0, FINE, FINE); lockPicture(); };
const SHAPES = { // drawn where people may build, in cells of the real air
  Van: p => { p.beginPath(); p.moveTo(74, 128); p.lineTo(74, 100); p.quadraticCurveTo(76, 95, 82, 94); p.lineTo(92, 74); p.quadraticCurveTo(94, 70, 100, 70); p.lineTo(172, 70); p.quadraticCurveTo(178, 70, 178, 76); p.lineTo(178, 128); p.fill(); for (const x of [96, 156]) { p.beginPath(); p.arc(x, 128, 11, 0, 7); p.fill(); } },
  Brick: p => p.fillRect(104, 66, 40, 60),
  Duck: p => { p.beginPath(); p.ellipse(140, 110, 36, 21, 0, 0, 7); p.fill(); p.beginPath(); p.arc(104, 76, 17, 0, 7); p.fill(); p.beginPath(); p.moveTo(92, 82); p.lineTo(112, 116); p.lineTo(134, 92); p.lineTo(118, 78); p.fill(); p.beginPath(); p.ellipse(84, 81, 11, 5, .1, 0, 7); p.fill(); p.beginPath(); p.moveTo(166, 104); p.lineTo(187, 86); p.lineTo(174, 118); p.fill(); },
  House: p => { p.fillRect(92, 88, 68, 44); p.beginPath(); p.moveTo(80, 90); p.lineTo(126, 52); p.lineTo(172, 90); p.fill(); p.fillRect(146, 54, 10, 26); },
  Letters: p => { p.font = '900 62px system-ui, "Segoe UI", sans-serif'; p.textAlign = 'center'; p.textBaseline = 'middle'; const text = (prompt('Up to four letters', 'JVM') ?? '').slice(0, 4); p.save(); p.translate(130, 98); const w = p.measureText(text).width; if (w > 150) p.scale(150 / w, 1); p.fillText(text, 0, 0); p.restore(); },
};
const put = name => { wipe(); SHAPES[name](walls); changed(); };
$('shapes').append(...Object.keys(SHAPES).map(name => { const b = document.createElement('button'); b.textContent = name; b.onclick = () => put(name); return b; })); $('clear').onclick = () => { wipe(); changed(); };
document.querySelectorAll('[data-tool]').forEach(b => { b.onclick = () => { tool = b.dataset.tool; document.querySelectorAll('[data-tool]').forEach(o => { o.ariaPressed = String(o === b); }); if (tool === 'lock') hint('Paint over what may not change: a cabin, a wheel, a handle'); }; });
document.querySelectorAll('[data-look]').forEach(b => { b.onclick = () => { view = Number(b.dataset.look); document.querySelectorAll('[data-look]').forEach(o => { o.ariaPressed = String(o === b); }); }; });
const hint = text => { if (text) $('hint').textContent = text; $('hint').style.opacity = text ? 1 : 0; };

// ---- code, server ----
const escape = s => s.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
const highlight = s => escape(s).replace(/(\/\*[\s\S]*?\*\/|\/\/.*)|(@\w+)|\b(\d[\d_.]*f?)\b|\b(static|final|void|int|float|double|boolean|String|var|return|if|else|for|new|private|public|record|this|true|false|null|extends|super|class)\b/g, (x, c, a, n, k) => c ? `<span class="c">${c}</span>` : a ? `<span class="a">${a}</span>` : n ? `<span class="n">${n}</span>` : `<span class="k">${k}</span>`);
let code; const select = tab => { document.querySelectorAll('[data-tab]').forEach(b => { b.ariaSelected = String(b.dataset.tab === tab); }); $('code').innerHTML = highlight(code[tab]); $('code').scrollTop = 0; }; document.querySelectorAll('[data-tab]').forEach(b => { b.onclick = () => select(b.dataset.tab); });
$('show').onclick = async () => { const opening = $('panel').hidden; if (opening) { code = await (await fetch('/api/code')).json(); select('sculptor'); } $('panel').hidden = !opening; $('show').ariaPressed = String(opening); $('show').textContent = opening ? 'Hide the code' : 'Show the code'; };
let ready = false; const poll = async () => {
  try {
    const [s, q] = await Promise.all(['server', 'status'].map(async p => (await fetch(`/api/${p}`)).json())); $('server').className = 'server'; $('server-name').textContent = `Quarkus ${s.version ?? ''} is running`; $('server-facts').textContent = q.problem ? `The wind did not start: ${q.problem}` : `Java ${s.java}, page up in ${(s.startMillis / 1000).toFixed(2)} s${s.aotCache ? ' with a Leyden cache' : ''}${q.ready ? `, network and wind on the ${q.device} after ${(s.gpuMillis / 1000).toFixed(1)} s` : ''}`;
    if (q.ready && !ready) { ready = true; hint('Draw in the wind, or press Less drag'); document.body.dataset.ready = '1'; } setTimeout(poll, ready ? 5000 : 300);
  } catch { ready = false; $('server').className = 'server down'; setTimeout(poll, 1000); }
};
connect(); put('Van'); hint('Starting the wind'); requestAnimationFrame(frame); poll(); window.wind = {put, walls, locks, changed};
