// Dibujo en canvas de la grilla WRF 70x35 (fila 0 = sur, columna 0 = oeste; el norte queda arriba).
// Hillshade desde el DEM, colormaps validados (divergente azul-rojo con gris en 0 °C; secuenciales de un solo tono).
import { rampFn, clamp } from "./util.js";

export const ROWS = 70, COLS = 35;

// Temperatura: divergente (azul = helada, rojo = calor) con punto medio gris neutro en 0 °C.
export const T_RAMP = rampFn([[-14, "#0d366b"], [-8, "#1c5cab"], [-4, "#3987e5"], [-1.5, "#9ec5f4"], [0, "#f0efec"], [3, "#f6c7c0"], [9, "#ee8f87"], [16, "#e34948"], [24, "#b02a2a"], [30, "#7a1a1a"]]);
// Humedad: secuencial azul (claro = seco)
export const RH_RAMP = rampFn([[0, "#e8f1fc"], [25, "#b7d3f6"], [50, "#6da7ec"], [75, "#2a78d6"], [90, "#184f95"], [100, "#0d366b"]]);
// Viento: secuencial violeta
export const W_RAMP = rampFn([[0, "#f1effc"], [2, "#d3cdf6"], [4, "#9085e9"], [6, "#6250d6"], [9, "#3a2f94"], [12, "#231c5c"]]);

export const VARS = {
  t: { label: "Temperatura", unit: "°C", ramp: T_RAMP, ticks: [-12, -6, -2, 0, 4, 10, 18, 26], diverging: true },
  rh: { label: "Humedad relativa", unit: "%", ramp: RH_RAMP, ticks: [0, 25, 50, 75, 100] },
  w: { label: "Viento", unit: "m/s", ramp: W_RAMP, ticks: [0, 2, 4, 6, 9, 12] },
};

export function fieldOf(set, v) {
  if (v === "t" || v === "rh") return set[v];
  return set.u.map((u, i) => Math.hypot(u, set.v[i]));
}

export function hillshade(dem) {
  const out = new Float32Array(ROWS * COLS), z = 1 / 3000 * 6; // exageración vertical
  const g = (r, c) => dem[clamp(r, 0, ROWS - 1) * COLS + clamp(c, 0, COLS - 1)];
  const az = (315 * Math.PI) / 180, alt = (42 * Math.PI) / 180;
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const dzdx = ((g(r - 1, c + 1) + 2 * g(r, c + 1) + g(r + 1, c + 1)) - (g(r - 1, c - 1) + 2 * g(r, c - 1) + g(r + 1, c - 1))) / 8;
    const dzdy = ((g(r + 1, c - 1) + 2 * g(r + 1, c) + g(r + 1, c + 1)) - (g(r - 1, c - 1) + 2 * g(r - 1, c) + g(r - 1, c + 1))) / 8;
    // fila crece hacia el norte: el eje y del cálculo apunta al norte
    const sl = Math.atan(Math.hypot(dzdx, dzdy) * z), as = Math.atan2(dzdy, -dzdx);
    let hs = Math.cos(alt) * Math.cos(sl) + Math.sin(alt) * Math.sin(sl) * Math.cos(az - as);
    out[r * COLS + c] = clamp(hs, 0, 1);
  }
  return out;
}

// ImageData de baja resolución (35x70), norte arriba
export function fieldImage(ctx, values, ramp, shade, shadeAmt = 0.35) {
  const img = ctx.createImageData(COLS, ROWS);
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const v = values[r * COLS + c], rgb = ramp(v);
    const s = shade ? 1 - shadeAmt + shadeAmt * 1.25 * shade[r * COLS + c] : 1;
    const o = ((ROWS - 1 - r) * COLS + c) * 4;
    img.data[o] = clamp(rgb[0] * s, 0, 255); img.data[o + 1] = clamp(rgb[1] * s, 0, 255); img.data[o + 2] = clamp(rgb[2] * s, 0, 255); img.data[o + 3] = 255;
  }
  return img;
}
export function toCanvas(img) { const c = document.createElement("canvas"); c.width = img.width; c.height = img.height; c.getContext("2d").putImageData(img, 0, 0); return c; }

export function sizeCanvas(canvas, cssW, cssH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  canvas.width = Math.round(cssW * dpr); canvas.height = Math.round(cssH * dpr);
  canvas.style.height = cssH + "px";
  const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

// ---------------------------------------------------------------------------------------------
// Mapa "Dónde sembrar": relieve con tinte por altitud + riesgo suavizado + curvas de nivel + marcadores.
// Nada de color solo: cada clase de riesgo lleva además textura (puntos / rayas) y contorno.
const F = 12;   // píxeles por celda del ráster de relieve
const FM = 8;   // píxeles por celda de las máscaras de riesgo
const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const TINT = rampFn([[0, "#d7e5cc"], [2800, "#dde6c8"], [3300, "#e7e4c3"], [3800, "#e8dbb9"], [4300, "#dbcdbc"], [4800, "#d6d4d8"], [5300, "#eceef2"], [5800, "#fbfcfe"]]);

// Valor interpolado (bicúbico, Catmull-Rom) de una grilla ROWS x COLS (fila 0 = sur) en coordenadas de celda
// (p = columna, q = fila; los centros de celda están en +0.5). Suaviza el relieve y los bordes sin "escalones".
const cr = (t, a, b, c, d) => b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
function crow(arr, r, c0, c1, c2, c3, f) { const o = r * COLS; return cr(f, arr[o + c0], arr[o + c1], arr[o + c2], arr[o + c3]); }
function bil(arr, p, q) {
  const u = clamp(p - 0.5, 0, COLS - 1), w = clamp(q - 0.5, 0, ROWS - 1);
  const c1 = Math.floor(u), r1 = Math.floor(w), fc = u - c1, fr = w - r1;
  const c0 = Math.max(c1 - 1, 0), c2 = Math.min(c1 + 1, COLS - 1), c3 = Math.min(c1 + 2, COLS - 1);
  const r0 = Math.max(r1 - 1, 0), r2 = Math.min(r1 + 1, ROWS - 1), r3 = Math.min(r1 + 2, ROWS - 1);
  return cr(fr, crow(arr, r0, c0, c1, c2, c3, fc), crow(arr, r1, c0, c1, c2, c3, fc), crow(arr, r2, c0, c1, c2, c3, fc), crow(arr, r3, c0, c1, c2, c3, fc));
}
function sig(arr) { let s = 0; for (let i = 0; i < arr.length; i++) s += (arr[i] || 0) * ((i % 11) + 1); return arr.length + ":" + Math.round(s * 10); }
// campo en orientación de imagen (fila 0 = norte) a g píxeles por celda
function hiField(arr, g) {
  const W = COLS * g, H = ROWS * g, out = new Float32Array(W * H);
  for (let y = 0; y < H; y++) { const q = ROWS - (y + 0.5) / g; for (let x = 0; x < W; x++) out[y * W + x] = bil(arr, (x + 0.5) / g, q); }
  return { f: out, W, H, g };
}
// Curvas de nivel (marching squares). Devuelve segmentos [p1,q1,p2,q2,...] en coordenadas de celda.
function contourSegs({ f, W, H, g }, L) {
  const out = [], P = (x) => (x + 0.5) / g, Q = (y) => ROWS - (y + 0.5) / g, tt = (a, b) => (L - a) / (b - a);
  for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) {
    const v0 = f[y * W + x], v1 = f[y * W + x + 1], v2 = f[(y + 1) * W + x + 1], v3 = f[(y + 1) * W + x];
    const k = (v0 > L ? 8 : 0) | (v1 > L ? 4 : 0) | (v2 > L ? 2 : 0) | (v3 > L ? 1 : 0);
    if (k === 0 || k === 15) continue;
    const top = () => [x + tt(v0, v1), y], right = () => [x + 1, y + tt(v1, v2)], bot = () => [x + tt(v3, v2), y + 1], left = () => [x, y + tt(v0, v3)];
    const mid = (v0 + v1 + v2 + v3) / 4 > L;
    let sg;
    switch (k) {
      case 1: case 14: sg = [[left, bot]]; break;
      case 2: case 13: sg = [[bot, right]]; break;
      case 3: case 12: sg = [[left, right]]; break;
      case 4: case 11: sg = [[top, right]]; break;
      case 6: case 9: sg = [[top, bot]]; break;
      case 7: case 8: sg = [[left, top]]; break;
      case 5: sg = mid ? [[left, top], [bot, right]] : [[top, right], [left, bot]]; break;
      default: sg = mid ? [[top, right], [left, bot]] : [[left, top], [bot, right]];
    }
    for (const [A, B] of sg) { const a = A(), b = B(); out.push(P(a[0]), Q(a[1]), P(b[0]), Q(b[1])); }
  }
  return out;
}

const CACHE = { dem: null, risk: null, tmin: null, lines: null };

function buildTerrain(dem) {
  const W = COLS * F, H = ROWS * F, Z = new Float32Array(W * H);
  for (let y = 0; y < H; y++) { const q = ROWS - (y + 0.5) / F; for (let x = 0; x < W; x++) Z[y * W + x] = bil(dem, (x + 0.5) / F, q); }
  const cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const g = cv.getContext("2d"), img = g.createImageData(W, H), d = img.data, shade = new Float32Array(W * H);
  const dxm = (3000) / F, zf = 2.4, az = (135 * Math.PI) / 180, alt = (38 * Math.PI) / 180;   // luz desde el noroeste
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, xl = Z[i - (x > 0 ? 1 : 0)], xr = Z[i + (x < W - 1 ? 1 : 0)], yu = Z[i - (y > 0 ? W : 0)], yd = Z[i + (y < H - 1 ? W : 0)];
    const dzdx = (xr - xl) / (2 * dxm), dzdn = (yu - yd) / (2 * dxm);
    const sl = Math.atan(zf * Math.hypot(dzdx, dzdn)), as = Math.atan2(dzdn, -dzdx);
    const hs = Math.sin(alt) * Math.cos(sl) + Math.cos(alt) * Math.sin(sl) * Math.cos(az - as);
    const s = clamp(0.45 + 0.75 * hs, 0.55, 1.12); shade[i] = s;
    const rgb = TINT(Z[i]), o = i * 4;
    d[o] = clamp(rgb[0] * s, 0, 255); d[o + 1] = clamp(rgb[1] * s, 0, 255); d[o + 2] = clamp(rgb[2] * s, 0, 255); d[o + 3] = 255;
  }
  g.putImageData(img, 0, 0);
  return { canvas: cv, shade, W, H };
}
function terrainOf(dem) {
  const k = sig(dem);
  if (!CACHE.dem || CACHE.dem.k !== k) CACHE.dem = { k, ...buildTerrain(dem) };
  return CACHE.dem;
}
function maskCanvas(ind, lo = 0.4, hi = 0.6) {
  const W = COLS * FM, H = ROWS * FM, cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const g = cv.getContext("2d"), img = g.createImageData(W, H), d = img.data;
  for (let y = 0; y < H; y++) { const q = ROWS - (y + 0.5) / FM; for (let x = 0; x < W; x++) {
    const a = smoothstep(lo, hi, bil(ind, (x + 0.5) / FM, q)), o = (y * W + x) * 4;
    d[o] = d[o + 1] = d[o + 2] = 255; d[o + 3] = Math.round(a * 255);
  } }
  g.putImageData(img, 0, 0); return cv;
}
const indicator = (arr, pred) => { const o = new Float32Array(arr.length); for (let i = 0; i < arr.length; i++) o[i] = pred(arr[i]) ? 1 : 0; return o; };
function riskLayers(risk, pool) {
  const k = sig(risk) + "|" + sig(pool);
  if (CACHE.risk && CACHE.risk.k === k) return CACHE.risk;
  const ind = { m: indicator(risk, (x) => x < 0), p: indicator(risk, (x) => x === 0), c: indicator(risk, (x) => x === 1), r: indicator(risk, (x) => x === 2), h: indicator(pool, (x) => x > 0) };
  CACHE.risk = { k, mask: { m: maskCanvas(ind.m), p: maskCanvas(ind.p), c: maskCanvas(ind.c), r: maskCanvas(ind.r), h: maskCanvas(ind.h) },
    line: { c: contourSegs(hiField(ind.c, 4), 0.5), r: contourSegs(hiField(ind.r, 4), 0.5), h: contourSegs(hiField(ind.h, 4), 0.5) } };
  return CACHE.risk;
}
function elevLines(dem) {
  const k = sig(dem);
  if (CACHE.lines && CACHE.lines.k === k) return CACHE.lines;
  const hf = hiField(dem, 3), lv = [];
  for (let L = 2500; L <= 5500; L += 500) lv.push({ L, idx: L % 1000 === 0, segs: contourSegs(hf, L) });
  CACHE.lines = { k, lv };
  return CACHE.lines;
}
function tminRaster(tmin, terrain) {
  const k = sig(tmin) + "|" + terrain.W;
  if (CACHE.tmin && CACHE.tmin.k === k) return CACHE.tmin;
  const { W, H, shade } = terrain, cv = document.createElement("canvas"); cv.width = W; cv.height = H;
  const g = cv.getContext("2d"), img = g.createImageData(W, H), d = img.data;
  for (let y = 0; y < H; y++) { const q = ROWS - (y + 0.5) / F; for (let x = 0; x < W; x++) {
    const i = y * W + x, rgb = T_RAMP(bil(tmin, (x + 0.5) / F, q)), s = 1 + 0.55 * (shade[i] - 0.915), o = i * 4;
    d[o] = clamp(rgb[0] * s, 0, 255); d[o + 1] = clamp(rgb[1] * s, 0, 255); d[o + 2] = clamp(rgb[2] * s, 0, 255); d[o + 3] = 255;
  } }
  g.putImageData(img, 0, 0);
  CACHE.tmin = { k, canvas: cv, zero: contourSegs(hiField(tmin, 4), 0) };
  return CACHE.tmin;
}

function patternTile(kind, dpr) {
  const c = document.createElement("canvas"), n = Math.round(8 * dpr); c.width = c.height = n; const g = c.getContext("2d"); g.scale(dpr, dpr);
  if (kind === "dots") { g.fillStyle = "rgba(120,53,15,.8)"; g.beginPath(); g.arc(4, 4, 1.35, 0, 7); g.fill(); }
  else { g.strokeStyle = "rgba(127,29,29,.75)"; g.lineWidth = 1.5; g.beginPath(); g.moveTo(0, 8); g.lineTo(8, 0); g.moveTo(-2, 2); g.lineTo(2, -2); g.moveTo(6, 10); g.lineTo(10, 6); g.stroke(); }
  return c;
}

const FONT = "'Plus Jakarta Sans',system-ui,sans-serif";
function haloText(ctx, text, x, y, size, weight = 700, fill = "#0F172A") {
  ctx.font = `${weight} ${size}px ${FONT}`; ctx.lineJoin = "round"; ctx.lineWidth = 4; ctx.strokeStyle = "rgba(255,255,255,.92)"; ctx.strokeText(text, x, y); ctx.fillStyle = fill; ctx.fillText(text, x, y);
}

// Dibuja el mapa. mode: "riesgo" (clases por cultivo) o "frio" (temperatura mínima en °C).
export function drawRiskMap(canvas, { dem, risk, tmin, mode = "riesgo", coldPool, showPool, view, cell, sel, home, places, zones, kmCell = 3, reserve = [] }) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const cssW = Math.max(rect.width, 200);
  const v = view || { r0: 0, r1: ROWS, c0: 0, c1: COLS };
  const nr = v.r1 - v.r0, nc = v.c1 - v.c0, cs = cssW / nc, cssH = nr * cs;
  const ctx = sizeCanvas(canvas, cssW, cssH), dpr = canvas.width / cssW;
  const X = (p) => (p - v.c0) * cs, Y = (q) => (v.r1 - q) * cs;
  const rowY = (r) => (v.r1 - 1 - r) * cs, colX = (c) => (c - v.c0) * cs;
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";

  // 1) relieve (o temperatura mínima sobre el relieve)
  const terrain = terrainOf(dem), src = [v.c0 * F, (ROWS - v.r1) * F, nc * F, nr * F];
  const tm = mode === "frio" && tmin ? tminRaster(tmin, terrain) : null;
  ctx.drawImage(tm ? tm.canvas : terrain.canvas, ...src, 0, 0, cssW, cssH);

  // 2) riesgo por cultivo: relleno + textura, con bordes suaves
  const RL = mode === "riesgo" && risk ? riskLayers(risk, coldPool || new Uint8Array(ROWS * COLS)) : null;
  if (RL) {
    const layer = document.createElement("canvas"); layer.width = canvas.width; layer.height = canvas.height;
    const lg = layer.getContext("2d");
    const paint = (mask, fill, pattern) => {
      lg.setTransform(1, 0, 0, 1, 0, 0); lg.globalCompositeOperation = "source-over"; lg.clearRect(0, 0, layer.width, layer.height);
      lg.imageSmoothingEnabled = true; lg.imageSmoothingQuality = "high";
      lg.drawImage(mask, v.c0 * FM, (ROWS - v.r1) * FM, nc * FM, nr * FM, 0, 0, layer.width, layer.height);
      lg.globalCompositeOperation = "source-in"; lg.fillStyle = fill; lg.fillRect(0, 0, layer.width, layer.height);
      if (pattern) { lg.globalCompositeOperation = "source-atop"; lg.fillStyle = pattern; lg.fillRect(0, 0, layer.width, layer.height); }
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(layer, 0, 0); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    const dots = lg.createPattern(patternTile("dots", dpr), "repeat"), hatch = lg.createPattern(patternTile("hatch", dpr), "repeat");
    paint(RL.mask.m, "rgba(246,246,242,.64)");                 // fuera de la altitud del cultivo: se "apaga"
    paint(RL.mask.p, "rgba(34,150,84,.36)");                   // protegida
    paint(RL.mask.c, "rgba(250,176,32,.52)", dots);            // con cuidado
    paint(RL.mask.r, "rgba(200,40,40,.52)", hatch);            // en riesgo
    if (showPool) paint(RL.mask.h, "rgba(30,64,175,.12)");     // hondonadas
  }

  // 3) curvas de nivel cada 500 m (las de 1000 m, más marcadas)
  const line = (segs, color, w, dash) => {
    ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = w; ctx.lineCap = "round"; ctx.setLineDash(dash || []);
    for (let i = 0; i < segs.length; i += 4) {
      const x1 = X(segs[i]), y1 = Y(segs[i + 1]), x2 = X(segs[i + 2]), y2 = Y(segs[i + 3]);
      if ((x1 < -4 && x2 < -4) || (x1 > cssW + 4 && x2 > cssW + 4) || (y1 < -4 && y2 < -4) || (y1 > cssH + 4 && y2 > cssH + 4)) continue;
      ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
    }
    ctx.stroke(); ctx.setLineDash([]);
  };
  for (const l of elevLines(dem).lv) line(l.segs, l.idx ? "rgba(70,52,30,.40)" : "rgba(70,52,30,.20)", l.idx ? 1.1 : 0.7);

  // 4) contornos de las clases y de las hondonadas / isoterma de 0 °C
  if (RL) {
    line(RL.line.c, "rgba(146,84,5,.85)", 1.1);
    line(RL.line.r, "rgba(153,27,27,.95)", 1.7);
    if (showPool) line(RL.line.h, "rgba(30,58,138,.75)", 1.2, [5, 4]);
  }
  if (tm) line(tm.zero, "rgba(13,54,107,.95)", 2, [6, 4]);

  // 5) marcadores de mejores zonas (números verdes) y zonas a evitar (letras rojas)
  const km = cs * nc >= 300 ? 10 : 5, barPx = (km / kmCell) * cs, bx = 12, by = cssH - 16;
  const boxes = [...reserve, [0, cssH - 44, bx + barPx + 52, cssH], [cssW - 46, 0, cssW, 54]];   // rótulo superior, escala y norte: no tapar
  const free = (b) => !boxes.some((o) => b[0] < o[2] && b[2] > o[0] && b[1] < o[3] && b[3] > o[1]) && b[0] >= 2 && b[2] <= cssW - 2 && b[1] >= 2 && b[3] <= cssH - 2;
  (zones || []).forEach((z) => {
    const [r, c] = z.cell; if (r < v.r0 || r >= v.r1 || c < v.c0 || c >= v.c1) return;
    const x = colX(c) + cs / 2, y = rowY(r) + cs / 2, R = 11, good = z.kind === "safe";
    ctx.beginPath(); ctx.arc(x, y, R, 0, 7); ctx.fillStyle = good ? "#15803D" : "#B91C1C"; ctx.fill(); ctx.lineWidth = 3; ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.font = `800 12px ${FONT}`; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillStyle = "#fff"; ctx.fillText(String(z.n), x, y + 0.5); ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
    boxes.push([x - R - 2, y - R - 2, x + R + 2, y + R + 2]);
  });

  // 6) celda tocada
  if (sel && sel[0] >= v.r0 && sel[0] < v.r1 && sel[1] >= v.c0 && sel[1] < v.c1) {
    const x = colX(sel[1]), y = rowY(sel[0]);
    ctx.lineWidth = 3.5; ctx.strokeStyle = "#fff"; ctx.strokeRect(x + 1, y + 1, cs - 2, cs - 2);
    ctx.lineWidth = 1.6; ctx.strokeStyle = "#0F172A"; ctx.strokeRect(x + 1, y + 1, cs - 2, cs - 2);
  }

  // 7) pueblos, tu chacra
  const same = home?.cell && cell && home.cell[0] === cell[0] && home.cell[1] === cell[1];
  const pin = (rc, fill, text, r) => {
    if (!rc) return; const [rr, cc] = rc; if (rr < v.r0 || rr >= v.r1 || cc < v.c0 || cc >= v.c1) return;
    const x = colX(cc) + cs / 2, y = rowY(rr) + cs / 2;
    ctx.beginPath(); ctx.arc(x, y, r + 5, 0, 7); ctx.fillStyle = "rgba(255,255,255,.55)"; ctx.fill();
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = fill; ctx.fill(); ctx.lineWidth = 3; ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, 2.4, 0, 7); ctx.fillStyle = "#fff"; ctx.fill();
    const disc = [x - r - 5, y - r - 5, x + r + 5, y + r + 5];
    if (!text) { boxes.push(disc); return; }
    {
      ctx.font = `800 13px ${FONT}`; const w = ctx.measureText(text).width, L = -(r + 7) - w;
      // posiciones candidatas [dx, línea base]: derecha, izquierda, arriba, abajo y esquinas; se toma la primera libre
      const cand = [[r + 7, 4.5], [L, 4.5], [-w / 2, -r - 9], [-w / 2, r + 19], [r + 7, -r - 5], [L, -r - 5], [r + 7, r + 17], [L, r + 17]];
      for (const [dx, dy] of cand) {
        const bb = [x + dx - 2, y + dy - 13, x + dx + w + 2, y + dy + 5];
        if (free(bb)) { haloText(ctx, text, x + dx, y + dy, 13, 800); boxes.push(bb, disc); return; }
      }
      haloText(ctx, text, Math.max(4, Math.min(cssW - w - 4, x - w / 2)), y - r - 9, 13, 800); boxes.push(disc);
    }
  };
  pin(cell, "#1D4ED8", same && home?.name ? `Mi chacra · ${home.name}` : "Mi chacra", 8);
  (places || []).forEach((p) => {
    const [rr, cc] = p.cell; if (rr < v.r0 || rr >= v.r1 || cc < v.c0 || cc >= v.c1) return;
    if (cell && cell[0] === rr && cell[1] === cc) return;
    const x = colX(cc) + cs / 2, y = rowY(rr) + cs / 2;
    ctx.beginPath(); ctx.arc(x, y, 4.5, 0, 7); ctx.fillStyle = "#0F172A"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.font = `700 12px ${FONT}`; const w = ctx.measureText(p.name).width;
    for (const [dx, dy] of [[8, 4], [-8 - w, 4], [-w / 2, -9], [-w / 2, 17]]) {
      const bb = [x + dx - 2, y + dy - 12, x + dx + w + 2, y + dy + 4];
      if (free(bb)) { haloText(ctx, p.name, x + dx, y + dy, 12, 700); boxes.push(bb); break; }
    }
    boxes.push([x - 6, y - 6, x + 6, y + 6]);
  });

  // 8) escala y norte
  ctx.lineCap = "butt"; ctx.lineWidth = 4.5; ctx.strokeStyle = "rgba(255,255,255,.95)"; ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(bx + barPx, by); ctx.stroke();
  ctx.lineWidth = 2; ctx.strokeStyle = "#0F172A"; ctx.beginPath(); ctx.moveTo(bx, by - 4); ctx.lineTo(bx, by); ctx.lineTo(bx + barPx, by); ctx.lineTo(bx + barPx, by - 4); ctx.stroke();
  haloText(ctx, `${km} km`, bx, by - 8, 12, 700);
  const nx = cssW - 22, ny = 12;
  ctx.beginPath(); ctx.moveTo(nx, ny); ctx.lineTo(nx + 7, ny + 20); ctx.lineTo(nx, ny + 15); ctx.lineTo(nx - 7, ny + 20); ctx.closePath();
  ctx.fillStyle = "#0F172A"; ctx.lineWidth = 2.5; ctx.strokeStyle = "#fff"; ctx.lineJoin = "round"; ctx.stroke(); ctx.fill();
  ctx.font = `800 12px ${FONT}`; ctx.textAlign = "center"; haloText(ctx, "N", nx, ny + 34, 12, 800); ctx.textAlign = "left";
  return { cs, cssW, cssH, v };
}

export function cellFromEvent(e, canvas, meta) {
  const r = canvas.getBoundingClientRect(), x = ((e.clientX - r.left) / r.width) * meta.cssW, y = ((e.clientY - r.top) / r.height) * meta.cssH;
  const c = clamp(meta.v.c0 + Math.floor(x / meta.cs), 0, COLS - 1), row = clamp(meta.v.r1 - 1 - Math.floor(y / meta.cs), 0, ROWS - 1);
  return [row, c];
}
