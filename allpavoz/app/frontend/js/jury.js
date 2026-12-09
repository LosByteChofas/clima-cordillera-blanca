// Vista Jurado: comparador "Efecto Lupa Andina", inspector de celdas, inferencia en vivo y controles de demo.
// Todo lo técnico y de demostración vive aquí; la vista del agricultor no tiene controles de depuración.
import { state, district } from "./state.js";
import { getJSON, postJSON } from "./api.js";
import { $, $$, esc, icon, fmt, fmtInt, clamp } from "./util.js";
import { ROWS, COLS, VARS, fieldOf, hillshade, fieldImage, toCanvas, sizeCanvas } from "./maprender.js";

const J = { ctx: null, v: "t", hour: null, day: null, split: 0.5, data: null, hours: [], topo: null, shade: null, cache: new Map(), sel: null, busy: 0, root: null };
const esKpa = (t) => 0.6108 * Math.exp((17.27 * t) / (t + 237.3));
const DAYN = ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"], MONN = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "set", "oct", "nov", "dic"];

function archSvg() {
  return `<svg class="arch" viewBox="0 0 760 272" role="img" aria-label="Arquitectura de dos capas: el GFS de 27 km entra a la capa 1 de inteligencia artificial que produce 70 por 35 celdas de 3 km; la capa 2 agronómica convierte eso en decisiones para el agricultor.">
  <defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 10 5 0 10z" fill="#334155"/></marker></defs>
  <rect class="box" x="8" y="40" width="160" height="112" rx="14"/>
  <text class="tag" x="22" y="64">ENTRADA</text><text class="t" x="22" y="86">GFS 27 km</text><text class="s" x="22" y="105">17 × 13 celdas</text><text class="s" x="22" y="122">RH, T, U, V</text><text class="s" x="22" y="139">Open-Meteo, 48 h</text>
  <path class="arrow" d="M170 96H212"/>
  <rect class="box l1" x="214" y="24" width="236" height="144" rx="14"/>
  <text class="tag" x="230" y="49">CAPA 1 · IA</text><text class="t" x="230" y="73">Modelo v5_v3 · 54 redes</text>
  <text class="s" x="230" y="94">Baja la escala de 27 km a 3 km</text><text class="s" x="230" y="112">70 × 35 = 2 450 celdas</text><text class="s" x="230" y="130">Usa el relieve (DEM, TPI)</text><text class="s" x="230" y="148">Corre en GPU y se guarda</text>
  <path class="arrow" d="M452 96H496"/>
  <rect class="box l2" x="498" y="24" width="176" height="144" rx="14"/>
  <text class="tag" x="514" y="49">CAPA 2 · AGRONOMÍA</text><text class="t" x="514" y="73">Motor de reglas</text>
  <text class="s" x="514" y="94">Helada negra y blanca</text><text class="s" x="514" y="112">Siembra y Plan B</text><text class="s" x="514" y="130">Fumigar y regar</text><text class="s" x="514" y="148">Boletín ES y quechua</text>
  <path class="arrow" d="M676 96H694"/>
  <rect class="box" x="696" y="58" width="56" height="76" rx="12"/><text class="t" x="724" y="88" text-anchor="middle">Chacra</text><text class="s" x="724" y="106" text-anchor="middle">voz y</text><text class="s" x="724" y="121" text-anchor="middle">radio</text>
  <rect class="box" x="214" y="196" width="460" height="68" rx="12" style="stroke-dasharray:5 4"/>
  <text class="s" x="230" y="217">Real: grillas 70×35 y 17×13, DEM oficial y el modelo v5_v3 (Kaggle 0.51879).</text>
  <text class="s" x="230" y="234">Precalculado: la GPU corre el modelo con el GFS del día y guarda snapshot.json.</text>
  <text class="s" x="230" y="251">Simulación: solo para ensayar escenarios de helada; se marca siempre.</text>
  <path class="arrow" d="M332 194V170" style="stroke-dasharray:3 3"/><path class="arrow" d="M586 194V170" style="stroke-dasharray:3 3"/>
  </svg>`;
}

function dayLabel(h) { const [y, m, d] = h.peru_date.split("-").map(Number); const w = DAYN[new Date(Date.UTC(y, m - 1, d)).getUTCDay()]; return (h.day_offset === 0 ? "Hoy" : h.day_offset === 1 ? "Mañana" : w.charAt(0).toUpperCase() + w.slice(1)) + ` ${d} ${MONN[m - 1]}`; }

function markup() {
  return `
  <div class="jury__head">
    <button class="btn btn--ghost jury__back" type="button" id="j-back">${icon("arrow-left", "sm")}App</button>
    <h2>${icon("scan-search")}<span class="h2-full">Vista Jurado</span><span class="h2-short">Jurado</span></h2>
    <span class="sp"></span><span class="pill" id="j-src">Cargando…</span>
  </div>
  <div class="jury__body" id="j-body">
    <section class="jsec" aria-labelledby="j-h-arch"><h3 id="j-h-arch">${icon("layers")}Dos capas, una decisión</h3>
      <p class="sub">La IA baja la escala del pronóstico a 3 km. El motor agronómico lo traduce a decisiones para una chacra.</p>${archSvg()}</section>

    <section class="jsec" aria-labelledby="j-h-lupa"><h3 id="j-h-lupa">${icon("search")}Efecto Lupa Andina</h3>
      <p class="sub">Mueve el control: a la izquierda, el GFS de 27 km; a la derecha, el modelo de 3 km. Mira cómo aparecen las hondonadas frías.</p>
      <div class="lupa">
        <div>
          <div class="lupa__cv" id="j-cv"><canvas id="j-canvas" role="img" aria-label="Comparación del campo meteorológico: GFS a la izquierda, modelo a la derecha"></canvas>
            <span class="lupa__lbl l">GFS 27 km</span><span class="lupa__lbl r">Modelo 3 km</span>
            <div class="lupa__h" id="j-handle" role="slider" tabindex="0" aria-label="Comparador GFS y modelo" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50"><span>${icon("sliders-horizontal", "sm")}</span></div>
            <div class="lupa__cross" id="j-cross"></div></div>
          <div class="scale" id="j-scale" aria-hidden="true"></div>
        </div>
        <div>
          <div class="vars" role="group" aria-label="Variable">
            <button type="button" data-v="t" aria-pressed="true">Temperatura</button><button type="button" data-v="rh" aria-pressed="false">Humedad</button><button type="button" data-v="w" aria-pressed="false">Viento</button></div>
          <div class="days" id="j-days" role="group" aria-label="Día"></div>
          <div class="hours" id="j-hours" role="group" aria-label="Hora (Perú y UTC)"></div>
          <div class="quick"><button class="btn btn--ghost" type="button" id="j-now">${icon("clock", "sm")}Ahora</button><button class="btn btn--primary" type="button" id="j-pico">${icon("snowflake", "sm")}Pico de helada · 04:00</button></div>
          <div class="insp" id="j-insp" aria-live="polite"><h4>${icon("locate-fixed", "sm")}Inspector de celda</h4><span>Pasa el dedo o el cursor sobre el mapa.</span></div>
        </div>
      </div>
      <div class="stats" id="j-stats"></div>
    </section>

    <section class="jsec" aria-labelledby="j-h-live"><h3 id="j-h-live">${icon("zap")}Pronóstico del modelo</h3>
      <p class="sub">Consulta el pronóstico al servidor y dice de dónde sale cada dato: cuándo y en qué equipo corrió el modelo, sin maquillaje.</p>
      <div class="live"><button class="btn btn--primary btn--lg" type="button" id="j-live">${icon("zap")}Consultar el pronóstico del modelo</button><div class="live__res" id="j-live-res" aria-live="polite"></div></div>
    </section>

    <section class="demo" aria-labelledby="j-h-demo"><h3 id="j-h-demo">${icon("sliders-horizontal")}Controles de demostración</h3>
      <p class="sub">Solo para la presentación. No aparecen en la app del agricultor.</p>
      <div class="field"><label for="j-scn">Qué pronóstico ver</label><select id="j-scn"><option value="real">Pronóstico real del modelo</option><option value="normal">Simulación: noche normal</option><option value="helada_blanca">Simulación: helada blanca</option><option value="helada_negra">Simulación: helada negra</option></select></div>
      <div class="field"><label for="j-gps">Simulador de GPS</label><div class="row"><select id="j-gps">${state.districts.map((d) => `<option value="${d.id}">${esc(d.name)} (${fmtInt(d.alt_m)} m)</option>`).join("")}</select><button class="btn btn--ghost" type="button" id="j-gps-go">${icon("navigation", "sm")}Ir</button></div></div>
      <div class="demo__grid" style="margin-bottom:12px"><button class="btn btn--ghost" type="button" id="j-vid">${icon("pause", "sm")}<span>Pausar video</span></button>
        <label class="swt"><input type="checkbox" id="j-off"> Simular sin señal</label></div>
      <p class="sub" style="margin:8px 0 8px"><b>Consultas de voz (un toque)</b></p>
      <div class="qlist" id="j-q"></div><div class="insp" id="j-ans" style="margin-top:10px;display:none" aria-live="polite"></div>
    </section>
  </div>`;
}

// ---------------------------------------------------------------- datos
async function ensureTopo() {
  if (J.topo && J.topoFor === state.district + String(state.cell)) return J.topo;
  const t = state.data.topo || (await getJSON("/api/topography", { district: state.district, cell: state.cell?.join(",") })).data;
  J.topo = t; J.topoFor = state.district + String(state.cell);
  J.shade = hillshade(Float32Array.from(t.dem));
  return t;
}
async function fetchHour(idx) {
  const key = idx == null ? "auto" : idx;
  if (J.cache.has(key)) return J.cache.get(key);
  const r = await getJSON("/api/grid/compare", { hour: idx }, { cache: false });
  J.cache.set(key, r.data); if (J.cache.size > 14) J.cache.delete(J.cache.keys().next().value);
  return r.data;
}
async function load(idx) {
  const my = ++J.busy;
  try {
    const [d] = await Promise.all([fetchHour(idx), ensureTopo()]);
    if (my !== J.busy) return;
    J.data = d; J.hours = d.hours; J.hour = d.hour.idx; J.day = d.hour.day_offset;
    paintSource(d.source); draw(); buildDays(); buildHours(); stats(); inspector(J.sel);
  } catch (e) {
    $("#j-insp", J.root).innerHTML = `<h4>${icon("wifi-off", "sm")}Sin conexión con el servidor</h4><span>El comparador necesita el servidor. La app del agricultor sigue funcionando con los datos guardados.</span>`;
  }
}
const MES3 = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];
function shortDate(t) {  // "2026-11-29 18:52" -> "29 nov"
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(t || "");
  return m ? `${+m[3]} ${MES3[+m[2] - 1]}` : "";
}
function paintSource(s) {
  const el = $("#j-src", J.root);
  const sim = s.kind === "simulado", good = !sim && !s.stale;
  el.className = "pill " + (good ? "pill--ok" : "pill--warn");
  el.innerHTML = `${icon(good ? "satellite" : "info", "sm")}${(sim ? "Datos simulados" : `<span class="pt-full">Modelo real · </span>${esc(s.stale ? "archivo " + shortDate(s.issued_peru) : "al día")}`)}`;
  el.title = s.detail;
  const sel = $("#j-scn", J.root); if (s.scenario) sel.value = s.scenario;
}

// ---------------------------------------------------------------- dibujo del comparador
function draw() {
  const d = J.data; if (!d) return;
  const cv = $("#j-canvas", J.root), wrap = $("#j-cv", J.root);
  const w = Math.max(wrap.getBoundingClientRect().width, 220), h = w * 2;
  const ctx = sizeCanvas(cv, w, h);
  const V = VARS[J.v], f = (set) => fieldOf(set, J.v);
  const ia = toCanvas(fieldImage(ctx, f(d.ia), V.ramp, J.shade, 0.32)), gf = toCanvas(fieldImage(ctx, f(d.gfs), V.ramp, J.shade, 0.32));
  const x = Math.round(J.split * w);
  ctx.save(); ctx.beginPath(); ctx.rect(0, 0, x, h); ctx.clip(); ctx.imageSmoothingEnabled = false; ctx.drawImage(gf, 0, 0, w, h); ctx.restore();
  ctx.save(); ctx.beginPath(); ctx.rect(x, 0, w - x, h); ctx.clip(); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(ia, 0, 0, w, h); ctx.restore();
  // marca de la celda del distrito y la elegida
  const mark = (rc, col) => { if (!rc) return; const cs = w / COLS, px = (rc[1] + 0.5) * cs, py = (ROWS - 1 - rc[0] + 0.5) * cs; ctx.beginPath(); ctx.arc(px, py, 6, 0, 7); ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = 2.5; ctx.strokeStyle = "#fff"; ctx.stroke(); };
  mark(state.loc?.cell, "#0F172A");
  if (J.sel) { const cs = w / COLS; ctx.strokeStyle = "#fff"; ctx.lineWidth = 3; ctx.strokeRect(J.sel[1] * cs, (ROWS - 1 - J.sel[0]) * cs, cs, cs); ctx.strokeStyle = "#0F172A"; ctx.lineWidth = 1.5; ctx.strokeRect(J.sel[1] * cs, (ROWS - 1 - J.sel[0]) * cs, cs, cs); }
  const cs0 = w / COLS, halo = (t, px, py, al = "left") => { ctx.font = "800 12px 'Plus Jakarta Sans',system-ui,sans-serif"; ctx.textAlign = al; ctx.lineJoin = "round"; ctx.lineWidth = 4; ctx.strokeStyle = "rgba(255,255,255,.95)"; ctx.strokeText(t, px, py); ctx.fillStyle = "#0F172A"; ctx.fillText(t, px, py); };
  const bar = (x0, cells, label, al) => { const y0 = h - 16, bw = cells * cs0; ctx.fillStyle = "#0F172A"; ctx.fillRect(x0, y0, bw, 6); ctx.fillStyle = "#fff"; ctx.fillRect(x0 + 1.5, y0 + 1.5, bw - 3, 3); halo(label, al === "right" ? x0 + bw : x0, y0 - 6, al); };
  if (x > 150) bar(10, 9.27, "1 celda GFS = 27 km", "left");
  if (w - x > 120) bar(w - 10 - cs0, 1, "1 celda = 3 km", "right");
  ctx.textAlign = "left";
  // norte (misma orientación a ambos lados)
  const nx = x > 52 ? 24 : w - 24, ny = 92;
  ctx.save(); ctx.translate(nx, ny); ctx.beginPath(); ctx.moveTo(0, -13); ctx.lineTo(8, 7); ctx.lineTo(0, 2); ctx.lineTo(-8, 7); ctx.closePath(); ctx.fillStyle = "#0F172A"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke(); ctx.restore();
  halo("N", nx, ny + 22, "center"); ctx.textAlign = "left";
  const hd = $("#j-handle", J.root); hd.style.left = x + "px"; hd.setAttribute("aria-valuenow", String(Math.round(J.split * 100)));
  $("#j-scale", J.root).innerHTML = `<div class="scale__bar" style="background:linear-gradient(90deg,${V.ticks.map((t, i) => { const c = V.ramp(t); return `rgb(${c[0]},${c[1]},${c[2]}) ${(i / (V.ticks.length - 1)) * 100}%`; }).join(",")})"></div><div class="scale__t">${V.ticks.map((t) => `<span>${fmt(t, 0)}</span>`).join("")}</div><div class="scale__t"><span>${V.label} (${V.unit})${J.v === "t" ? ": azul = helada, gris = 0 °C" : ""}</span></div>`;
}
function buildDays() {
  const seen = new Map(); J.hours.forEach((h) => { if (!seen.has(h.day_offset)) seen.set(h.day_offset, h); });
  const el = $("#j-days", J.root);
  el.innerHTML = [...seen.entries()].filter(([k]) => k >= 0 && k <= 4).map(([k, h]) => `<button type="button" data-day="${k}" aria-pressed="${k === J.day}">${esc(dayLabel(h))}</button>`).join("");
  $$("button", el).forEach((b) => b.addEventListener("click", () => { J.day = Number(b.dataset.day); buildDays(); buildHours(); }));
}
function buildHours() {
  const el = $("#j-hours", J.root), list = J.hours.filter((h) => h.day_offset === J.day);
  el.innerHTML = list.map((h) => `<button type="button" data-i="${h.idx}" class="${h.is_pico ? "pico" : ""}" aria-pressed="${h.idx === J.hour}" aria-label="${h.peru_label} hora de Perú, ${h.utc_label}${h.is_pico ? ", pico de helada" : ""}"><b>${h.peru_label}</b><small>${h.utc_label.replace(":00 UTC", "")} UTC</small></button>`).join("");
  $$("button", el).forEach((b) => b.addEventListener("click", () => load(Number(b.dataset.i))));
}
function stats() {
  const s = J.data.stats, pct = Math.round((s.cells_colder_2c / s.cells_total) * 100);
  $("#j-stats", J.root).innerHTML = `
    <div class="stat"><b>${fmt(s.t_min_ia_c)} °C</b><span>Mínima del modelo 3 km</span></div>
    <div class="stat"><b>${fmt(s.t_min_gfs_c)} °C</b><span>Mínima del GFS 27 km</span></div>
    <div class="stat"><b>${fmtInt(s.cells_colder_2c)} <small style="font-size:14px">(${pct} %)</small></b><span>celdas 2 °C o más frías que el GFS</span></div>
    <div class="stat"><b>${fmt(s.std_detail_t_c)} °C</b><span>detalle que añade el modelo</span></div>`;
}

// ---------------------------------------------------------------- inspector
function cellFromPointer(e) {
  const cv = $("#j-canvas", J.root), r = cv.getBoundingClientRect(), cs = r.width / COLS;
  const c = clamp(Math.floor((e.clientX - r.left) / cs), 0, COLS - 1), row = clamp(ROWS - 1 - Math.floor((e.clientY - r.top) / cs), 0, ROWS - 1);
  return [row, c];
}
function inspector(rc) {
  const d = J.data, el = $("#j-insp", J.root); if (!d || !rc) return;
  const k = rc[0] * COLS + rc[1], t = J.topo;
  const vals = (s) => { const T = s.t[k], rh = s.rh[k], w = Math.hypot(s.u[k], s.v[k]); return { T, K: T + 273.15, rh, w, kmh: w * 3.6, vpd: Math.max(0, esKpa(T) * (1 - rh / 100)) }; };
  const a = vals(d.ia), g = vals(d.gfs), dT = a.T - g.T;
  const cross = $("#j-cross", J.root), cv = $("#j-canvas", J.root), cs = cv.getBoundingClientRect().width / COLS;
  cross.style.display = "block"; cross.style.left = (rc[1] + 0.5) * cs + "px"; cross.style.top = (ROWS - 1 - rc[0] + 0.5) * cs + "px";
  el.innerHTML = `<h4>${icon("locate-fixed", "sm")}Celda ${rc[0] + 1}, ${rc[1] + 1} · ${esc(t.lats[rc[0]].toFixed(3).replace(".", ","))}, ${esc(t.lons[rc[1]].toFixed(3).replace(".", ","))}</h4>
    <div class="g"><span class="hd">Variable</span><span class="hd">Modelo 3 km</span><span class="hd">GFS 27 km</span>
      <span>Temperatura</span><span><b>${fmt(a.T)}</b> °C</span><span>${fmt(g.T)} °C</span>
      <span>Temperatura (K)</span><span>${fmt(a.K, 2)}</span><span>${fmt(g.K, 2)}</span>
      <span>Humedad</span><span><b>${fmt(a.rh, 0)}</b> %</span><span>${fmt(g.rh, 0)} %</span>
      <span>Viento</span><span><b>${fmt(a.w)}</b> m/s</span><span>${fmt(g.w)} m/s</span>
      <span>Viento (km/h)</span><span>${fmt(a.kmh, 0)}</span><span>${fmt(g.kmh, 0)}</span>
      <span>VPD</span><span>${fmt(a.vpd, 2)} kPa</span><span>${fmt(g.vpd, 2)} kPa</span></div>
    <div class="g" style="margin-top:4px"><span>Altitud (DEM)</span><span><b>${fmtInt(t.dem[k])}</b> m</span><span></span><span>Relieve (TPI 21 km)</span><span>${fmtInt(t.tpi[k])} m</span><span></span></div>
    <div class="delta">Delta térmico modelo − GFS: <b>${dT > 0 ? "+" : ""}${fmt(dT)} °C</b> ${Math.abs(dT) >= 2 ? (dT < 0 ? "· el modelo ve más frío que el GFS" : "· el modelo ve más cálido que el GFS") : ""}</div>`;
}

// ---------------------------------------------------------------- inferencia en vivo
async function runLive() {
  const btn = $("#j-live", J.root), res = $("#j-live-res", J.root);
  btn.disabled = true; res.className = "live__res on"; const t0 = performance.now();
  let raf; const tick = () => { res.innerHTML = `<div class="live__ms num">${Math.round(performance.now() - t0)} <small>ms · consultando…</small></div>`; raf = requestAnimationFrame(tick); }; tick();
  try {
    const r = await postJSON("/api/predict-live", { district: state.district, cell: state.cell || undefined });
    cancelAnimationFrame(raf);
    const rtt = performance.now() - t0, st = r.stages, tot = (st.ingest_ms || 0) + st.inference_ms + st.postprocess_ms || 1;
    const seg = (v, c) => (v ? `<i class="${c}" style="flex:${v / tot}"></i>` : "");
    const pre = r.kind === "precalculado", sim = r.kind === "simulado", sto = r.stored || {};
    const srcTxt = esc(r.source) + (sim ? " (no es una predicción real)" : "");
    const orig = pre ? `<dt>Corrida del modelo</dt><dd>${esc(sto.issued_peru || "")} (Perú) · ${fmt(sto.infer_sec, 1)} s en ${esc(sto.device || "GPU")}</dd>
        <dt>Modelo</dt><dd>${esc(sto.model || "")} · ${fmtInt(sto.checkpoints || 0)} redes · Kaggle ${esc(sto.kaggle_score != null ? sto.kaggle_score : "")}</dd>
        <dt>Archivo del pronóstico</dt><dd>${esc(sto.origin || "incluido en la app")}</dd>` : "";
    res.innerHTML = `<div class="live__ms num">${fmt(r.latency_ms, 0)} <small>ms en el servidor · ${fmt(rtt, 0)} ms ida y vuelta</small></div>
      <div class="stagebar" role="img" aria-label="Etapas">${seg(st.ingest_ms, "a")}${seg(st.inference_ms, "b")}${seg(st.postprocess_ms, "c")}</div>
      <dl class="kvs"><dt>Fuente</dt><dd>${srcTxt}</dd>
        <dt>Proveedor</dt><dd>${esc(r.provider)} · ${esc(r.kind)}</dd>${orig}
        <dt>Descarga GFS</dt><dd>${st.ingest_ms == null ? (pre ? "Hecha al generar el snapshot" : "No aplica (simulador)") : fmt(st.ingest_ms, 0) + " ms"}</dd>
        <dt>${pre ? "Lectura del pronóstico" : "Inferencia"}</dt><dd>${fmt(st.inference_ms, 0)} ms</dd><dt>Motor agronómico</dt><dd>${fmt(st.postprocess_ms, 0)} ms</dd>
        <dt>Entrada → salida</dt><dd>${esc(r.input_shape.join("×"))} → ${esc(r.output_shape.join("×"))} (${fmtInt(r.n_cells)} celdas)</dd>
        <dt>Resultado</dt><dd>${esc(r.summary.district)}: mínima ${fmt(r.summary.tonight_tmin_c)} °C · ${esc(r.summary.level)}</dd></dl>
      <p class="small muted">${esc(r.honesty)}</p>`;
    J.cache.clear(); J.ctx.refresh(true); load(J.hour);
  } catch (e) { cancelAnimationFrame(raf); res.innerHTML = `<div class="errbox">${esc(e.offline ? "Sin conexión con el servidor." : e.message)}</div>`; }
  btn.disabled = false;
}

// ---------------------------------------------------------------- consultas de voz de demostración
async function answerFor(kind) {
  const need = async (k, path, p) => state.data[k] || (state.data[k] = (await getJSON(path, p)).data);
  const p = { district: state.district, cell: state.cell?.join(","), crop: state.crop };
  if (kind === "helar") { const h = await need("home", "/api/home", p); return h.voice.es; }
  if (kind === "sembrar") { const s = await need("sowing", "/api/sowing/advice", p); return `${s.decision.headline}. ${s.decision.detail}`; }
  const h = await need("home", "/api/home", p), b = h.labores.fumigation.best;
  return b ? `Para fumigar, lo mejor es ${b.label.toLowerCase().replace(" de ", " entre las ").replace(" a ", " y las ")}, con viento suave de hasta ${fmtInt(b.wind_max_kmh)} kilómetros por hora. Con más de 15 no conviene.` : "Hoy no conviene fumigar: el viento pasa de 15 kilómetros por hora en las horas útiles.";
}
const QUERIES = [
  { id: "helar", q: "¿Va a helar esta noche?", ic: "snowflake" },
  { id: "sembrar", q: "¿Puedo sembrar hoy?", ic: "sprout" },
  { id: "fumigar", q: "¿Cuándo puedo fumigar?", ic: "spray-can" },
];

export async function mountJury(root, ctx) {
  J.ctx = ctx; J.root = root;
  if (!root.dataset.mounted) {
    root.innerHTML = markup(); root.dataset.mounted = "1";
    $("#j-back", root).addEventListener("click", () => ctx.setMode("chacra"));
    $$("[data-v]", root).forEach((b) => b.addEventListener("click", () => { J.v = b.dataset.v; $$("[data-v]", root).forEach((x) => x.setAttribute("aria-pressed", String(x === b))); draw(); inspector(J.sel); }));
    const cv = $("#j-cv", root), cvs = $("#j-canvas", root), hd = $("#j-handle", root);
    const setSplit = (clientX) => { const r = cv.getBoundingClientRect(); J.split = clamp((clientX - r.left) / r.width, 0.03, 0.97); draw(); };
    hd.addEventListener("pointerdown", (e) => { hd.setPointerCapture(e.pointerId); const mv = (ev) => setSplit(ev.clientX), up = () => { hd.removeEventListener("pointermove", mv); hd.removeEventListener("pointerup", up); }; hd.addEventListener("pointermove", mv); hd.addEventListener("pointerup", up); e.preventDefault(); });
    hd.addEventListener("keydown", (e) => { const k = { ArrowLeft: -0.03, ArrowRight: 0.03, Home: -1, End: 1 }[e.key]; if (k === undefined) return; e.preventDefault(); J.split = clamp(Math.abs(k) === 1 ? (k < 0 ? 0.03 : 0.97) : J.split + k, 0.03, 0.97); draw(); });
    const onMove = (e) => { J.sel = cellFromPointer(e); inspector(J.sel); draw(); };
    cvs.addEventListener("pointermove", (e) => { if (e.pointerType === "mouse") onMove(e); }); cvs.addEventListener("pointerdown", onMove);
    new ResizeObserver(() => draw()).observe(cv);
    $("#j-now", root).addEventListener("click", () => load(J.data?.now_idx ?? null));
    $("#j-pico", root).addEventListener("click", () => load(J.data?.pico_idx ?? null));
    $("#j-live", root).addEventListener("click", runLive);
    $("#j-scn", root).addEventListener("change", async (e) => { try { await postJSON("/api/demo/scenario", { scenario: e.target.value }); J.cache.clear(); ctx.toast("Escenario aplicado: " + e.target.selectedOptions[0].text); await ctx.refresh(true); load(J.hour); } catch (er) { ctx.toast(er.message); } });
    $("#j-gps-go", root).addEventListener("click", () => { const d = state.districts.find((x) => x.id === $("#j-gps", root).value); ctx.useCoordinates(d.lat + 0.004, d.lon - 0.004, "GPS simulado").then(() => load(J.hour)); });
    $("#j-vid", root).addEventListener("click", () => { const on = ctx.videoCtl.toggle(); $("#j-vid", root).innerHTML = `${icon(on ? "pause" : "play", "sm")}<span>${on ? "Pausar video" : "Reproducir video"}</span>`; });
    $("#j-off", root).addEventListener("change", async (e) => { await ctx.setForceOffline(e.target.checked); ctx.toast(e.target.checked ? "Sin señal simulada: la app usa los datos guardados." : "Señal restablecida."); });
    const q = $("#j-q", root), ans = $("#j-ans", root);
    q.innerHTML = QUERIES.map((x) => `<button class="q-btn" type="button" data-q="${x.id}">${icon("mic")}<span>${esc(x.q)}</span></button>`).join("");
    $$("button", q).forEach((b) => b.addEventListener("click", async () => {
      const x = QUERIES.find((y) => y.id === b.dataset.q); ans.style.display = "grid";
      ans.innerHTML = `<h4>${icon("mic", "sm")}Pregunta</h4><span>${esc(x.q)}</span>`;
      try { const a = await answerFor(x.id); ans.innerHTML = `<h4>${icon("mic", "sm")}${esc(x.q)}</h4><span>${esc(a)}</span>`; ctx.speakNow(a, "Respuesta de AllpaVoz", { chime: "confirm" }); }
      catch (er) { ans.innerHTML = `<h4>${icon("circle-alert", "sm")}Sin respuesta</h4><span>${esc(er.message)}</span>`; }
    }));
  }
  $("#j-off", root).checked = state.forceOffline;
  const bridge = { onShow: () => load(J.data ? J.hour : null), onData: () => { if (state.mode === "jurado") { const sel = $("#j-scn", root); } },
    // para el modo demo (?demo=1): mover la lupa y olvidar lo guardado al cambiar de escenario
    setSplit: (v) => { J.split = clamp(v, 0.03, 0.97); draw(); }, clearCache: () => { J.cache.clear(); } };
  return bridge;
}
