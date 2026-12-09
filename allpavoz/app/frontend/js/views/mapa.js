import { esc, icon, fmt, fmtInt } from "../util.js";
import { drawRiskMap, cellFromEvent, COLS, ROWS } from "../maprender.js";
import { offlineBanner } from "./common.js";

// Estado del mapa (se conserva al cambiar de pestaña). Hondonadas apagadas por defecto: el mapa se lee mejor.
const ui = { zoom: "zona", basis: "3n", pool: false, sel: null, mode: "riesgo" };
export const mapUI = ui;

function viewFor(loc) {
  if (ui.zoom === "todo") return { r0: 0, r1: ROWS, c0: 0, c1: COLS };
  const S = 29, [ri, ci] = loc.cell;
  const r0 = Math.min(Math.max(ri - 14, 0), ROWS - S), c0 = Math.min(Math.max(ci - 14, 0), COLS - S);
  return { r0, r1: r0 + S, c0, c1: c0 + S };
}
const relief = (t, k) => (t.cold_pool[k] ? "Hondonada: el aire frío se acumula" : t.slope[k] >= 8 ? "Ladera: el aire frío se escurre" : "Terreno poco inclinado");
const riskText = { "-1": "Altitud no ideal para este cultivo", 0: "Protegida", 1: "Con cuidado", 2: "En riesgo de helada" };
const riskKey = { "-1": "fuera", 0: "ok", 1: "warn", 2: "bad" };
const riskIcon = { "-1": "info", 0: "shield-check", 1: "triangle-alert", 2: "snowflake" };

function tempGradient() {  // misma rampa divergente que el mapa (azul = helada, rojo = calor)
  const stops = [[-8, "#1c5cab"], [-4, "#3987e5"], [-1.5, "#9ec5f4"], [0, "#f0efec"], [3, "#f6c7c0"], [9, "#ee8f87"], [18, "#e34948"]];
  return `linear-gradient(90deg,${stops.map(([v, h]) => `${h} ${Math.round(((v + 8) / 26) * 100)}%`).join(",")})`;
}
const nightsN = (t) => +((/(\d+)/.exec(t.basis || "") || [])[1] || 3);
const nightsShort = (t) => (nightsN(t) <= 1 ? "1 noche" : `${nightsN(t)} noches`);
const nightsLong = (t) => (nightsN(t) <= 1 ? "próxima noche" : `peor de ${nightsN(t)} noches`);

const segHtml = (label, key, items, cur) => `<div class="seg seg--sm" role="group" aria-label="${esc(label)}">${items.map(([v, t, title]) =>
  `<button type="button" data-${key}="${v}" aria-pressed="${cur === v}"${title ? ` title="${esc(title)}"` : ""}>${esc(t)}</button>`).join("")}</div>`;

export function renderMapa(root, topo, loc, cropName, { offline, at, onChange, onUse, places }) {
  root._cleanup?.();
  const t = topo;
  // La distancia se mide desde TU chacra (el cuadro elegido), no desde el centro del distrito.
  const distTxt = (z) => (z.distance_km < 1 ? "es tu mismo cuadro" : `${String(z.distance_km).replace(".", ",")} km al ${z.direction} de tu chacra`);
  const zoneHtml = (z, kind, i) => `<li class="zone zone--${kind}"><div class="zone__n zone__n--${kind}" aria-hidden="true">${kind === "safe" ? i + 1 : "ABC"[i]}</div><div><h3>${esc(z.where)}</h3><p>${fmtInt(z.alt_m)} m · mínima ${esc(fmt(z.tmin_c))} °C · ${esc(distTxt(z))}</p><p class="muted small">${esc(z.why)}</p></div></li>`;
  const crop = (t.crop_name || cropName || "").toLowerCase();
  const none = t.nearby_cells === 0;     // ningún cuadro a la altura del cultivo dentro del radio (p. ej. palta en Huaraz)
  const [aLo, aHi] = t.alt_range || [];
  const calm = !none && !!t.no_frost_nearby;     // ningún cuadro cercano baja al daño del cultivo: el ranking solo mide calor
  const safeTitle = calm ? "Zonas más templadas" : t.safe_kind === "protegida" ? "Mejores zonas para sembrar" : "Zonas menos expuestas";
  const forLine = `<p class="small muted" style="margin:-2px 0 6px">Para ${esc(crop)} · hasta ${esc(String(t.radius_km || 18))} km de tu chacra · ${esc(nightsLong(t))}</p>`;
  const noneNote = none ? `<div class="note" style="margin:6px 0 8px">${icon("info")}<p><b>Cerca de tu chacra no hay terreno a la altura de ${esc(crop)}.</b> Se da entre ${esc(fmtInt(aLo))} y ${esc(fmtInt(aHi))} m y no hay cuadros en ese rango a menos de ${esc(String(t.radius_km || 18))} km.</p></div>` : "";
  const calmNote = calm ? `<div class="note" style="margin:6px 0 8px">${icon("shield-check")}<p><b>Estas noches no se espera helada que dañe ${esc(crop)} cerca de ti.</b> Puedes sembrar en cualquier cuadro protegido; estas son solo las zonas más templadas.</p></div>` : "";
  const howHtml = (t.criteria && t.criteria.length)
    ? `<details class="how-details" id="how"><summary>¿Cómo elegimos estas zonas?</summary><ul class="criteria">${t.criteria.map((c) => `<li>${esc(c)}</li>`).join("")}</ul><p class="small muted">Son valores de referencia, no medidos en campo. Confirma con tu técnico agrario (INIA, AgroRural).</p></details>` : "";
  const legendHtml = () => ui.mode === "riesgo"
    ? `<div class="maplegend" aria-label="Leyenda del mapa"><span><i class="sw sw--p"></i>Protegida</span><span><i class="sw sw--c"></i>Con cuidado</span><span><i class="sw sw--r"></i>En riesgo</span><span><i class="sw sw--o"></i>Altitud no ideal</span>${ui.pool ? `<span><i class="sw sw--h"></i>Hondonada</span>` : ""}<span><i class="dotn dotn--safe">1</i><i class="dotn dotn--avoid">A</i>Mejores · evitar</span></div>
       <label class="toggle toggle--sm"><input type="checkbox" id="pool" ${ui.pool ? "checked" : ""}> Resaltar hondonadas: ahí se acumula el aire frío</label>`
    : `<div class="tramp" aria-label="Escala de temperatura"><div class="tramp__bar" style="background:${tempGradient()}"></div><div class="tramp__ticks"><span>−8 °C</span><span>−4</span><span>0</span><span>4</span><span>10</span><span>18 °C</span></div><p class="small muted">La línea azul punteada marca 0 °C: dentro de ella el agua se congela.</p></div>`;
  const capHtml = () => `<b>${ui.mode === "riesgo" ? esc(cropName) : "Mínima de la noche"}</b><span>${esc(nightsLong(t))}</span>`;

  root.innerHTML = `<h1 class="sr" id="t-mapa">Dónde sembrar</h1>
  ${offlineBanner(offline, at)}
  <div class="mapctl">
    ${segHtml("Qué mostrar en el mapa", "mode", [["riesgo", "Riesgo de helada"], ["frio", "Temperatura mínima"]], ui.mode)}
    <div class="mapctl__row">
      ${segHtml("Tamaño del mapa", "zoom", [["zona", "Mi zona", "Acerca el mapa a tu chacra"], ["todo", "Todo", "Muestra todo el Callejón de Huaylas"]], ui.zoom)}
      ${segHtml("Cuántas noches mirar", "basis", [["3n", nightsShort(t), "Usa la noche más fría de las próximas noches"], ["hoy", "Hoy", "Solo la noche que viene"]], ui.basis)}
    </div>
  </div>
  <div class="mapwrap"><canvas id="map" role="img" aria-label="Mapa del Callejón de Huaylas. Debajo hay listas con las mejores y peores zonas."></canvas>
    <div class="mapcap" id="mapcap">${capHtml()}</div></div>
  <div id="maplegend" class="maplegend-wrap">${legendHtml()}</div>
  <section class="card" aria-labelledby="h-cell"><div class="card__head"><h2 id="h-cell">${icon("locate-fixed")}Toca el mapa para ver una chacra</h2></div><div id="cellinfo" class="cellinfo">
    <p class="muted">${icon("hand-helping", "sm")} Toca cualquier lugar del mapa: te digo la altitud, la mínima esperada y si conviene sembrar ahí.</p></div></section>
  ${t.plan_b ? `<section class="planb"><div class="alert__ic">${icon("navigation", "lg")}</div><div><h2>Plan B cerca de ti</h2><p>${esc(String(t.plan_b.distance_km).replace(".", ","))} km al ${esc(t.plan_b.direction)} (${fmtInt(t.plan_b.alt_m)} m). ${esc(t.plan_b.reason)}</p><div class="meta"><span>${icon("sun", "sm")}${esc(fmt(t.plan_b.gain_c))} °C menos frío</span></div></div></section>` : ""}
  <section class="card" aria-labelledby="h-safe"><div class="card__head"><h2 id="h-safe">${icon("badge-check")}${safeTitle}</h2></div>
    ${forLine}${calmNote}${noneNote}
    ${t.safe.length ? `<ul>${t.safe.map((z, i) => zoneHtml(z, "safe", i)).join("")}</ul>` : (none ? "" : `<p class="muted">No hay zonas buenas cerca para ${esc(crop)}. Mejor espera unos días.</p>`)}
    ${t.safe_kind === "menos_expuesta" && t.safe.length ? `<p class="small muted">Ninguna zona está del todo protegida estas noches. Estas son las menos frías.</p>` : ""}
    ${howHtml}</section>
  <section class="card" aria-labelledby="h-avoid"><div class="card__head"><h2 id="h-avoid">${icon("triangle-alert")}Zonas que conviene evitar</h2></div>
    ${t.avoid.length ? `<ul>${t.avoid.map((z, i) => zoneHtml(z, "avoid", i)).join("")}</ul>` : `<p class="muted">${none ? `No hay cuadros a la altura de ${esc(crop)} cerca de tu chacra.` : calm ? `Ningún cuadro cercano baja al límite de ${esc(crop)} estas noches.` : "No hay zonas de riesgo marcadas cerca."}</p>`}</section>
  <div class="note">${icon("info")}<p>Cada cuadro del mapa mide 3 km por 3 km. El relieve fino de tu chacra puede cambiar la temperatura unos grados.</p></div>`;

  const canvas = root.querySelector("#map"), info = root.querySelector("#cellinfo");
  const dem = Float32Array.from(t.dem), risk = Int8Array.from(t.risk), pool = Uint8Array.from(t.cold_pool);
  const home = { cell: loc.district_cell || loc.cell, name: loc.district };
  const tmin = Float32Array.from(t.tmin);
  const zones = [...t.safe.map((z, i) => ({ cell: z.cell, kind: "safe", n: i + 1 })), ...t.avoid.map((z, i) => ({ cell: z.cell, kind: "avoid", n: "ABC"[i] }))];
  const dLat = Math.abs(t.lats[t.lats.length - 1] - t.lats[0]) / (t.lats.length - 1);
  const kmCell = dLat * 111.19;
  let meta, lastW = 0;
  const draw = () => {
    const cap = root.querySelector("#mapcap"), reserve = cap ? [[cap.offsetLeft - 2, cap.offsetTop - 2, cap.offsetLeft + cap.offsetWidth + 4, cap.offsetTop + cap.offsetHeight + 4]] : [];
    meta = drawRiskMap(canvas, { dem, risk, tmin, mode: ui.mode, coldPool: pool, showPool: ui.pool, view: viewFor(loc), cell: loc.cell, sel: ui.sel, home, places, zones, kmCell, reserve });
    lastW = meta.cssW;
  };
  draw();
  const ro = new ResizeObserver(() => { const w = canvas.parentElement.getBoundingClientRect().width; if (Math.abs(w - lastW) > 1) draw(); });
  ro.observe(canvas.parentElement);
  root._cleanup = () => ro.disconnect();

  const showCell = ([r, c]) => {
    const k = r * COLS + c, rk = risk[k];
    info.innerHTML = `<div class="cellverdict cellverdict--${riskKey[rk]}">${icon(riskIcon[rk])}<div><b>${esc(riskText[rk])}</b><span>para ${esc(cropName.toLowerCase())} · mínima ${esc(fmt(t.tmin[k]))} °C</span></div></div>
      <div class="row"><span>Altitud</span><b class="num">${fmtInt(dem[k])} m</b></div>
      <div class="row"><span>Relieve</span><b style="text-align:right">${esc(relief(t, k))}</b></div>
      <div class="row"><span>Coordenadas</span><b class="num">${esc(t.lats[r].toFixed(3).replace(".", ","))}, ${esc(t.lons[c].toFixed(3).replace(".", ","))}</b></div>
      <button class="btn btn--primary btn--block" type="button" id="use-cell" style="margin-top:8px">${icon("locate-fixed", "sm")}Usar como mi chacra</button>`;
    info.querySelector("#use-cell").addEventListener("click", () => onUse(ui.sel));
  };
  if (ui.sel) showCell(ui.sel);
  canvas.addEventListener("pointerdown", (e) => {
    const [r, c] = cellFromEvent(e, canvas, meta);
    ui.sel = [r, c]; draw(); showCell(ui.sel);
  });

  // Los botones cambian el mapa en el sitio (sin recargar la vista); solo "noches" pide datos nuevos.
  const sync = () => {
    root.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === ui.mode)));
    root.querySelectorAll("[data-zoom]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.zoom === ui.zoom)));
    root.querySelector("#mapcap").innerHTML = capHtml();
    root.querySelector("#maplegend").innerHTML = legendHtml();
    bindPool();
  };
  const bindPool = () => root.querySelector("#pool")?.addEventListener("change", (e) => { ui.pool = e.target.checked; sync(); draw(); });
  bindPool();
  root.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => { ui.mode = b.dataset.mode; sync(); draw(); }));
  root.querySelectorAll("[data-zoom]").forEach((b) => b.addEventListener("click", () => { ui.zoom = b.dataset.zoom; sync(); draw(); }));
  root.querySelectorAll("[data-basis]").forEach((b) => b.addEventListener("click", () => {
    if (ui.basis === b.dataset.basis) return;
    ui.basis = b.dataset.basis;
    root.querySelectorAll("[data-basis]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    onChange(true);
  }));
}
