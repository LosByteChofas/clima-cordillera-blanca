// AllpaVoz 3K - arranque, navegación, datos y voz (Modo Chacra) + puente con la Vista Jurado.
import { state, on, emit, save, district, cropId } from "./state.js";
import { getJSON, postJSON, queue, net, setOffline } from "./api.js";
import * as Audio from "./audio.js";
import { $, $$, esc, icon, loadSprite, fmtInt } from "./util.js";
import { heroHoy, renderHoy } from "./views/hoy.js";
import { heroSimple, renderSembrar } from "./views/sembrar.js";
import { renderMapa, mapUI } from "./views/mapa.js";
import { renderComunidad } from "./views/comunidad.js";
import { downloadICS, googleCalendarURL } from "./reminders.js";
import { initInstall } from "./install.js";
import { skeleton, errorBox } from "./views/common.js";

const TITLES = {
  sembrar: ["Sembrar", "¿Cuándo es seguro sembrar?"],
  mapa: ["Dónde sembrar", "Zonas protegidas y zonas de riesgo"],
  comunidad: ["Comunidad", "Avisos de tu zona y boletín de radio"],
};
const TABS = ["hoy", "sembrar", "mapa", "comunidad"];
const dirty = new Set(TABS);       // vistas que necesitan volver a dibujarse
let juryMod = null;

const cellParam = () => (state.cell ? state.cell.join(",") : null);
const uid = () => (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2));
// Un aviso por teléfono: el identificador queda fijo en este teléfono y el servidor cuenta uno por distrito en 24 h (repetir no suma; cambiar de respuesta reemplaza).
const deviceId = () => { try { let d = localStorage.getItem("apv1:dev"); if (!d) { d = uid(); localStorage.setItem("apv1:dev", d); } return d; } catch { return "tmp-" + uid(); } };
const rememberVote = (obs) => { try { localStorage.setItem("apv1:vote", JSON.stringify({ d: state.district, o: obs, t: Date.now() })); } catch { /* sin almacenamiento */ } };
const lastVote = () => { try { const v = JSON.parse(localStorage.getItem("apv1:vote")); return v && v.d === state.district && Date.now() - v.t < 24 * 3600e3 ? v.o : null; } catch { return null; } };

// ------------------------------------------------------------------ avisos breves
let toastT;
export function toast(msg, ms = 3400) {
  const el = $("#toast"); el.innerHTML = `${icon("info", "sm")}<span>${esc(msg)}</span>`; el.classList.add("on");
  clearTimeout(toastT); toastT = setTimeout(() => el.classList.remove("on"), ms);
}

// ------------------------------------------------------------------ video ambiental
const video = { el: null, paused: false };
function initVideo() {
  const v = $("#hero-video"), hero = $("#hero");
  video.el = v; v.muted = true; v.defaultMuted = true;
  const conn = navigator.connection || {};
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const saver = conn.saveData || ["slow-2g", "2g"].includes(conn.effectiveType);
  if (reduce || saver) { hero.classList.add("no-video"); video.paused = true; return; }
  const light = ["3g"].includes(conn.effectiveType);
  v.addEventListener("canplay", () => { v.classList.add("is-ready"); }, { once: true });
  v.addEventListener("error", () => hero.classList.add("no-video"), { once: true });
  v.src = light ? "assets/laguna-fondo-ligero.mp4" : "assets/laguna-fondo.mp4";
  v.load();
  v.play?.().catch(() => { /* el navegador puede diferir la reproducción: queda el póster */ });
}
export const videoCtl = {
  get playing() { return !!video.el && !video.el.paused && !$("#hero").classList.contains("no-video"); },
  toggle() {
    const v = video.el; if (!v || $("#hero").classList.contains("no-video")) return false;
    if (v.paused) { v.play().catch(() => {}); video.paused = false; } else { v.pause(); video.paused = true; }
    return !v.paused;
  },
};

// ------------------------------------------------------------------ ubicación
function setLoc(loc) { state.loc = loc; }
async function loadCatalog() {
  const r = await getJSON("/api/districts");
  state.districts = r.data.districts; state.crops = r.data.crops;
  if (!state.districts.find((d) => d.id === state.district)) state.district = "huaraz";
}
export function setDistrict(id, cell = null, keepCrop = false) {
  state.district = id; state.cell = cell; if (!keepCrop) state.crop = null; save();
  state.data = {}; TABS.forEach((t) => dirty.add(t));
  return refresh();
}
export function setCell(cell) { state.cell = cell; save(); state.data = {}; TABS.forEach((t) => dirty.add(t)); return refresh(); }

const haversine = (a, b, c, d) => { const r = (x) => (x * Math.PI) / 180, dl = r(d - b), dp = r(c - a); const h = Math.sin(dp / 2) ** 2 + Math.cos(r(a)) * Math.cos(r(c)) * Math.sin(dl / 2) ** 2; return 12742 * Math.asin(Math.sqrt(h)); };
export async function useCoordinates(lat, lon, label) {
  // Solo se usa en el dispositivo: la posición no se envía a ningún lado más que como número de celda
  let nearest = state.districts[0], best = 1e9;
  for (const d of state.districts) { const k = haversine(lat, lon, d.lat, d.lon); if (k < best) { best = k; nearest = d; } }
  if (best > 60) { toast("Estás fuera del Callejón de Huaylas. Mostramos " + nearest.name + "."); return setDistrict(nearest.id); }
  let cell = null;
  const g = state.grid;
  if (g) {
    const i = g.lats.reduce((m, v, k) => (Math.abs(v - lat) < Math.abs(g.lats[m] - lat) ? k : m), 0);
    const j = g.lons.reduce((m, v, k) => (Math.abs(v - lon) < Math.abs(g.lons[m] - lon) ? k : m), 0);
    cell = [i, j];
  }
  state.gps = true;
  toast(`${label || "Ubicación"}: usamos el cuadro de 3 km más cercano, cerca de ${nearest.name}.`);
  return setDistrict(nearest.id, cell);
}
function askGps() {
  if (!navigator.geolocation) return toast("Este teléfono no permite usar la ubicación.");
  navigator.geolocation.getCurrentPosition((p) => { closeSheet(); useCoordinates(p.coords.latitude, p.coords.longitude, "Tu ubicación"); },
    () => toast("No pudimos ver tu ubicación. Elige tu distrito en la lista."), { enableHighAccuracy: false, timeout: 8000, maximumAge: 600000 });
}

// ------------------------------------------------------------------ hoja de selección
let lastFocus = null;
export function openSheet(html) {
  lastFocus = document.activeElement;
  $("#sheet").innerHTML = html; $("#sheetwrap").classList.add("on");
  const f = $("#sheet").querySelector("button"); f?.focus();
}
export function closeSheet() { $("#sheetwrap").classList.remove("on"); lastFocus?.focus?.(); }
function openLocation() {
  openSheet(`<div class="sheet__grab"></div><h2 id="sheet-title">¿Dónde está tu chacra?</h2>
    <p class="muted small">Elige tu distrito o usa el GPS. Tu ubicación no sale del teléfono.</p>
    <div class="dlist">${state.districts.map((d) => `<button class="dopt" type="button" data-d="${d.id}" aria-pressed="${d.id === state.district}">${icon("map-pin")}<div><b>${esc(d.name)}</b><span>${fmtInt(d.alt_m)} m de altitud</span></div></button>`).join("")}</div>
    <button class="btn btn--primary btn--block" type="button" id="sh-gps">${icon("navigation", "sm")}Usar mi ubicación</button>
    <button class="btn btn--ghost btn--block" type="button" id="sh-close" style="margin-top:8px">Cerrar</button>`);
  $$("#sheet [data-d]").forEach((b) => b.addEventListener("click", () => { closeSheet(); setDistrict(b.dataset.d); }));
  $("#sh-gps").addEventListener("click", askGps);
  $("#sh-close").addEventListener("click", closeSheet);
}

// ------------------------------------------------------------------ carga de datos
async function load(key, path, params, cache = true) {
  const r = await getJSON(path, params, { cache });
  state.data[key] = r.data; state.meta[key] = { cached: r.cached, at: r.at };
  if (r.data.location) setLoc(r.data.location);
  if (r.data.source) updateChips(r.data.source);
  return r.data;
}
const loaders = {
  home: () => load("home", "/api/home", { district: state.district, cell: cellParam(), crop: state.crop }),
  sowing: () => load("sowing", "/api/sowing/advice", { district: state.district, cell: cellParam(), crop: state.crop }),
  topo: () => load("topo", "/api/topography", { district: state.district, cell: cellParam(), crop: state.crop, night: mapUI.basis === "hoy" ? 0 : null }).then((t) => { state.grid = { lats: t.lats, lons: t.lons }; return t; }),
  bulletin: () => load("bulletin", "/api/radio/bulletin", { district: state.district, crop: state.crop }),
  community: () => load("community", "/api/community/summary", { district: state.district }),
  crops: () => load("crops", "/api/crops/overview", { district: state.district, cell: cellParam() }),
};
const MES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"];
function issuedText(t) {  // "2026-11-29 18:52" -> "29 de noviembre, 6:52 p. m."
  const m = /^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})/.exec(t || "");
  if (!m) return t || "";
  const h = +m[4];
  return `${+m[3]} de ${MES[+m[2] - 1]}, ${h % 12 || 12}:${m[5]} ${h < 12 ? "a. m." : "p. m."}`;
}
function updateChips(src) {
  const chip = $("#chip-demo"), note = $("#srcnote");
  const sim = src.kind === "simulado", stale = !!src.stale;
  // Real y al día: sin aviso. Archivo caducado o simulación: aviso visible (nunca se esconde de qué fecha es el dato).
  chip.hidden = !(sim || stale);
  chip.textContent = sim ? "Simulación" : "Archivo";
  chip.title = src.detail;
  if (sim) note.innerHTML = "<b>Simulación para probar la app.</b> No es el pronóstico real. Vuelve al pronóstico real desde la Vista Jurado.";
  else if (stale) note.innerHTML = `<b>Pronóstico del ${esc(issuedText(src.issued_peru))} (hora de Perú).</b> Es el último que tiene la app, no el de hoy. Todo lo de abajo habla de esa fecha.`;
  note.hidden = !(sim || stale);
}
on("offline", (v) => { $("#chip-off").hidden = !v; TABS.forEach((t) => dirty.add(t)); });

async function ensure(tab) {
  const need = { hoy: ["home"], sembrar: ["sowing"], mapa: ["topo"], comunidad: ["bulletin", "community"] }[tab];
  const miss = need.filter((k) => !state.data[k]);
  // "Mis cultivos" es un extra de Hoy: si falla, la pantalla igual se muestra
  const extra = tab === "hoy" && !state.data.crops ? [loaders.crops().catch(() => null)] : [];
  if (miss.length || extra.length) await Promise.all([...miss.map((k) => loaders[k]()), ...extra]);
}

let prefetchT;
function prefetchOthers() {
  // guarda en segundo plano lo de las otras pestañas: así "Sin señal" siempre tiene datos para el lugar elegido
  clearTimeout(prefetchT);
  prefetchT = setTimeout(() => TABS.filter((t) => t !== state.tab).forEach((t) => ensure(t).catch(() => {})), 900);
}
export async function refresh(force = true) {
  if (force) state.data = {};
  TABS.forEach((t) => dirty.add(t));
  await show(state.tab);
  prefetchOthers();
}

// ------------------------------------------------------------------ hero y vistas
function renderHero() {
  const hero = $("#hero"), body = $("#hero-body"), tab = state.tab, loc = state.loc || locFallback();
  hero.dataset.compact = tab === "hoy" ? "false" : "true";
  if (!loc) { body.innerHTML = ""; return; }
  if (tab === "hoy") {
    body.innerHTML = state.data.home ? heroHoy(state.data.home, loc) : `<button class="hero__loc" type="button" id="btn-loc">${icon("map-pin", "sm")}<b>${esc(loc.district)}</b>${icon("chevron-down", "sm")}</button><div class="verdict"><div class="sk" style="height:72px;width:60%;opacity:.25"></div></div>`;
  } else {
    body.innerHTML = heroSimple(TITLES[tab][0], TITLES[tab][1], loc);
  }
  $("#btn-loc")?.addEventListener("click", openLocation);
  $("#btn-listen")?.addEventListener("click", () => listenHome());
  $("#btn-todo")?.addEventListener("click", () => $("#sec-todo")?.scrollIntoView({ behavior: "smooth", block: "start" }));
}
function locFallback() { const d = district(); return d ? { district: d.name, cell_alt_m: d.cell_alt_m, cell: d.cell } : null; }

function viewEl(tab) { return $("#view-" + tab); }
function showError(tab, e) {
  const el = viewEl(tab);
  el.innerHTML = `<h1 class="sr">Error</h1>${errorBox(e.offline ? "Sin señal y sin datos guardados todavía. Conéctate una vez para guardar el pronóstico." : e.message)}<button class="btn btn--primary btn--block" type="button" data-retry>${icon("activity", "sm")}Reintentar</button>`;
  el.querySelector("[data-retry]").addEventListener("click", () => refresh(true));
}

async function draw(tab) {
  const el = viewEl(tab);
  const meta = (k) => state.meta[k] || {};
  if (tab === "hoy") renderHoy(el, state.data.home, { offline: state.offline, at: net.stamp || meta("home").at, crops: state.data.crops?.crops, currentCrop: state.data.home.crop?.id || cropId(), onShare: shareAviso, onRemind: remindMe, onPick: pickCrop });
  else if (tab === "sembrar") {
    renderSembrar(el, state.data.sowing, state.crops, state.data.sowing.crop.id, { offline: state.offline, at: net.stamp });
    $$("[data-crop]", el).forEach((b) => b.addEventListener("click", async () => { Audio.tone("tap"); state.crop = b.dataset.crop; save(); state.data.sowing = null; state.data.topo = null; state.data.home = null; state.data.bulletin = null; ["sembrar", "mapa", "hoy", "comunidad"].forEach((t) => dirty.add(t)); await show("sembrar"); prefetchOthers(); }));
    $("#btn-listen-sow", el)?.addEventListener("click", () => speakNow([state.data.sowing.voice.es], "Consejo de siembra", { chime: "confirm" }));
    $("#btn-pb-map", el)?.addEventListener("click", () => setTab("mapa"));
  } else if (tab === "mapa") {
    const t = state.data.topo;
    renderMapa(el, t, { ...(state.loc || locFallback()), district_cell: district()?.cell }, state.data.sowing?.crop?.name || (state.crops.find((c) => c.id === cropId())?.name || ""), {
      offline: state.offline, at: net.stamp, places: state.districts.map((d) => ({ cell: d.cell, name: d.name })),
      onChange: async (reload) => { if (reload) { state.data.topo = null; } dirty.add("mapa"); await show("mapa"); },
      onUse: async (cell) => {
        Audio.tone("confirm");
        // Si el cuadro queda más cerca de otro distrito, pasamos a ese distrito (nombre, avisos y boletín correctos) y se conserva el cultivo.
        const g = state.grid; let target = null, best = 1e9;
        if (g) { for (const d of state.districts) { const k = haversine(g.lats[cell[0]], g.lons[cell[1]], d.lat, d.lon); if (k < best) { best = k; target = d; } } }
        if (target && target.id !== state.district) { toast(`Listo: ahora el pronóstico es para ese cuadro. El distrito más cercano es ${target.name}.`); await setDistrict(target.id, cell, true); }
        else { toast("Listo: ahora el pronóstico es para ese cuadro."); await setCell(cell); }
      },
    });
  } else if (tab === "comunidad") {
    renderComunidad(el, { bulletin: state.data.bulletin, community: state.data.community, lang: state.lang, queued: queue.all().length, mine: lastVote() }, state.loc || locFallback() || {}, {
      offline: state.offline, at: net.stamp,
      onConfirm: confirm, onLang: (l) => { state.lang = l; save(); draw("comunidad"); },
      onListen: (sents, lang) => speakBulletin(sents, lang),
      onCopy: copyText, onShare: (t) => window.open("https://wa.me/?text=" + encodeURIComponent(t), "_blank", "noopener"), onDownload: downloadBulletin,
    });
  }
  dirty.delete(tab);
}

async function show(tab) {
  const el = viewEl(tab);
  if (dirty.has(tab) || !el.dataset.ok) {
    if (!el.dataset.ok) el.innerHTML = `<h1 class="sr">Cargando</h1>${skeleton(3)}`;
    renderHero();
    try { await ensure(tab); await draw(tab); el.dataset.ok = "1"; } catch (e) { showError(tab, e); }
  }
  renderHero();
  $$("[data-view]").forEach((v) => { v.hidden = v.dataset.view !== tab; });
  juryBridge?.onData?.();
}

export function setTab(tab, focus = true) {
  if (!TABS.includes(tab)) tab = "hoy";
  Audio.unlock();
  state.tab = tab; save();
  $$(".tab").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  $("#scroller").scrollTop = 0;
  show(tab).then(() => { if (focus) $("#main").focus({ preventScroll: true }); });
}

// ------------------------------------------------------------------ voz
export function speakNow(sentences, label, opts = {}) { Audio.unlock(); return Audio.speak(sentences, { label, ...opts }); }
function listenHome() {
  const h = state.data.home; if (!h) return;
  Audio.unlock();
  speakNow(Audio.splitSentences(h.voice.es), "Aviso de hoy", { chime: h.tonight.sev >= 2 ? "alert" : "confirm" });
}
function speakBulletin(sentences, lang) {
  Audio.unlock();
  const root = $("#bulletin");
  root?.classList.add("is-speaking");
  Audio.speak(lang === "qu" ? sentences.map((s) => s.replace(/3K/g, "tres ka")) : sentences, {
    label: lang === "qu" ? "Boletín en quechua (lectura aproximada)" : "Boletín de radio", lang: "es", rate: lang === "qu" ? 0.8 : 0.95, chime: "radio", approx: lang === "qu",
    onSentence: (i) => { $$("#bulletin p").forEach((p) => p.classList.toggle("on", Number(p.dataset.i) === i)); if (i < 0) root?.classList.remove("is-speaking"); },
  });
}
Audio.setCaptionHandler((c) => {
  const el = $("#caption");
  if (!c.active) { el.classList.remove("on"); $$("#bulletin p").forEach((p) => p.classList.remove("on")); return; }
  el.classList.add("on");
  $("#caption-label").innerHTML = `${icon(c.mode === "voz" ? "volume-2" : "message-circle", "sm")}${esc(c.label || "AllpaVoz")}${c.mode === "texto" ? " · sin voz en este teléfono: lee el texto" : c.approx ? " · lectura aproximada" : ""}`;
  $("#caption-text").textContent = c.text;
  $("#caption-prog").innerHTML = Array.from({ length: c.n }, (_, k) => `<i class="${k <= c.i ? "on" : ""}"></i>`).join("");
});
$("#caption-stop").addEventListener("click", () => Audio.stop());

// ------------------------------------------------------------------ comunidad / compartir
async function confirm(obs) {
  Audio.unlock();
  const body = { district: state.district, observation: obs, crop: cropId(), client_id: deviceId(), created_at_client: new Date().toISOString() };
  if (state.cell) body.cell = state.cell;
  const msg = $("#confirm-msg");
  try {
    const r = await postJSON("/api/community/confirm", body);
    rememberVote(obs); Audio.tone("confirm"); if (msg) msg.textContent = r.message;
    state.data.community = null; await loaders.community(); state.data.bulletin = null; await loaders.bulletin().catch(() => {}); draw("comunidad");
    const m2 = $("#confirm-msg"); if (m2) m2.textContent = r.message;
    $$("[data-obs]").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.obs === obs)));
  } catch (e) {
    if (e.offline) {
      queue.push(body); rememberVote(obs); Audio.tone("confirm");
      if (msg) msg.innerHTML = `${icon("clock", "sm")} Guardado en tu teléfono. Se enviará cuando haya señal.`;
    } else toast(e.message || "No se pudo enviar el aviso.");
  }
}
async function shareAviso(h) {
  const text = `${h.share_text}\n${location.origin}${location.pathname}`;
  if (navigator.share) {
    try { await navigator.share({ text }); return; } catch (e) { if (e?.name === "AbortError") return; }
  }
  window.open("https://wa.me/?text=" + encodeURIComponent(text), "_blank", "noopener");
  toast("Se abrió WhatsApp con tu aviso. Elige a quién enviarlo.");
}
function remindMe(list, h) {
  if (!list.length) return toast("No hay recordatorios pendientes para agregar.");
  Audio.unlock(); Audio.tone("confirm");
  const place = h.location?.district || state.loc?.district || "";
  if (list.length === 1) {
    window.open(googleCalendarURL(list[0], { place }), "_blank", "noopener");
    return toast("Se abrió tu calendario con el recordatorio listo. Elige el calendario y toca Guardar.", 4600);
  }
  downloadICS(list, { place, name: "recordatorios-allpavoz" });
  toast(`Listo: ${list.length} recordatorios en un archivo. Ábrelo para guardarlos en tu calendario.`, 4600);
}
async function pickCrop(id) {
  Audio.tone("tap");
  state.crop = id; save();
  state.data.sowing = null; state.data.topo = null; state.data.home = null; state.data.bulletin = null;
  TABS.forEach((t) => dirty.add(t));
  await setTab("sembrar");
}
async function copyText(t) {
  try { await navigator.clipboard.writeText(t); }
  catch { const a = document.createElement("textarea"); a.value = t; a.style.position = "fixed"; a.style.opacity = "0"; document.body.appendChild(a); a.select(); try { document.execCommand("copy"); } catch { /* ignorar */ } a.remove(); }
  Audio.tone("confirm"); toast("Copiado. Pégalo en WhatsApp.");
}
function downloadBulletin(b, lang) {
  const text = `${b.title}\n${b.date_peru}\n\n${(lang === "qu" ? b.sentences_qu : b.sentences_es).join("\n")}\n\n${lang === "qu" ? b.qu_disclaimer + "\n" : ""}AllpaVoz 3K`;
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  const a = document.createElement("a"); a.href = url; a.download = `boletin-${state.district}-${lang}.txt`; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000); toast("Boletín descargado.");
}

// ------------------------------------------------------------------ sin señal
export async function setForceOffline(v) {
  state.forceOffline = v;
  if (v) { setOffline(true, net.stamp || Date.now()); }
  else { setOffline(false); await queue.flush(); }
  await refresh(true);
}
window.addEventListener("online", async () => { if (!state.forceOffline) { const n = await queue.flush(); if (n) toast(`Se enviaron ${n} aviso(s) guardado(s).`); refresh(true); } });
window.addEventListener("offline", () => setOffline(true, Date.now()));
setInterval(() => { if (!state.forceOffline && queue.all().length) queue.flush(); }, 25000);
on("queue", (n) => toast(`Se enviaron ${n} aviso(s) guardado(s).`));

// ------------------------------------------------------------------ modo Chacra / Jurado
export let juryBridge = null;
export async function setMode(mode) {
  state.mode = mode;
  const stage = $("#stage"); stage.dataset.mode = mode;
  $("#mode-chacra").setAttribute("aria-pressed", String(mode === "chacra"));
  $("#mode-jurado").setAttribute("aria-pressed", String(mode === "jurado"));
  const j = $("#jury"); j.hidden = mode !== "jurado";
  $("#stage-note").textContent = mode === "jurado" ? "Izquierda: la app del agricultor, en vivo. Derecha: cómo piensa por dentro." : "Lo que ves es lo que usa el agricultor. Abre la Vista Jurado para ver cómo funciona por dentro.";
  if (mode === "jurado") {
    if (!juryMod) juryMod = await import("./jury.js");
    juryBridge = await juryMod.mountJury(j, { setMode, setForceOffline, setDistrict, useCoordinates, speakNow, videoCtl, refresh, setTab, toast });
    juryBridge.onShow?.();
    history.replaceState(null, "", "#jurado");
  } else { history.replaceState(null, "", location.pathname + location.search); }
}

// ------------------------------------------------------------------ arranque
async function boot() {
  await loadSprite();
  initVideo();
  initInstall(() => { dirty.add("hoy"); if (state.tab === "hoy" && state.data.home) show("hoy"); });
  $("#mode-chacra").addEventListener("click", () => setMode("chacra"));
  $("#mode-jurado").addEventListener("click", () => setMode("jurado"));
  $("#btn-jury").addEventListener("click", () => setMode(state.mode === "jurado" ? "chacra" : "jurado"));
  $("#brand").addEventListener("click", () => {
    // el logo lleva "al inicio": abre Hoy y, si ya estás ahí, sube al principio de la pantalla
    if (state.tab === "hoy") { Audio.tone("tap"); $("#scroller").scrollTo({ top: 0, behavior: "smooth" }); } else setTab("hoy");
  });
  $$(".tab").forEach((b) => b.addEventListener("click", () => { Audio.tone("tap"); setTab(b.dataset.tab); }));
  $("#tabbar").addEventListener("keydown", (e) => {
    const i = TABS.indexOf(state.tab); if (e.key === "ArrowRight") setTab(TABS[(i + 1) % 4]); if (e.key === "ArrowLeft") setTab(TABS[(i + 3) % 4]);
  });
  $("#sheet-bd").addEventListener("click", closeSheet);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { if ($("#sheetwrap").classList.contains("on")) closeSheet(); else Audio.stop(); } });
  document.addEventListener("pointerdown", () => Audio.unlock(), { once: true });
  const sc = $("#scroller"); sc.addEventListener("scroll", () => $("#topbar").classList.toggle("is-stuck", sc.scrollTop > 60), { passive: true });
  try {
    await loadCatalog();
    state.health = (await getJSON("/api/health")).data;
  } catch (e) { showError("hoy", e); }
  $$(".tab").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === state.tab)));
  await show(TABS.includes(state.tab) ? state.tab : "hoy");
  if (location.hash === "#jurado") setMode("jurado");
  if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1")) navigator.serviceWorker.register("sw.js").catch(() => {});
  prefetchOthers();
  window.__apv = { state, setTab, setMode, refresh, speakNow };
  // Modo demo para grabar el video: solo con ?demo=1 (el teleprompter /guion.html mueve la app). Sin ese parámetro no se descarga nada más.
  if (new URLSearchParams(location.search).has("demo")) {
    import("./demo.js").then((m) => m.initDemo({ state, setTab, setMode, setDistrict, setForceOffline, refresh, closeSheet, getJury: () => juryBridge })).catch(() => {});
  }
}
boot();
