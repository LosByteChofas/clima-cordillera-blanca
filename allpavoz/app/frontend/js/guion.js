// Teleprompter del video (guion.html): marca la frase que toca leer y, si la app está abierta con ?demo=1 en otra ventana
// del mismo navegador, la mueve sola (pestañas, voz, mapa, lupa, sin señal). Sin la app conectada sirve igual como guion.
import { PASOS, LIMITE, META, ANTES, DESPUES, lineaDeTiempo, fmtTiempo } from "./guion_data.js";

const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const Q = new URLSearchParams(location.search);
const VEL = Math.max(1, Math.min(20, Number(Q.get("v")) || 1));      // solo para pruebas: reloj más rápido
const ls = { get: (k, d) => { try { return localStorage.getItem(k) ?? d; } catch { return d; } }, set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* sin almacenamiento */ } } };
const ch = "BroadcastChannel" in window ? new BroadcastChannel("apv-guion") : null;

const S = { ritmo: ls.get("apv1:gz:ritmo", "normal"), tl: null, base: 0, t0: 0, running: false, started: false, done: false, cur: -1, replay: false,
  auto: true, size: Number(ls.get("apv1:gz:size", "1")) || 1, seq: 0, pong: 0, info: null, falla: null, timer: null };

// ------------------------------------------------------------------ línea de tiempo y dibujo
function construir() {
  S.tl = lineaDeTiempo(S.ritmo);
  $("#tot").textContent = fmtTiempo(S.tl.total);
  $("#bar").innerHTML = S.tl.pasos.map((p) => `<i style="flex:${(p.end - p.start).toFixed(2)}"><b></b></i>`).join("");
  const w = $("#warn"), tot = S.tl.total;
  w.dataset.s = tot > LIMITE ? "bad" : tot > META ? "warn" : "ok";
  w.textContent = tot > LIMITE ? "Pasa de 5:00: elige un ritmo más rápido" : tot > META ? "Justo: cuida el ritmo" : `Dentro del límite de 5:00 (margen ${fmtTiempo(LIMITE - tot)})`;
}
const ahora = () => (S.running ? S.base + ((performance.now() - S.t0) / 1000) * VEL : S.base);
const indice = (t) => S.tl.items.findIndex((it) => t >= it.start && t < it.end);
const pasoDe = (i) => (i < 0 ? 0 : S.tl.items[i].paso);

function dibujar() {
  const card = $("#card"), i = S.cur < 0 ? 0 : S.cur, it = S.tl.items[i], pi = it.paso, p = PASOS[pi], pt = S.tl.pasos[pi];
  if (S.done) {
    card.innerHTML = `<p class="gz-fin">Fin del guion · ${fmtTiempo(S.tl.total)}<small>Deja un segundo de silencio y corta la grabación. Si pasó de 5:00, vuelve a grabar con ritmo «Rápido» o recorta lo que sobre.</small></p>`;
    $("#next").textContent = ""; return;
  }
  const frases = p.frases.map((f, fi) => {
    const k = S.tl.items.findIndex((x) => x.paso === pi && x.frase === fi);
    const cls = !S.started ? "" : k < S.cur ? " past" : k === S.cur ? " now" : "";
    return f.pausa != null
      ? `<p class="s pausa${cls}" data-k="${k}">🔊 ${esc(f.nota)} (${f.pausa} s)</p>`
      : `<p class="s${cls}" data-k="${k}">${esc(f.t)}</p>`;
  }).join("");
  card.innerHTML = `<div class="gz-step">Paso ${pi + 1} de ${PASOS.length} <span>${esc(p.titulo)}</span> · ${fmtTiempo(pt.start)} a ${fmtTiempo(pt.end)}</div>
    <p class="gz-ve"><b>Se ve:</b> ${esc(p.ve)}</p>
    <div class="gz-text" id="txt">${frases}</div>
    <details class="gz-haz"${S.auto && Date.now() - S.pong < 5000 ? "" : " open"}><summary>Si la app no se mueve sola, haz esto</summary><ol>${p.haz.map((h) => `<li>${esc(h)}</li>`).join("")}</ol></details>`;
  const nx = PASOS[pi + 1];
  $("#next").innerHTML = nx ? `Sigue: <b>${esc(nx.titulo)}</b>` : "Último paso.";
  const now = $(".gz-text .now"); if (now) { const r = now.getBoundingClientRect(); if (r.top < 90 || r.bottom > innerHeight - 40) now.scrollIntoView({ block: "center", behavior: "smooth" }); }
}
function barra(t) {
  $("#clk").textContent = fmtTiempo(t);
  const cur = pasoDe(S.cur);
  [...$("#bar").children].forEach((el, k) => {
    const p = S.tl.pasos[k]; el.firstChild.style.width = Math.max(0, Math.min(1, (t - p.start) / (p.end - p.start))) * 100 + "%";
    el.classList.toggle("on", S.started && !S.done && k === cur);
  });
  const go = $("#b-go");
  go.textContent = S.running ? "Pausa" : S.started && !S.done ? "Seguir" : S.done ? "Repetir toma" : "Empezar";
  go.dataset.s = S.running ? "run" : "";
}

// ------------------------------------------------------------------ comunicación con la app (?demo=1)
const enviar = (acciones) => { if (ch && acciones.length) ch.postMessage({ type: "do", id: ++S.seq, speed: VEL, actions: acciones }); };
function estadoPrevio(idx) {                       // lo que la app debe tener puesto antes de la frase idx (por si se salta de paso)
  let scn = "real", mode = "chacra", tab = "hoy", off = false;
  for (let i = 0; i < idx; i++) for (const a of S.tl.items[i].do) {
    const [c, ...r] = a.split(":"), v = r.join(":");
    if (c === "scenario") scn = v; else if (c === "mode") mode = v; else if (c === "tab") tab = v; else if (c === "offline") off = v === "on";
  }
  const o = ["reset"];
  if (scn !== "real") o.push("scenario:" + scn);
  o.push("tab:" + tab);
  if (mode !== "chacra") o.push("mode:" + mode);
  if (off) o.push("offline:on");
  return o;
}
function conexion() {
  const el = $("#conn"), ok = Date.now() - S.pong < 5000;
  if (S.falla && Date.now() - S.falla.at < 8000) { el.dataset.ok = ""; el.dataset.warn = "1"; el.textContent = "⚠ La app no pudo hacer: " + S.falla.lista.join(", ") + ". Hazlo a mano."; return; }
  el.dataset.warn = "";
  el.dataset.ok = ok ? "1" : "0";
  el.textContent = ok ? `● App conectada${S.info?.version ? " · v" + S.info.version.replace(/-.*/, "") : ""}` : "○ La app no está conectada: pulsa «Abrir la app»";
}
if (ch) {
  ch.onmessage = (e) => {
    const m = e.data || {};
    if (m.type === "pong") { S.pong = Date.now(); S.info = m; conexion(); }
    else if (m.type === "done" && m.failed?.length) { S.falla = { at: Date.now(), lista: m.failed }; conexion(); }
    else if (m.type === "voice-end" && S.running) {                // la voz de la app terminó antes de lo previsto: salta lo que queda de la pausa
      const it = S.tl.items[S.cur], rem = it && it.pausa ? it.end - ahora() : 0;
      if (rem > 1) S.base += rem - 0.6;
    }
  };
  setInterval(() => { ch.postMessage({ type: "ping" }); conexion(); }, 1500);
  ch.postMessage({ type: "ping" });
}

// ------------------------------------------------------------------ reloj
function entrar(i) {
  S.cur = i;
  if (S.auto) { const it = S.tl.items[i]; enviar(S.replay ? [...estadoPrevio(i), ...it.do] : it.do); }
  S.replay = false;
  dibujar();
}
function pulso() {
  if (!S.running) return;
  const t = ahora();
  if (t >= S.tl.total) { S.running = false; S.done = true; S.base = S.tl.total; barra(S.tl.total); dibujar(); return; }
  const i = indice(t);
  if (i !== S.cur && i >= 0) entrar(i);
  barra(t);
}
async function cuenta(n) {
  const c = $("#count"); c.hidden = false;
  for (let k = n; k >= 1; k--) { c.textContent = String(k); await new Promise((r) => setTimeout(r, 1000 / Math.min(VEL, 4))); }
  c.hidden = true;
}
async function empezar() {
  if (S.contando) return; S.contando = true;
  S.done = false; S.started = true; S.cur = -1; S.base = 0; S.running = false; S.replay = false;
  construirControles(true);
  if (S.auto) enviar(["reset"]);                    // la app vuelve a Hoy mientras corre la cuenta regresiva
  await cuenta(3);
  S.contando = false;
  S.t0 = performance.now(); S.running = true;
  pulso();
}
function pausar() { S.base = ahora(); S.running = false; barra(S.base); }
function seguir() { S.t0 = performance.now(); S.running = true; }
function alternar() { if (S.running) pausar(); else if (S.started && !S.done) seguir(); else empezar(); }
function irAPaso(pi) {
  pi = Math.max(0, Math.min(PASOS.length - 1, pi));
  const antes = S.running;
  S.started = true; S.done = false; S.cur = -1; S.replay = true;
  S.base = S.tl.pasos[pi].start + 0.001; S.t0 = performance.now(); S.running = antes;
  construirControles(true);
  const i = indice(S.base); if (i >= 0) entrar(i); barra(S.base);
}
function siguiente() { irAPaso(pasoDe(S.cur < 0 ? 0 : S.cur) + 1); }
function anterior() {
  const pi = pasoDe(S.cur < 0 ? 0 : S.cur), dentro = ahora() - S.tl.pasos[pi].start;
  irAPaso(S.started && dentro > 3 ? pi : pi - 1);
}
function reiniciar() {
  S.contando = false; $("#count").hidden = true;
  S.running = false; S.started = false; S.done = false; S.cur = -1; S.base = 0; S.replay = false;
  construirControles(false);
  if (S.auto) enviar(["reset"]);
  barra(0); dibujar();
}
function construirControles(bloquear) { $("#ritmo").disabled = !!bloquear; }

// ------------------------------------------------------------------ listas
function lista(id, items) {
  const guardado = JSON.parse(ls.get("apv1:gz:chk", "{}") || "{}");
  $(`#${id} ul`).innerHTML = items.map(([k, t]) => `<li><label><input type="checkbox" data-k="${k}"${guardado[k] ? " checked" : ""}><span>${t}</span></label></li>`).join("");
  $(`#${id}`).addEventListener("change", (e) => {
    const k = e.target.dataset.k; if (!k) return;
    const g = JSON.parse(ls.get("apv1:gz:chk", "{}") || "{}"); g[k] = e.target.checked; ls.set("apv1:gz:chk", JSON.stringify(g));
  });
}

// ------------------------------------------------------------------ arranque
function tam(d) { S.size = Math.max(0.7, Math.min(1.7, +(S.size + d).toFixed(2))); document.body.style.setProperty("--gz-fs", S.size); ls.set("apv1:gz:size", String(S.size)); }
function iniciar() {
  document.body.style.setProperty("--gz-fs", S.size);
  if (!["lento", "normal", "rapido"].includes(S.ritmo)) S.ritmo = "normal";
  $("#ritmo").value = S.ritmo;
  construir(); dibujar(); barra(0); conexion();
  lista("l-antes", ANTES); lista("l-despues", DESPUES);
  $("#b-go").addEventListener("click", alternar);
  $("#b-next").addEventListener("click", siguiente);
  $("#b-prev").addEventListener("click", anterior);
  $("#b-reset").addEventListener("click", reiniciar);
  $("#b-sm").addEventListener("click", () => tam(-0.1));
  $("#b-lg").addEventListener("click", () => tam(0.1));
  $("#b-open").addEventListener("click", () => {
    const w = window.open("./?demo=1", "apv-demo", "popup=yes,width=470,height=940");
    if (!w) $("#conn").textContent = "El navegador bloqueó la ventana: permite ventanas emergentes o abre " + new URL("./?demo=1", location.href).href + " en otra ventana.";
  });
  $("#ritmo").addEventListener("change", (e) => { S.ritmo = e.target.value; ls.set("apv1:gz:ritmo", S.ritmo); construir(); dibujar(); barra(0); });
  $("#auto").addEventListener("change", (e) => { S.auto = e.target.checked; dibujar(); });
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input,select,textarea")) return;
    if (e.key === " " && !e.target.closest("button")) { e.preventDefault(); alternar(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); siguiente(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); anterior(); }
    else if (e.key === "r" || e.key === "R") reiniciar();
  });
  S.timer = setInterval(pulso, 100);
  window.__gz = S;                                  // para las pruebas
}
iniciar();
