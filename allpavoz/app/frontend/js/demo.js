// Modo demo (?demo=1). La app obedece al teleprompter (guion.html), abierto en otra ventana del MISMO navegador.
// No agrega botones ni textos a la app: solo escucha mensajes y ejecuta las acciones del guion (js/guion_data.js).
// Sin ?demo=1 este archivo ni se descarga.
import { $, $$, sleep } from "./util.js";
import { postJSON } from "./api.js";
import * as Audio from "./audio.js";
import { state, save } from "./state.js";

const CANAL = "apv-guion";
let corrida = 0;                                   // una orden nueva cancela lo pendiente de la anterior

async function esperar(sel, ms = 7000) {
  const t0 = performance.now();
  while (performance.now() - t0 < ms) {
    const el = $(sel);
    if (el && !el.closest("[hidden]")) return el;
    await sleep(120);
  }
  return null;
}
async function esperarVista(tab, ms = 9000) {
  const t0 = performance.now();
  while (performance.now() - t0 < ms) {
    const v = $("#view-" + tab);
    if (v && !v.hidden && v.dataset.ok === "1") return v;
    await sleep(120);
  }
  return null;
}

function desplazar(sel) {
  if (sel === "top") { $("#scroller")?.scrollTo({ top: 0, behavior: "smooth" }); $("#j-body")?.scrollTo({ top: 0, behavior: "smooth" }); return true; }
  const el = $(sel); if (!el) return false;
  const caja = el.closest("#j-body") || $("#scroller"); if (!caja) return false;
  const margen = caja.id === "scroller" ? 78 : 10;
  const y = el.getBoundingClientRect().top - caja.getBoundingClientRect().top + caja.scrollTop - margen;
  caja.scrollTo({ top: Math.max(0, y), behavior: "smooth" });
  return true;
}

export function initDemo(ctx) {
  document.documentElement.dataset.demo = "1";
  const ch = "BroadcastChannel" in window ? new BroadcastChannel(CANAL) : null;
  if (!ch) return;

  async function reiniciar() {
    Audio.stop();
    if (state.forceOffline) await ctx.setForceOffline(false);
    try { await postJSON("/api/demo/scenario", { scenario: "real" }); } catch { /* el simulador local no tiene "real" */ }
    state.crop = null; state.lang = "es"; save();
    ctx.getJury()?.clearCache?.();
    if (state.mode !== "chacra") await ctx.setMode("chacra");
    ctx.closeSheet();
    if (state.district !== "huaraz" || state.cell) await ctx.setDistrict("huaraz"); else await ctx.refresh(true);
    ctx.setTab("hoy", false);
    await esperarVista("hoy");
    desplazar("top");
  }

  async function ejecutar(accion, vel, mia) {
    const i = accion.indexOf(":"), cmd = i < 0 ? accion : accion.slice(0, i), arg = i < 0 ? "" : accion.slice(i + 1);
    switch (cmd) {
      case "reset": await reiniciar(); return true;
      case "stopvoice": Audio.stop(); return true;
      case "listen": {                                   // listen:SELECTOR:segundosMáx:frasesMáx -> toca el botón y espera a que la voz termine (o se corta en ese límite)
        const q = arg.split(":"), frases = Number(q.pop()), tope = Number(q.pop()), sel = q.join(":");
        const el = await esperar(sel); if (!el) return false;
        el.click();
        const t0 = performance.now(); let habla = false;
        while (mia === corrida && performance.now() - t0 < tope * 1000) {
          const on = !!$("#caption")?.classList.contains("on");
          if (on) habla = true;
          if (habla && !on) break;                                      // terminó de hablar sola
          if (habla && frases < 99 && $$("#caption-prog i.on").length > frases) { Audio.stop(); break; }   // empezó una frase de más: se corta ahí
          if (!habla && performance.now() - t0 > 3500) return false;     // nunca empezó (¿botón sin voz?)
          await sleep(100);
        }
        if (mia !== corrida) return true;                               // llegó una orden más nueva: esa se encarga de cortar la voz
        if ($("#caption")?.classList.contains("on")) Audio.stop();
        ch.postMessage({ type: "voice-end" });
        return true;
      }
      case "lang": state.lang = arg === "qu" ? "qu" : "es"; save(); return true;
      case "tab": ctx.setTab(arg, false); return !!(await esperarVista(arg));
      case "mode":
        await ctx.setMode(arg);
        if (arg === "jurado") return !!(await esperar("#j-stats .stat", 9000));
        return true;
      case "scenario":
        await postJSON("/api/demo/scenario", { scenario: arg });
        ctx.getJury()?.clearCache?.();
        await ctx.refresh(true);
        return true;
      case "offline": await ctx.setForceOffline(arg === "on"); return true;
      case "open": { const el = await esperar(arg); if (!el) return false; el.open = true; return true; }
      case "scroll": {
        const opc = arg.startsWith("?"), sel = opc ? arg.slice(1) : arg;     // con ? delante: si no existe, se omite sin avisar
        if (sel !== "top" && !(await esperar(sel, opc ? 1500 : 7000))) return opc;
        return desplazar(sel);
      }
      case "click": { const el = await esperar(arg); if (!el) return false; el.click(); return true; }
      case "lupa": {
        const [de, a, ms] = arg.split(":").map(Number), jb = ctx.getJury();
        if (!jb?.setSplit) return false;
        await esperar("#j-stats .stat", 9000);
        const dur = Math.max(300, ms / vel), t0 = performance.now();
        while (mia === corrida) {
          const k = Math.min(1, (performance.now() - t0) / dur), e = k < 0.5 ? 2 * k * k : 1 - ((-2 * k + 2) ** 2) / 2;
          jb.setSplit(de + (a - de) * e);
          if (k >= 1) break;
          await sleep(33);
        }
        return true;
      }
      default: return false;
    }
  }

  async function correr(msg) {
    const mia = ++corrida, fallos = [];
    for (const a of msg.actions || []) {
      if (mia !== corrida) return;                 // llegó una orden más nueva
      try { if (!(await ejecutar(a, msg.speed || 1, mia))) fallos.push(a); } catch { fallos.push(a); }
    }
    if (mia === corrida) ch.postMessage({ type: "done", id: msg.id, failed: fallos });
  }

  ch.onmessage = (e) => {
    const m = e.data || {};
    if (m.type === "ping") ch.postMessage({ type: "pong", tab: state.tab, mode: state.mode, version: state.health?.version || "" });
    else if (m.type === "do") correr(m);
  };
  ch.postMessage({ type: "pong", tab: state.tab, mode: state.mode, version: state.health?.version || "" });
}
