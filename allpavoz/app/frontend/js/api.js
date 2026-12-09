// Cliente de API con "Modo Sin Señal": cada GET exitoso se guarda en localStorage; si falla la red, se sirve el último dato.
import { state, emit } from "./state.js";

const P = "apv1:c:";
export const net = { stamp: null };

function qs(params) {
  const e = Object.entries(params || {}).filter(([, v]) => v !== null && v !== undefined && v !== "");
  return e.length ? "?" + e.map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(v)}`).join("&") : "";
}
function store(key, data) {
  const val = JSON.stringify({ at: Date.now(), data });
  try { localStorage.setItem(P + key, val); }
  catch { // cuota llena: borrar lo más antiguo y reintentar una vez
    try {
      const ks = Object.keys(localStorage).filter((k) => k.startsWith(P));
      ks.slice(0, Math.ceil(ks.length / 2)).forEach((k) => localStorage.removeItem(k));
      localStorage.setItem(P + key, val);
    } catch { /* sin espacio */ }
  }
}
function fromCache(key, why) {
  try {
    const raw = localStorage.getItem(P + key);
    if (raw) {
      const { at, data } = JSON.parse(raw);
      setOffline(true, at);
      return { data, cached: true, at };
    }
  } catch { /* ignorar */ }
  const e = new Error(why || "sin-datos"); e.offline = true; throw e;
}
export function setOffline(v, at) {
  if (v) net.stamp = at || net.stamp;
  if (state.offline !== v) { state.offline = v; emit("offline", v); }
}

export async function getJSON(path, params, { cache = true, timeout = 9000 } = {}) {
  const key = path + qs(params);
  if (state.forceOffline) return fromCache(key, "offline-simulado");
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), timeout);
  try {
    const r = await fetch(key, { signal: ctl.signal, headers: { Accept: "application/json" } });
    clearTimeout(t);
    if (!r.ok) { const j = await r.json().catch(() => ({})); const e = new Error(j.detail || `Error ${r.status}`); e.status = r.status; throw e; }
    const data = await r.json();
    if (cache) store(key, data);
    setOffline(false);
    return { data, cached: false, at: Date.now() };
  } catch (e) {
    clearTimeout(t);
    if (e.status) throw e;
    return fromCache(key);
  }
}

export async function postJSON(path, body, { timeout = 15000 } = {}) {
  if (state.forceOffline) { const e = new Error("offline-simulado"); e.offline = true; throw e; }
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), timeout);
  try {
    const r = await fetch(path, { method: "POST", signal: ctl.signal, headers: { "Content-Type": "application/json", Accept: "application/json" }, body: JSON.stringify(body) });
    clearTimeout(t);
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { const e = new Error(typeof j.detail === "string" ? j.detail : `Error ${r.status}`); e.status = r.status; throw e; }
    setOffline(false);
    return j;
  } catch (e) {
    clearTimeout(t);
    if (e.status) throw e;
    e.offline = true; throw e;
  }
}

// Cola de avisos de la comunidad guardados sin señal
const QK = "apv1:queue";
export const queue = {
  all() { try { return JSON.parse(localStorage.getItem(QK)) || []; } catch { return []; } },
  set(a) { try { localStorage.setItem(QK, JSON.stringify(a)); } catch { /* ignorar */ } },
  push(item) { const a = this.all().filter((x) => x.district !== item.district); a.push(item); this.set(a); return a.length; },   // un aviso por distrito: el último reemplaza al anterior
  async flush() {
    const a = this.all(); if (!a.length || state.forceOffline) return 0;
    const rest = []; let sent = 0;
    for (const it of a) { try { await postJSON("/api/community/confirm", it); sent++; } catch (e) { if (e.offline) rest.push(it); else if (e.status !== 422 && e.status !== 404) rest.push(it); } }
    this.set(rest); if (sent) emit("queue", sent); return sent;
  },
};
