// Estado mínimo con suscripciones. Persistencia ligera en localStorage (con try/catch: puede fallar).
const KEY = "apv1:prefs";
const defaults = { district: "huaraz", cell: null, crop: null, tab: "hoy", lang: "es", gps: false };
function load() { try { return { ...defaults, ...(JSON.parse(localStorage.getItem(KEY)) || {}) }; } catch { return { ...defaults }; } }

export const state = {
  ...load(),
  data: {},          // home, sowing, topo, bulletin, community
  meta: {},          // {key: {cached, at}}
  districts: [], crops: [],
  health: null,
  offline: false,
  forceOffline: false,
  mode: "chacra",
};
const subs = {};
export const on = (ev, fn) => { (subs[ev] ||= []).push(fn); return () => { subs[ev] = subs[ev].filter((f) => f !== fn); }; };
export const emit = (ev, p) => (subs[ev] || []).forEach((f) => f(p));
export function save() {
  try { localStorage.setItem(KEY, JSON.stringify({ district: state.district, cell: state.cell, crop: state.crop, tab: state.tab, lang: state.lang, gps: state.gps })); } catch { /* sin almacenamiento */ }
}
export const district = () => state.districts.find((d) => d.id === state.district);
export const cropId = () => state.crop || district()?.default_crop || "papa_nativa";
