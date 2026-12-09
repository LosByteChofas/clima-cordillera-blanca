// Utilidades compartidas: escape HTML, formato numérico es-PE, iconos SVG, hora de Perú.
export const MINUS = "−";
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

export function fmt(x, d = 1) {
  if (x === null || x === undefined || Number.isNaN(x)) return "--";
  const s = Math.abs(x).toFixed(d).replace(".", ",");
  return (x < 0 && Number(Math.abs(x).toFixed(d)) !== 0 ? MINUS : "") + s;
}
export const fmtInt = (x) => (x === null || x === undefined ? "--" : Math.round(x).toString().replace(/\B(?=(\d{3})+(?!\d))/g, " "));

export function icon(name, cls = "") {
  return `<svg class="ic ${cls}" aria-hidden="true" focusable="false"><use href="#i-${name}"/></svg>`;
}

// Hora de Perú (UTC-5, sin horario de verano)
export function peruParts(date = new Date()) {
  const p = new Date(date.getTime() - 5 * 3600 * 1000);
  return { y: p.getUTCFullYear(), m: p.getUTCMonth() + 1, d: p.getUTCDate(), h: p.getUTCHours(), min: p.getUTCMinutes() };
}
export const hhmm = (date) => { const p = peruParts(date); return `${String(p.h).padStart(2, "0")}:${String(p.min).padStart(2, "0")}`; };

export function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

export function lerp(a, b, t) { return a + (b - a) * t; }
export function hex2rgb(h) { const n = parseInt(h.slice(1), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; }

// Rampa de color por paradas [valor, "#hex"] -> [r,g,b]
export function rampFn(stops) {
  const S = stops.map(([v, h]) => [v, hex2rgb(h)]);
  return (x) => {
    if (x <= S[0][0]) return S[0][1];
    if (x >= S[S.length - 1][0]) return S[S.length - 1][1];
    for (let i = 1; i < S.length; i++) {
      if (x <= S[i][0]) {
        const t = (x - S[i - 1][0]) / (S[i][0] - S[i - 1][0]);
        return S[i - 1][1].map((c, k) => Math.round(lerp(c, S[i][1][k], t)));
      }
    }
    return S[S.length - 1][1];
  };
}

// Sprite de iconos: Lucide (ISC) + 3 símbolos propios (logo, saco, hondonada)
const EXTRA = `
<symbol id="i-logo" viewBox="0 0 24 24"><path d="M2.5 20.5 8 10l3 5 3.2-6 7.3 11.5z"/><path d="M15.5 4.2a3.6 3.6 0 0 1 0 5"/><path d="M18.4 2.2a6.8 6.8 0 0 1 0 9.2"/></symbol>
<symbol id="i-sack" viewBox="0 0 24 24"><path d="M9 3h6l-1 3c3 1.6 5 5 5 8.6A5.4 5.4 0 0 1 13.6 20h-3.2A5.4 5.4 0 0 1 5 14.6C5 11 7 7.600 10 6z"/><path d="M9.500 6.500h5"/><path d="M9.500 13.500c1.500 1.500 3.500 1.500 5 0"/></symbol>
<symbol id="i-valley" viewBox="0 0 24 24"><path d="M2 5c4 0 6 4 10 12 4-8 6-12 10-12"/><path d="M6 20h12"/></symbol>
<symbol id="i-bell" viewBox="0 0 24 24"><path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.300 21a1.940 1.940 0 0 0 3.400 0"/></symbol>
<symbol id="i-calendar-plus" viewBox="0 0 24 24"><path d="M8 2v4"/><path d="M16 2v4"/><path d="M21 13V6a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h8"/><path d="M3 10h18"/><path d="M16 19h6"/><path d="M19 16v6"/></symbol>`;

export async function loadSprite() {
  try {
    const r = await fetch("assets/icons/sprite.svg");
    let t = await r.text();
    t = t.replace('style="display:none"', 'style="position:absolute;width:0;height:0;overflow:hidden"').replace("</svg>", EXTRA + "</svg>");
    document.body.insertAdjacentHTML("afterbegin", t);
  } catch (e) {
    document.body.insertAdjacentHTML("afterbegin", `<svg xmlns="http://www.w3.org/2000/svg" style="position:absolute;width:0;height:0">${EXTRA}</svg>`);
  }
}
