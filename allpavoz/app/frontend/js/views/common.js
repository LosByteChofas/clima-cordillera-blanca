import { esc, icon, fmt } from "../util.js";

export const levelIcon = (sev) => (sev >= 2 ? "snowflake" : sev === 1 ? "triangle-alert" : "shield-check");
export function badgeText(t) {
  if (t.sev >= 2) return `Helada ${t.frost_type} · ${t.level_name.replace("Helada ", "")}`;
  if (t.sev === 1) return "Precaución · noche fría";
  return "Sin helada";
}
export const stateText = { protegido: "Protegida", cuidado: "Con cuidado", riesgo: "En riesgo" };
export const stateIcon = { protegido: "shield-check", cuidado: "triangle-alert", riesgo: "snowflake" };
export const levelLabel = (n) => (n.sev >= 2 ? `Helada ${n.frost_type}` : n.sev === 1 ? "Precaución" : "Sin helada");

export function skeleton(n = 3) { return Array.from({ length: n }, () => '<div class="card"><div class="sk" style="height:18px;width:55%;margin-bottom:12px"></div><div class="sk" style="height:56px"></div></div>').join(""); }
export function errorBox(msg) { return `<div class="errbox" role="alert">${icon("circle-alert", "sm")} ${esc(msg)}</div>`; }
export function offlineBanner(on, at) {
  if (!on) return "";
  const d = at ? new Date(at) : null; const hh = d ? `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}` : "";
  return `<div class="offbanner" role="status">${icon("wifi-off")}<div>Modo Sin Señal. Te mostramos lo último guardado${hh ? " a las " + hh : ""}. Se actualizará cuando vuelva la señal.</div></div>`;
}
