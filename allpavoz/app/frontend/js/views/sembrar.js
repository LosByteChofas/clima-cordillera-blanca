import { esc, icon, fmt, fmtInt } from "../util.js";
import { stateText, stateIcon, offlineBanner } from "./common.js";

export function heroSimple(title, sub, loc) {
  return `<button class="hero__loc" type="button" id="btn-loc" aria-haspopup="dialog">${icon("map-pin", "sm")}<b>${esc(loc.district)}</b><span>${fmtInt(loc.cell_alt_m)} m</span>${icon("chevron-down", "sm")}</button>
  <h2 class="hero__title" style="padding:0;margin-top:auto">${esc(title)}<span>${esc(sub)}</span></h2>`;
}

export function renderSembrar(root, s, crops, current, { offline, at } = {}) {
  const d = s.decision, sk = s.sacks, pb = s.plan_b;
  const dIcon = { sembrar: "sprout", cuidado: "triangle-alert", esperar: "clock", fuera_campana: "info" }[d.status];
  const tag = { sembrar: "Siembra segura", cuidado: "Siembra con cuidado", esperar: "Espera unos días", fuera_campana: "Fuera de campaña" }[d.status];
  const sackIcons = (n, cls, lab) => Array.from({ length: n }, () => `<div class="sack sack--${cls}" role="img" aria-label="${lab}">${icon("sack")}<i>${{ p: "OK", c: "!", r: "X" }[cls]}</i></div>`).join("");
  root.innerHTML = `<h1 class="sr" id="t-sembrar">Sembrar</h1>
  ${offlineBanner(offline, at)}
  <div class="crops" role="group" aria-label="Cultivo">${crops.map((c) => `<button type="button" class="crop" data-crop="${c.id}" aria-pressed="${c.id === current}">${icon(c.id === "palta" ? "leaf" : c.id === "quinua" ? "wheat" : c.id === "maiz_amilaceo" ? "wheat" : "sprout", "sm")}${esc(c.short)}</button>`).join("")}</div>
  <section class="decision decision--${d.status}" aria-labelledby="h-dec">
    <span class="tag">${icon(dIcon)}${esc(tag)}</span>
    <h2 id="h-dec">${esc(d.headline)}</h2>
    <p>${esc(d.detail)}</p>
    <button class="btn btn--primary" type="button" id="btn-listen-sow" style="align-self:flex-start">${icon("volume-2")}Escuchar</button>
  </section>
  ${pb ? `<section class="planb" aria-labelledby="h-pb"><div class="alert__ic">${icon("navigation", "lg")}</div><div>
      <h2 id="h-pb">Plan B: siembra ${esc(pb.distance_km.toString().replace(".", ","))} km al ${esc(pb.direction)}</h2>
      <p>${esc(pb.reason)}</p>
      <div class="meta"><span>${icon("mountain", "sm")}${fmtInt(pb.alt_m)} m</span><span>${icon("thermometer", "sm")}Mínima ${esc(fmt(pb.tmin_c))} °C</span><span>${icon("sun", "sm")}${esc(fmt(pb.gain_c))} °C menos frío</span></div>
      <button class="btn btn--ghost" type="button" id="btn-pb-map" style="margin-top:10px">${icon("mountain-snow", "sm")}Verlo en el mapa</button></div></section>` : ""}
  ${sk ? `<section class="card" aria-labelledby="h-sacks">
      <div class="card__head"><h2 id="h-sacks">${icon("sack")}Sacos de semilla</h2></div>
      <p class="lead">${esc(sk.note)}</p>
      <div class="sacks">${sackIcons(sk.protected, "p", "saco protegido")}${sackIcons(sk.caution, "c", "saco con cuidado")}${sackIcons(sk.at_risk, "r", "saco en riesgo")}</div>
      <div class="leg3"><span><b style="border-color:var(--green);background:var(--green-bg);color:var(--green-d)">${sk.protected}</b>Protegidos</span><span><b style="border-color:var(--amber);background:var(--amber-bg);color:var(--amber-d)">${sk.caution}</b>Con cuidado</span><span><b style="border-color:var(--red);background:var(--red-bg);color:var(--red-d)">${sk.at_risk}</b>En riesgo</span></div>
    </section>` : `<section class="card"><div class="note">${icon("info")}<p>${esc(s.altitude.msg)} No calculamos sacos para esta altitud.</p></div></section>`}
  <section class="card" aria-labelledby="h-noches">
    <div class="card__head"><h2 id="h-noches">${icon("moon")}Las próximas noches</h2></div>
    <p class="small muted">Para ${esc(s.crop.short.toLowerCase())} el frío que daña ${esc(s.crop.stage)} empieza en ${esc(fmt(s.crop.crit_c, 0))} °C.</p>
    ${s.nights.map((n) => `<div class="nightrow"><div><b>${esc(n.label)}</b><div class="small muted">${[n.label.includes(n.day_month) ? "" : n.day_month, n.sev >= 2 ? "helada " + n.frost_type : ""].filter(Boolean).map(esc).join(" · ")}</div></div><div class="t num">${esc(fmt(n.tmin_c))}°</div><span class="state state--${n.state}">${icon(stateIcon[n.state], "sm")}${stateText[n.state]}</span></div>`).join("")}
  </section>
  <section class="card" aria-label="Campaña y altitud">
    <div class="stack">
      <div class="note">${icon(s.season.ok ? "badge-check" : "info")}<p>${esc(s.season.msg)}</p></div>
      <div class="note">${icon(s.altitude.ok ? "badge-check" : "triangle-alert")}<p>${esc(s.altitude.msg)}</p></div>
      <div class="note">${icon("info")}<p>${esc(s.disclaimer)}</p></div>
    </div>
  </section>`;
}
