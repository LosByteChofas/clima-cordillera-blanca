import { installMode, runInstall } from "../install.js";
import { esc, icon, fmt, fmtInt } from "../util.js";
import { nightChart, outlookChart } from "../charts.js";
import { futureReminders, whenText } from "../reminders.js";
import { levelIcon, badgeText, levelLabel, offlineBanner } from "./common.js";

export function heroHoy(home, loc) {
  const t = home.tonight, sev = t.sev;
  return `
  <button class="hero__loc" type="button" id="btn-loc" aria-haspopup="dialog">${icon("map-pin", "sm")}<b>${esc(loc.district)}</b><span>${fmtInt(loc.cell_alt_m)} m</span>${icon("chevron-down", "sm")}</button>
  <div class="verdict">
    <p class="hero__sub" style="font-weight:700">${esc(t.label)} · ${esc(t.window_peru)} (hora de Perú)</p>
    <div class="hero__t num" aria-label="Mínima ${esc(fmt(t.tmin_c))} grados">${esc(fmt(t.tmin_c))}<small>°C</small></div>
    <span class="badge badge--${t.level_id}">${icon(levelIcon(sev))}${esc(badgeText(t))}</span>
    <p class="hero__sub">${esc(t.why)}</p>
    <div class="hero__cta">
      <button class="btn btn--white btn--lg" type="button" id="btn-listen">${icon("volume-2")}Escuchar aviso</button>
      <button class="btn btn--glass btn--lg" type="button" id="btn-todo">${icon("chevron-down")}Qué hago</button>
    </div>
  </div>`;
}

const CROP_STYLE = {
  protegido: { k: "ok", ic: "shield-check" }, cuidado: { k: "warn", ic: "triangle-alert" },
  riesgo: { k: "bad", ic: "snowflake" }, fuera: { k: "off", ic: "info" },
};
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);

function remindersCard(list) {
  if (!list.length) return "";
  return `<section class="card" id="sec-rem" aria-labelledby="h-rem">
    <div class="card__head"><h2 id="h-rem">${icon("bell")}Recordatorios</h2></div>
    <p class="small muted" style="margin-bottom:10px">Toca Agregar y se abre tu calendario con el recordatorio listo: ahí eliges en cuál guardarlo. El aviso suena como lo tengas configurado en tu calendario.</p>
    <ul class="rems">${list.map((r) => `<li class="rem"><div><b>${esc(cap(r.title.replace(/^AllpaVoz:\s*/, "")))}</b><span>${icon("clock", "sm")}${esc(whenText(r.start_utc))}</span></div>
      <button class="btn btn--ghost" type="button" data-rem="${esc(r.id)}" aria-label="Agregar al calendario: ${esc(r.title.replace(/^AllpaVoz:\s*/, ""))}">${icon("calendar-plus", "sm")}Agregar</button></li>`).join("")}</ul>
    <button class="btn btn--primary btn--block" type="button" id="btn-rem-all" style="margin-top:12px">${icon("calendar-plus", "sm")}Agregar todos (archivo)</button>
  </section>`;
}

function cropsCard(crops, current, stale) {
  if (!crops?.length) return "";
  // Respuesta directa a "¿qué siembro?": por la helada de las próximas noches, la altura de tu chacra y la época.
  const by = (st) => crops.filter((c) => c.state === st).map((c) => esc(c.short.toLowerCase())).join(", ");
  const ok = by("protegido"), care = by("cuidado"), wait = by("riesgo");
  const first = ok ? `${stale ? "Con el pronóstico guardado se podría sembrar" : "Hoy puedes sembrar"}: <b>${ok}</b>`
    : (stale ? "Con el pronóstico guardado conviene esperar o cuidar tus cultivos" : "Hoy conviene esperar o cuidar tus cultivos");
  const sumTxt = (!ok && !care && !wait) ? "Por ahora ninguno de estos cultivos está en época de siembra ni a la altura de tu chacra."
    : [first, care && `con cuidado: ${care}`, wait && `espera: ${wait}`].filter(Boolean).join("; ") + ".";
  return `<section class="card" aria-labelledby="h-crops">
    <div class="card__head"><h2 id="h-crops">${icon("sprout")}Mis cultivos</h2></div>
    <p class="cropsum" id="cropsum">${sumTxt}</p>
    <p class="small muted" style="margin-bottom:10px">Se decide por la helada de las próximas noches, la altura de tu chacra y la época de siembra. Toca un cultivo para ver el detalle.</p>
    <ul class="croplist">${crops.map((c) => { const s = CROP_STYLE[c.state] || CROP_STYLE.fuera, sel = c.id === current;
      const worst = c.state === "cuidado" || c.state === "riesgo";
      return `<li><button type="button" class="croprow croprow--${s.k}" data-pick="${esc(c.id)}"${sel ? ' aria-current="true"' : ""}>
        <span class="croprow__ic">${icon(s.ic)}</span>
        <span class="croprow__t"><b>${esc(c.name)}${sel ? '<em class="tag">Tu cultivo</em>' : ""}</b>
          <i>${esc(c.label)}${c.tmin_c !== null && c.state !== "fuera" ? ` · mínima ${esc(fmt(c.tmin_c))} °C${worst && c.when ? ` · ${esc(c.when.toLowerCase())}` : ""}` : ""}</i></span>
        ${icon("chevron-right", "sm")}</button></li>`; }).join("")}</ul>
  </section>`;
}

export function renderHoy(root, home, { offline, at, crops, currentCrop, onShare, onRemind, onPick } = {}) {
  const t = home.tonight, p = home.preventive, c = home.conditions, lab = home.labores, o = home.outlook;
  const fb = lab.fumigation.best, ib = lab.irrigation.best;
  const rems = futureReminders(home.reminders);
  root.innerHTML = `<h1 class="sr" id="t-hoy">Hoy</h1>
  ${offlineBanner(offline, at)}
  ${p.active ? `<section class="alert ${t.sev >= 3 || p.invisible ? "alert--crit" : "alert--warn"}" aria-label="Alerta preventiva">
      <div class="alert__ic">${icon(p.invisible ? "eye" : "triangle-alert", "lg")}</div>
      <div><span class="alert__tag">${icon("clock", "sm")}${/^\d{1,2}:\d{2}$/.test(p.since_peru) ? `Aviso desde las ${esc(p.since_peru)}` : "Aviso ahora"}</span>
      <h2>${p.invisible ? "Helada negra: no la verás" : t.in_progress ? "Helada esta madrugada" : "Helada esta noche"}</h2><p>${esc(p.message)}</p></div></section>` : ""}
  <section class="card" id="sec-todo" aria-labelledby="h-todo">
    <div class="card__head"><h2 id="h-todo">${icon("hand-helping")}Qué hacer</h2>
      <button class="btn btn--ghost btn--sm" type="button" id="btn-share" aria-label="Compartir este aviso por WhatsApp">${icon("share-2", "sm")}Compartir</button></div>
    <ul class="actions">${home.actions.map((a) => `
      <li class="act" data-p="${a.priority}"><div class="act__ic">${icon(a.icon)}</div><div><h3>${esc(a.title)}</h3><p>${esc(a.detail)}</p><span class="act__when">${icon("clock", "sm")}&nbsp;${esc(a.when)}</span></div></li>`).join("")}</ul>
  </section>
  ${remindersCard(rems)}
  <section class="card" aria-labelledby="h-noche">
    <div class="card__head"><h2 id="h-noche">${icon("thermometer-snowflake")}Temperatura hora por hora</h2></div>
    ${o?.headline ? `<p class="outhead" id="out-head">${esc(o.headline)}</p>` : ""}
    ${o?.points?.length ? `<div class="seg seg--sm" role="group" aria-label="Qué horas ver" style="margin-bottom:10px"><button type="button" data-range="noche" aria-pressed="true">La noche</button><button type="button" data-range="48" aria-pressed="false">48 horas</button></div>` : ""}
    <p class="small muted" id="out-hint" style="margin-bottom:8px">Toca o desliza sobre la línea para ver cada hora. La zona gris es la madrugada más peligrosa.</p>
    <div id="night-chart"></div>
    ${o?.discussion?.length ? `<div class="downs" id="out-disc" style="margin-top:14px">${icon("activity")}<div><b>Lectura del pronosticador</b>${o.discussion.map((s) => `<p>${esc(s)}</p>`).join("")}</div></div>` : ""}
  </section>
  <section class="card" aria-labelledby="h-prox">
    <div class="card__head"><h2 id="h-prox">${icon("moon")}Próximas noches</h2></div>
    <div class="nights" style="grid-template-columns:repeat(${Math.min(Math.max(home.nights.length, 1), 4)},minmax(0,1fr))">${home.nights.map((n, i) => `
      <div class="night ${i === 0 ? "is-now" : ""}" data-sev="${n.sev}">
        <b>${esc(n.short)}</b><span class="t num">${esc(fmt(n.tmin_c))}°</span>
        ${icon(levelIcon(n.sev), "sm")}<span class="l">${esc(levelLabel(n))}</span></div>`).join("")}</div>
  </section>
  ${cropsCard(crops, currentCrop, !!home.source?.stale)}
  <section class="card" aria-labelledby="h-lab">
    <div class="card__head"><h2 id="h-lab">${icon("spray-can")}Fumigar y regar</h2></div>
    <div class="labor"><div class="labor__ic">${icon("spray-can")}</div><div>
      <h3>Fumigar ${fb ? `<span class="q q--${fb.quality}">${fb.quality === "ideal" ? "Ideal" : "Aceptable"}</span>` : ""}</h3>
      ${fb ? `<p><b>${esc(fb.label)}</b>. Viento hasta ${fmtInt(fb.wind_max_kmh)} km/h.</p>` : `<p>No hay horas buenas pronto. El viento pasa de 15 km/h.</p>`}
      <p class="small muted">${esc(lab.fumigation.rule)} Ahora sopla ${fmtInt(lab.fumigation.wind_now_kmh)} km/h.</p></div></div>
    <div class="labor"><div class="labor__ic">${icon("droplets")}</div><div>
      <h3>Regar ${ib ? `<span class="q q--${ib.quality}">${ib.quality === "ideal" ? "Ideal" : "Aceptable"}</span>` : ""}</h3>
      ${ib ? `<p><b>${esc(ib.label)}</b>.</p>` : `<p>Sin ventana buena pronto.</p>`}
      ${lab.irrigation.preventive ? `<p><b>${esc(lab.irrigation.preventive.label)}</b>: ${esc(lab.irrigation.preventive.why)}</p>` : ""}
      <p class="small muted">${esc(lab.irrigation.rule)}</p></div></div>
  </section>
  <section class="card" aria-labelledby="h-now">
    <div class="card__head"><h2 id="h-now">${icon("activity")}Ahora en tu zona (${esc(home.now_peru)})</h2></div>
    <dl class="kv" style="margin:0">
      <div><dt>Temperatura</dt><dd class="num">${esc(fmt(c.t_c))} <small>°C</small></dd></div>
      <div><dt>Humedad del aire</dt><dd class="num">${esc(fmtInt(c.rh))} <small>%</small></dd></div>
      <div><dt>Viento</dt><dd class="num">${esc(fmtInt(c.wind_kmh))} <small>km/h</small></dd></div>
      <div><dt>Dato de</dt><dd style="font-size:17px">${esc(home.source.kind === "simulado" ? "Simulación" : home.source.stale ? "Modelo (archivo)" : "Modelo del equipo")}</dd></div>
    </dl>
    ${home.downscale ? `<div class="downs">${icon("layers")}<div><b>Tu quebrada, en detalle</b><p>${esc(home.downscale.text)}</p>
      <p class="small muted">Mínima de la noche: <b class="num">${esc(fmt(home.downscale.model_tmin_c))} °C</b> con el modelo de 3 km · <b class="num">${esc(fmt(home.downscale.gfs_tmin_c))} °C</b> con el GFS de 27 km.</p></div></div>` : ""}
  </section>${installCard()}`;

  // gráfico: "La noche" (detalle de 18 a 08 h) o "48 horas" (panorama)
  const chartRoot = root.querySelector("#night-chart");
  const drawChart = (range) => {
    if (range === "48" && o?.points?.length) outlookChart(chartRoot, o); else nightChart(chartRoot, t.curve);
    const hint = root.querySelector("#out-hint");
    if (hint) hint.textContent = range === "48" ? "Mira cómo cambia la temperatura en dos días. Toca o desliza para ver cada hora. Las franjas grises son las madrugadas." : "Toca o desliza sobre la línea para ver cada hora. La zona gris es la madrugada más peligrosa.";
  };
  drawChart("noche");
  root.querySelectorAll("[data-range]").forEach((b) => b.addEventListener("click", () => {
    root.querySelectorAll("[data-range]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    drawChart(b.dataset.range);
  }));
  root.querySelector("#btn-install")?.addEventListener("click", async () => { await runInstall(); installNote(root); });
  root.querySelector("#btn-share")?.addEventListener("click", () => onShare?.(home));
  root.querySelectorAll("[data-rem]").forEach((b) => b.addEventListener("click", () => onRemind?.(rems.filter((r) => r.id === b.dataset.rem), home)));
  root.querySelector("#btn-rem-all")?.addEventListener("click", () => onRemind?.(rems, home));
  root.querySelectorAll("[data-pick]").forEach((b) => b.addEventListener("click", () => onPick?.(b.dataset.pick)));
}

// ---- "Llévala en tu teléfono": solo cuando se puede instalar (Android/Chrome) o en iPhone (pasos de Safari)
function installCard() {
  const m = installMode();
  if (!m) return "";
  return `<section class="card" id="sec-install" aria-labelledby="h-install">
    <div class="card__head"><h2 id="h-install">${icon("download")}Llévala en tu teléfono</h2></div>
    <p class="lead" style="margin-bottom:10px">Se abre como una app y, sin señal, sigue mostrando el último pronóstico guardado.</p>
    ${m === "prompt" ? `<button class="btn btn--primary btn--block" type="button" id="btn-install">${icon("download", "sm")}Instalar AllpaVoz</button>`
      : `<ol class="install-steps"><li>En Safari, toca <b>Compartir</b>.</li><li>Elige <b>Agregar a pantalla de inicio</b>.</li></ol>`}
  </section>`;
}
function installNote(root) { if (!installMode()) root.querySelector("#sec-install")?.remove(); }
