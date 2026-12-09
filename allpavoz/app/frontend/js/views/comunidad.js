import { esc, icon, fmtInt } from "../util.js";
import { offlineBanner } from "./common.js";

const OBS = [
  { id: "helo", cls: "helo", ic: "snowflake", t: "Sí, helaron mis cultivos" },
  { id: "no_helo", cls: "no", ic: "shield-check", t: "No helaron" },
  { id: "dano_hojas", cls: "dano", ic: "leaf", t: "Hojas quemadas por el frío" },
];
const obsText = { helo: "Helaron", no_helo: "No helaron", dano_hojas: "Hojas quemadas" };

let bulOpen = false;      // recuerda si el texto del boletín estaba abierto (la pantalla se redibuja al cambiar de idioma)

export function renderComunidad(root, { bulletin, community, lang, queued, mine }, loc, { offline, at, onConfirm, onLang, onListen, onCopy, onShare, onDownload }) {
  const tl = community.tally, b = bulletin;
  const sentences = lang === "qu" ? b.sentences_qu : b.sentences_es;
  const total = Math.max(tl.total, 1);
  root.innerHTML = `<h1 class="sr" id="t-comunidad">Comunidad</h1>
  ${offlineBanner(offline, at)}
  <section class="card" aria-labelledby="h-waze">
    <div class="card__head"><h2 id="h-waze">${icon("users")}Waze del Campo</h2></div>
    <p class="lead" style="margin-bottom:10px">¿Qué pasó esta madrugada en tu chacra? Cuenta un solo aviso por teléfono y puedes cambiarlo.</p>
    <div class="bigbtns" role="group" aria-label="Qué pasó en tu chacra">${OBS.map((o) => `<button type="button" class="bigbtn bigbtn--${o.cls}" data-obs="${o.id}" aria-pressed="${mine === o.id}"><span class="alert__ic">${icon(o.ic)}</span>${esc(o.t)}</button>`).join("")}</div>
    <p id="confirm-msg" class="small" style="margin-top:10px;min-height:22px" role="status" aria-live="polite">${queued ? `${icon("clock", "sm")} Tienes ${queued} aviso(s) guardado(s) en tu teléfono. Se enviarán cuando haya señal.` : ""}</p>
  </section>
  <section class="card" aria-labelledby="h-tally">
    <div class="card__head"><h2 id="h-tally">${icon("map-pin")}Avisos de vecinos en ${esc(loc.district)} (24 h)</h2></div>
    ${tl.total ? `<div class="tally" role="img" aria-label="${tl.helo} helaron, ${tl.no_helo} no helaron, ${tl.dano_hojas} hojas quemadas">
        ${tl.helo ? `<i class="h" style="flex:${tl.helo}">${tl.helo}</i>` : ""}${tl.dano_hojas ? `<i class="d" style="flex:${tl.dano_hojas}">${tl.dano_hojas}</i>` : ""}${tl.no_helo ? `<i class="n" style="flex:${tl.no_helo}">${tl.no_helo}</i>` : ""}</div>
      <div class="leg3" style="margin-top:8px"><span><b style="border-color:#991B1B;color:#991B1B">${tl.helo}</b>Helaron</span><span><b style="border-color:#92400E;color:#92400E">${tl.dano_hojas}</b>Hojas quemadas</span><span><b style="border-color:#166534;color:#166534">${tl.no_helo}</b>No helaron</span></div>`
      : `<p class="muted">Todavía no hay avisos. Sé el primero en contar qué pasó.</p>`}
    <ul class="recent" style="margin-top:8px">${community.recent.map((r) => `<li>${icon(r.observation === "no_helo" ? "shield-check" : r.observation === "helo" ? "snowflake" : "leaf", "sm")}<span><b>${esc(obsText[r.observation])}</b> · ${esc(r.ago)}${r.demo ? " · ejemplo" : ""}</span></li>`).join("")}</ul>
    <p class="small muted">${esc(community.note)}</p>
  </section>
  <section class="card card--radio" aria-labelledby="h-radio">
    <div class="card__head"><h2 id="h-radio">${icon("radio")}Para la radio</h2>
      <div class="seg seg--mini" role="group" aria-label="Idioma del boletín"><button type="button" data-lang="es" aria-pressed="${lang === "es"}" aria-label="Castellano" title="Castellano">ES</button><button type="button" data-lang="qu" aria-pressed="${lang === "qu"}" aria-label="Quechua ancashino" title="Quechua ancashino">QU</button></div></div>
    <p class="small muted">Boletín en ${lang === "qu" ? "quechua ancashino" : "castellano"} de unos ${fmtInt(b.est_seconds)} segundos${b.date_peru ? ` · ${esc(b.date_peru)}` : ""}. Para la radio comunitaria o para mandar por WhatsApp.</p>
    ${lang === "qu" ? `<div class="note" style="margin-top:8px">${icon("triangle-alert")}<p>${esc(b.qu_disclaimer)} La voz del teléfono lee con acento castellano: es una lectura aproximada.</p></div>` : ""}
    <button class="btn btn--primary btn--block" type="button" id="btn-radio" style="margin-top:12px">${icon("volume-2", "sm")}Escuchar boletín</button>
    <div class="share share--3" style="margin-top:8px">
      <button class="btn btn--ghost btn--sm" type="button" id="btn-wa">${icon("message-circle", "sm")}WhatsApp</button>
      <button class="btn btn--ghost btn--sm" type="button" id="btn-copy">${icon("copy", "sm")}Copiar</button>
      <button class="btn btn--ghost btn--sm" type="button" id="btn-dl" aria-label="Descargar para la radio (.txt)">${icon("download", "sm")}.txt</button>
    </div>
    <details class="bul-details"${bulOpen ? " open" : ""}><summary>Leer el texto del boletín</summary>
      <div class="bulletin" id="bulletin" lang="${lang === "qu" ? "qu" : "es"}">${sentences.map((s, i) => `<p data-i="${i}">${esc(s)}</p>`).join("")}</div></details>
  </section>`;
  root.querySelectorAll("[data-obs]").forEach((btn) => btn.addEventListener("click", () => {
    root.querySelectorAll("[data-obs]").forEach((x) => x.setAttribute("aria-pressed", String(x === btn)));
    onConfirm(btn.dataset.obs);
  }));
  root.querySelectorAll("[data-lang]").forEach((btn) => btn.addEventListener("click", () => onLang(btn.dataset.lang)));
  root.querySelector(".bul-details").addEventListener("toggle", (e) => { bulOpen = e.target.open; });   // al cambiar ES/QU el texto sigue abierto
  root.querySelector("#btn-radio").addEventListener("click", () => onListen(sentences, lang));
  root.querySelector("#btn-copy").addEventListener("click", () => onCopy(b.whatsapp));
  root.querySelector("#btn-wa").addEventListener("click", () => onShare(b.whatsapp));
  root.querySelector("#btn-dl").addEventListener("click", () => onDownload(b, lang));
}
