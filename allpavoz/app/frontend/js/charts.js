// Gráfico de la noche (línea fina, 0 °C de referencia, ventana 01-06 h, tooltip, tabla accesible).
import { esc, fmt } from "./util.js";

export function nightChart(root, curve, { tmin, tminTime } = {}) {
  if (!curve?.length) { root.innerHTML = '<p class="muted">Sin datos para la noche.</p>'; return; }
  const W = 360, H = 210, L = 38, R = 12, T = 16, B = 30;
  const temps = curve.map((p) => p.t_c);
  const okIdx = curve.map((p, i) => (p.suspect ? -1 : i)).filter((i) => i >= 0);   // valores aislados del modelo: no se trazan
  const lo0 = Math.min(...okIdx.map((i) => temps[i]), -1), hi0 = Math.max(...okIdx.map((i) => temps[i]), 3);
  let lo = Math.floor(lo0 - 2), hi = Math.ceil(hi0 + 1);
  if ((hi - lo) % 2) hi += 1;
  const x = (i) => L + (i * (W - L - R)) / (curve.length - 1);
  const y = (v) => T + ((hi - v) * (H - T - B)) / (hi - lo);
  const pts = curve.map((p, i) => [x(i), y(p.t_c)]);
  const path = okIdx.map((i, k) => (k ? "L" : "M") + pts[i][0].toFixed(1) + " " + pts[i][1].toFixed(1)).join(" ");
  const inW = curve.map((p, i) => (p.in_window ? i : -1)).filter((i) => i >= 0);
  const bandX = inW.length ? [x(inW[0]) - (x(1) - x(0)) / 2, x(inW[inW.length - 1]) + (x(1) - x(0)) / 2] : null;
  const ticks = []; for (let v = lo; v <= hi; v += 2) ticks.push(v);
  const winOk = okIdx.filter((i) => curve[i].in_window);
  const poolIdx = winOk.length ? winOk : okIdx;
  const minIdx = poolIdx.reduce((m, i) => (temps[i] < temps[m] ? i : m), poolIdx[0]);
  const labelUp = pts[minIdx][1] < H - B - 34;
  const lblY = labelUp ? pts[minIdx][1] + 26 : pts[minIdx][1] - 14;
  const lblX = Math.min(Math.max(pts[minIdx][0], L + 60), W - R - 60);
  const xt = curve.map((p, i) => ({ i, h: parseInt(p.hour_peru, 10) })).filter((o) => o.h % 2 === 0);
  const desc = `Temperatura hora por hora entre las ${curve[0].hour_peru} y las ${curve[curve.length - 1].hour_peru}. Mínima ${fmt(Math.min(...temps))} grados.`;

  root.innerHTML = `
  <div class="chart" data-chart>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(desc)}" tabindex="0">
      ${bandX ? `<rect class="band" x="${bandX[0].toFixed(1)}" y="${T}" width="${(bandX[1] - bandX[0]).toFixed(1)}" height="${H - T - B}" rx="4"/>` : ""}
      <g class="axis">
        ${ticks.map((v) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v === 0 ? "0" : fmt(v, 0)}</text>`).join("")}
        ${xt.map((o) => `<text x="${x(o.i)}" y="${H - 8}" text-anchor="middle">${String(o.h).padStart(2, "0")} h</text>`).join("")}
        <text x="${L}" y="11" text-anchor="start">°C</text>
      </g>
      <line class="frost" x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}"/>
      <path class="area" d="${path} L${pts[okIdx[okIdx.length - 1]][0]} ${y(lo)} L${pts[okIdx[0]][0]} ${y(lo)}Z"/>
      <path class="line" d="${path}"/>
      ${curve.map((p, i) => (p.suspect ? `<circle class="odd" cx="${pts[i][0]}" cy="${Math.min(Math.max(pts[i][1], T), H - B)}" r="3.5"/>` : "")).join("")}
      <line class="cross" data-cross x1="0" x2="0" y1="${T}" y2="${H - B}"/>
      <circle class="dot" cx="${pts[minIdx][0]}" cy="${pts[minIdx][1]}" r="5"/>
      <text class="lbl" x="${lblX}" y="${lblY}" text-anchor="middle" paint-order="stroke" stroke="#fff" stroke-width="4">Mínima ${esc(fmt(temps[minIdx]))} °C</text>
    </svg>
    <div class="tip" data-tip role="presentation"></div>
  </div>
  <div class="legend" aria-hidden="true"><span><i></i>Temperatura</span><span><i class="dash"></i>0 °C: hielo</span><span><i class="bandk"></i>01:00 a 06:00</span></div>
  <button class="btn btn--ghost btn--block" type="button" data-toggle-table style="margin-top:10px" aria-expanded="false">Ver como tabla</button>
  <div data-table hidden style="margin-top:10px">
    <table class="data"><caption class="sr">Temperatura y humedad por hora</caption>
      <thead><tr><th scope="col">Hora (Perú)</th><th scope="col">UTC</th><th scope="col">Temp.</th><th scope="col">Humedad</th></tr></thead>
      <tbody>${curve.map((p) => `<tr><td>${esc(p.hour_peru)}</td><td>${esc(p.hour_utc)}</td><td class="num">${esc(fmt(p.t_c))} °C</td><td class="num">${esc(p.rh)} %</td></tr>`).join("")}</tbody>
    </table>
  </div>`;

  const svg = root.querySelector("svg"), cross = root.querySelector("[data-cross]"), tip = root.querySelector("[data-tip]"), wrap = root.querySelector("[data-chart]");
  const show = (i) => {
    const p = curve[i], cx = x(i);
    cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.style.opacity = 1;
    const r = svg.getBoundingClientRect(), k = r.width / W;
    tip.innerHTML = `<b>${esc(fmt(p.t_c))} °C</b><i></i>${esc(p.hour_peru)} Perú · ${esc(p.hour_utc)} UTC<br>Humedad ${esc(p.rh)} %${p.suspect ? "<br><em>Dato aislado del modelo: no se usa en el aviso</em>" : ""}`;
    tip.style.left = Math.min(Math.max(cx * k, 80), r.width - 80) + "px";
    tip.style.top = Math.max(pts[i][1] * k - 12, 56) + "px";
    tip.style.opacity = 1; svg.dataset.i = i;
  };
  const hide = () => { cross.style.opacity = 0; tip.style.opacity = 0; };
  const idxAt = (clientX) => { const r = svg.getBoundingClientRect(); const px = ((clientX - r.left) / r.width) * W; return Math.max(0, Math.min(curve.length - 1, Math.round(((px - L) / (W - L - R)) * (curve.length - 1)))); };
  svg.addEventListener("pointermove", (e) => show(idxAt(e.clientX)));
  svg.addEventListener("pointerdown", (e) => show(idxAt(e.clientX)));
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault(); const i = Number(svg.dataset.i ?? minIdx) + (e.key === "ArrowRight" ? 1 : -1); show(Math.max(0, Math.min(curve.length - 1, i)));
  });
  svg.addEventListener("blur", hide);
  const btn = root.querySelector("[data-toggle-table]"), tbl = root.querySelector("[data-table]");
  btn.addEventListener("click", () => { const open = tbl.hidden; tbl.hidden = !open; btn.textContent = open ? "Ocultar tabla" : "Ver como tabla"; btn.setAttribute("aria-expanded", String(open)); });
}

// Próximas 48 horas: línea fina, 0 °C de referencia, franjas de madrugada (01 a 06 h), madrugada más fría marcada,
// tooltip por hora, teclado y tabla accesible. Usa los mismos estilos que el gráfico de la noche.
export function outlookChart(root, o) {
  const pts = o?.points || [];
  if (!pts.length) { root.innerHTML = '<p class="muted">Sin datos de pronóstico.</p>'; return; }
  const n = pts.length, W = 360, H = 224, L = 38, R = 12, T = 18, B = 44;
  const temps = pts.map((p) => p.t_c);
  const okIdx = pts.map((p, i) => (p.suspect ? -1 : i)).filter((i) => i >= 0);   // valores aislados del modelo: no se trazan
  const okT = okIdx.map((i) => temps[i]);
  const step = Math.max(...okT) - Math.min(...okT) > 14 ? 4 : 2;
  let lo = Math.floor((Math.min(...okT, -1) - 1) / step) * step, hi = Math.ceil((Math.max(...okT, 3) + 1) / step) * step;
  const x = (i) => L + (i * (W - L - R)) / Math.max(n - 1, 1);
  const y = (v) => T + ((hi - v) * (H - T - B)) / (hi - lo);
  const P = pts.map((p, i) => [x(i), y(p.t_c)]);
  const path = okIdx.map((i, k) => (k ? "L" : "M") + P[i][0].toFixed(1) + " " + P[i][1].toFixed(1)).join(" ");
  const half = n > 1 ? (x(1) - x(0)) / 2 : 4;
  const bands = []; let s0 = null;
  pts.forEach((p, i) => { if (p.in_window && s0 === null) s0 = i; if (s0 !== null && (!p.in_window || i === n - 1)) { bands.push([s0, p.in_window ? i : i - 1]); s0 = null; } });
  const ticks = []; for (let v = lo; v <= hi; v += step) ticks.push(v);
  const ci = Number.isInteger(o.coldest_idx) ? o.coldest_idx : okIdx.reduce((m, i) => (temps[i] < temps[m] ? i : m), okIdx[0]);
  const room = P[ci][1] < H - B - 34;
  const lblY = room ? P[ci][1] + 26 : P[ci][1] - 14, lblX = Math.min(Math.max(P[ci][0], L + 50), W - R - 50);
  const mid = pts.map((p, i) => (p.h === 0 ? i : -1)).filter((i) => i >= 0);
  const hrs = pts.map((p, i) => ({ i, h: p.h })).filter((q) => q.h % 6 === 0);
  // etiqueta del día al comienzo de cada día (la primera solo si el tramo inicial es largo: no se pisan los textos)
  const firstMid = mid.find((i) => i > 0);
  const dayTags = [...(firstMid === undefined || firstMid >= 9 ? [{ i: 0, t: pts[0].day }] : []), ...mid.filter((i) => i > 0).map((i) => ({ i, t: pts[i].day }))];
  const desc = `Temperatura hora por hora durante las próximas ${n} horas. ${o.headline || ""}`;

  root.innerHTML = `
  <div class="chart" data-chart>
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(desc)}" tabindex="0">
      ${bands.map(([a, b]) => { const x0 = Math.max(L, x(a) - half), x1 = Math.min(W - R, x(b) + half); return `<rect class="band" x="${x0.toFixed(1)}" y="${T}" width="${(x1 - x0).toFixed(1)}" height="${H - T - B}" rx="4"/>`; }).join("")}
      <g class="axis">
        ${ticks.map((v) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v === 0 ? "0" : fmt(v, 0)}</text>`).join("")}
        ${mid.filter((i) => i > 0).map((i) => `<line class="midnight" x1="${x(i)}" x2="${x(i)}" y1="${T}" y2="${H - B + 6}"/>`).join("")}
        ${hrs.map((q) => `<text x="${x(q.i)}" y="${H - 24}" text-anchor="middle">${q.h} h</text>`).join("")}
        ${dayTags.map((d) => `<text class="daytag" x="${d.i === 0 ? L : x(d.i) + 4}" y="${H - 8}" text-anchor="start">${esc(d.t)}</text>`).join("")}
        <text x="${L}" y="11" text-anchor="start">°C</text>
      </g>
      <line class="frost" x1="${L}" x2="${W - R}" y1="${y(0)}" y2="${y(0)}"/>
      <path class="area" d="${path} L${P[okIdx[okIdx.length - 1]][0]} ${y(lo)} L${P[okIdx[0]][0]} ${y(lo)}Z"/>
      <path class="line" d="${path}"/>
      ${pts.map((p, i) => (p.suspect ? `<circle class="odd" cx="${P[i][0]}" cy="${Math.min(Math.max(P[i][1], T), H - B)}" r="3.5"/>` : "")).join("")}
      ${Number.isInteger(o.now_idx) && o.now_idx >= 0 && o.now_idx < n ? `<line class="nowline" x1="${x(o.now_idx)}" x2="${x(o.now_idx)}" y1="${T}" y2="${H - B}"/><text class="nowlbl" x="${x(o.now_idx) + (x(o.now_idx) < L + 30 ? 4 : 0)}" y="${T - 6}" text-anchor="${x(o.now_idx) < L + 30 ? "start" : "middle"}" paint-order="stroke" stroke="#fff" stroke-width="4">Ahora</text>` : ""}
      <line class="cross" data-cross x1="0" x2="0" y1="${T}" y2="${H - B}"/>
      <circle class="dot" cx="${P[ci][0]}" cy="${P[ci][1]}" r="5"/>
      <text class="lbl" x="${lblX}" y="${lblY}" text-anchor="middle" paint-order="stroke" stroke="#fff" stroke-width="4">Mínima ${esc(fmt(pts[ci].t_c))} °C</text>
    </svg>
    <div class="tip" data-tip role="presentation"></div>
  </div>
  <div class="legend" aria-hidden="true"><span><i></i>Temperatura</span><span><i class="dash"></i>0 °C: hielo</span><span><i class="bandk"></i>Madrugada 01 a 06 h</span>${pts.some((p) => p.suspect) ? `<span><i class="oddk"></i>Dato dudoso: no se usa</span>` : ""}</div>
  <button class="btn btn--ghost btn--block" type="button" data-toggle-table style="margin-top:10px" aria-expanded="false">Ver como tabla</button>
  <div data-table hidden style="margin-top:10px;max-height:300px;overflow:auto">
    <table class="data"><caption class="sr">Temperatura, humedad y viento por hora</caption>
      <thead><tr><th scope="col">Hora (Perú)</th><th scope="col">Temp.</th><th scope="col">Humedad</th><th scope="col">Viento</th></tr></thead>
      <tbody>${pts.map((p) => `<tr><td>${esc(p.hour_peru)}</td><td class="num">${esc(fmt(p.t_c))} °C${p.suspect ? " (dato aislado)" : ""}</td><td class="num">${esc(p.rh)} %</td><td class="num">${esc(p.wind_kmh)} km/h</td></tr>`).join("")}</tbody>
    </table>
  </div>`;

  const svg = root.querySelector("svg"), cross = root.querySelector("[data-cross]"), tip = root.querySelector("[data-tip]");
  const show = (i) => {
    const p = pts[i], cx = x(i);
    cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.style.opacity = 1;
    const r = svg.getBoundingClientRect(), k = r.width / W;
    tip.innerHTML = `<b>${esc(fmt(p.t_c))} °C</b><i></i>${esc(p.hour_peru)} (Perú)<br>Humedad ${esc(p.rh)} % · Viento ${esc(p.wind_kmh)} km/h${p.suspect ? "<br><em>Dato aislado del modelo: no se usa en el aviso</em>" : ""}`;
    tip.style.left = Math.min(Math.max(cx * k, 90), r.width - 90) + "px";
    tip.style.top = Math.max(P[i][1] * k - 12, 56) + "px";
    tip.style.opacity = 1; svg.dataset.i = i;
  };
  const hide = () => { cross.style.opacity = 0; tip.style.opacity = 0; };
  const idxAt = (clientX) => { const r = svg.getBoundingClientRect(); const px = ((clientX - r.left) / r.width) * W; return Math.max(0, Math.min(n - 1, Math.round(((px - L) / (W - L - R)) * (n - 1)))); };
  svg.addEventListener("pointermove", (e) => show(idxAt(e.clientX)));
  svg.addEventListener("pointerdown", (e) => show(idxAt(e.clientX)));
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault(); const i = Number(svg.dataset.i ?? ci) + (e.key === "ArrowRight" ? 1 : -1); show(Math.max(0, Math.min(n - 1, i)));
  });
  svg.addEventListener("blur", hide);
  const btn = root.querySelector("[data-toggle-table]"), tbl = root.querySelector("[data-table]");
  btn.addEventListener("click", () => { const open = tbl.hidden; tbl.hidden = !open; btn.textContent = open ? "Ocultar tabla" : "Ver como tabla"; btn.setAttribute("aria-expanded", String(open)); });
}
