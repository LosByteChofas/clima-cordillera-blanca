// Recordatorios para el calendario del celular. Uno solo: abre Google Calendar con el evento listo (ahí se elige el calendario).
// Varios: un archivo .ics con alarma para Apple, Outlook u otros. Todo se arma en el teléfono; no se envía nada.
import { peruParts } from "./util.js";

const pad = (n) => String(n).padStart(2, "0");
const stamp = (d) => `${d.getUTCFullYear()}${pad(d.getUTCMonth() + 1)}${pad(d.getUTCDate())}T${pad(d.getUTCHours())}${pad(d.getUTCMinutes())}00Z`;
const esc = (t) => String(t).replace(/\\/g, "\\\\").replace(/;/g, "\;").replace(/,/g, "\\,").replace(/\r?\n/g, "\\n");

// Pliega líneas largas a 75 bytes (RFC 5545), sin cortar un carácter por la mitad.
function fold(line) {
  const enc = new TextEncoder(); if (enc.encode(line).length <= 75) return line;
  const out = []; let cur = "", bytes = 0, limit = 75;
  for (const ch of line) {
    const b = enc.encode(ch).length;
    if (bytes + b > limit) { out.push(cur); cur = ""; bytes = 0; limit = 74; }
    cur += ch; bytes += b;
  }
  if (cur) out.push(cur);
  return out.join("\r\n ");
}

export function futureReminders(list, now = Date.now()) { return (list || []).filter((r) => new Date(r.start_utc).getTime() > now + 2 * 60000); }

export function buildICS(reminders, { place = "", now = new Date() } = {}) {
  const L = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//AllpaVoz 3K//ES", "CALSCALE:GREGORIAN", "METHOD:PUBLISH", "X-WR-CALNAME:AllpaVoz 3K"];
  for (const r of reminders) {
    const st = new Date(r.start_utc), en = new Date(st.getTime() + (r.minutes || 30) * 60000);
    L.push("BEGIN:VEVENT", `UID:${r.id}-${stamp(st)}@allpavoz.app`, `DTSTAMP:${stamp(now)}`, `DTSTART:${stamp(st)}`, `DTEND:${stamp(en)}`,
      `SUMMARY:${esc(r.title)}`, `DESCRIPTION:${esc(r.detail + (place ? ` (${place})` : ""))}`,
      "BEGIN:VALARM", "ACTION:DISPLAY", `DESCRIPTION:${esc(r.title)}`, `TRIGGER:-PT${r.alarm_min || 15}M`, "END:VALARM", "END:VEVENT");
  }
  L.push("END:VCALENDAR");
  return L.map(fold).join("\r\n") + "\r\n";
}

export function googleCalendarURL(r, { place = "" } = {}) {
  const st = new Date(r.start_utc), en = new Date(st.getTime() + (r.minutes || 30) * 60000), e = encodeURIComponent;
  return "https://calendar.google.com/calendar/render?action=TEMPLATE" + `&text=${e(r.title)}&dates=${stamp(st)}/${stamp(en)}&details=${e(r.detail || "")}` + (place ? `&location=${e(place)}` : "");
}

export function downloadICS(reminders, { place, name = "recordatorios-allpavoz" } = {}) {
  const url = URL.createObjectURL(new Blob([buildICS(reminders, { place })], { type: "text/calendar;charset=utf-8" }));
  const a = document.createElement("a"); a.href = url; a.download = `${name}.ics`; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

const DIA = ["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"];
export function whenText(iso, now = new Date()) {   // "Hoy 4:30 p. m." / "Mañana 8:00 a. m." / "lunes 14, 8:00 a. m." (hora de Perú)
  const t = new Date(iso), a = peruParts(t), b = peruParts(now);
  const day0 = Date.UTC(b.y, b.m - 1, b.d), day1 = Date.UTC(a.y, a.m - 1, a.d), diff = Math.round((day1 - day0) / 86400000);
  const wd = DIA[new Date(Date.UTC(a.y, a.m - 1, a.d)).getUTCDay()];
  const lab = diff === 0 ? "Hoy" : diff === 1 ? "Mañana" : `${wd} ${a.d}`;
  return `${lab}, ${a.h % 12 || 12}:${pad(a.min)} ${a.h < 12 ? "a. m." : "p. m."}`;
}
