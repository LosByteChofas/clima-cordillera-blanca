// Instalar AllpaVoz en el teléfono (PWA). Android/Chrome: botón de instalación real. iPhone: pasos de Safari.
// Si ya está instalada o el navegador no lo permite, no se muestra nada.
let deferred = null;
const standalone = () => { try { return matchMedia("(display-mode: standalone)").matches || navigator.standalone === true; } catch { return false; } };
const isIOS = () => /iphone|ipad|ipod/i.test(navigator.userAgent || "") && !window.MSStream;

export function initInstall(onChange) {
  window.addEventListener("beforeinstallprompt", (e) => { e.preventDefault(); deferred = e; onChange?.(); });
  window.addEventListener("appinstalled", () => { deferred = null; onChange?.(); });
}
/** "prompt" (botón), "ios" (instrucciones) o null (nada que mostrar). */
export function installMode() {
  if (standalone()) return null;
  if (deferred) return "prompt";
  return isIOS() ? "ios" : null;
}
export async function runInstall() {
  if (!deferred) return false;
  deferred.prompt();
  let ok = false;
  try { ok = (await deferred.userChoice).outcome === "accepted"; } catch { ok = false; }
  deferred = null;
  return ok;
}
