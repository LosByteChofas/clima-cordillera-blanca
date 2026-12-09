// AllpaVoz 3K - service worker: abre la app sin señal. Los datos de la API se guardan aparte (localStorage, ver js/api.js).
const V = "apv-shell-v6";
const SHELL = ["./", "index.html", "manifest.json", "css/tokens.css", "css/app.css", "css/jurado.css",
  "js/app.js", "js/api.js", "js/audio.js", "js/charts.js", "js/jury.js", "js/install.js", "js/maprender.js", "js/reminders.js", "js/state.js", "js/util.js",
  "js/views/common.js", "js/views/hoy.js", "js/views/sembrar.js", "js/views/mapa.js", "js/views/comunidad.js",
  "assets/icons/sprite.svg", "assets/laguna-poster.jpg", "assets/icon-192.png",
  "assets/fonts/plus-jakarta-sans-latin-400-normal.woff2", "assets/fonts/plus-jakarta-sans-latin-500-normal.woff2",
  "assets/fonts/plus-jakarta-sans-latin-600-normal.woff2", "assets/fonts/plus-jakarta-sans-latin-700-normal.woff2",
  "assets/fonts/plus-jakarta-sans-latin-800-normal.woff2"];
self.addEventListener("install", (e) => { e.waitUntil(caches.open(V).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting())); });
self.addEventListener("activate", (e) => { e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== V).map((k) => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener("fetch", (e) => {
  const r = e.request, u = new URL(r.url);
  if (r.method !== "GET" || u.origin !== location.origin) return;
  if (u.pathname.startsWith("/api/") || u.pathname.endsWith(".mp4")) return;      // la API y el video no se cachean aquí
  e.respondWith(fetch(r).then((resp) => { if (resp.ok) { const cp = resp.clone(); caches.open(V).then((c) => c.put(r, cp)); } return resp; }).catch(() => caches.match(r).then((m) => m || caches.match("index.html"))));
});
