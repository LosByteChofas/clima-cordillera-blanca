// Motor de audio doble: voz (Web Speech API) + tonos (Web Audio API) con subtítulos sincronizados.
// Si el navegador bloquea o no tiene voz, un "watchdog" de 900 ms pasa a modo solo-texto sin silencio mudo.
import { sleep } from "./util.js";

const A = { ctx: null, voices: [], token: 0, unlocked: false, broken: false, onCaption: () => {}, speaking: false };
const hasTTS = typeof window !== "undefined" && "speechSynthesis" in window && "SpeechSynthesisUtterance" in window;

function loadVoices() { if (hasTTS) A.voices = speechSynthesis.getVoices() || []; }
if (hasTTS) { loadVoices(); speechSynthesis.addEventListener?.("voiceschanged", loadVoices); }

export function pickVoice(lang = "es") {
  loadVoices();
  const order = ["es-PE", "es-419", "es-US", "es-MX", "es-CO", "es-AR", "es-ES", "es"];
  for (const l of order) {
    const v = A.voices.find((x) => x.lang?.replace("_", "-").toLowerCase().startsWith(l.toLowerCase()));
    if (v) return v;
  }
  return null;
}

// El audio exige un gesto del usuario: se "desbloquea" en el primer toque.
export function unlock() {
  if (A.unlocked) return;
  A.unlocked = true;
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC) { A.ctx = A.ctx || new AC(); A.ctx.resume?.(); }
  } catch { /* sin Web Audio */ }
  try { if (hasTTS) { const u = new SpeechSynthesisUtterance(" "); u.volume = 0; speechSynthesis.speak(u); } } catch { /* ignorar */ }
}
export const setCaptionHandler = (fn) => { A.onCaption = fn; };
export const isSpeaking = () => A.speaking;
export const voiceInfo = () => ({ tts: hasTTS, voice: pickVoice()?.name || null, broken: A.broken, ctx: !!A.ctx });

function beep(freq, t0, dur, type = "sine", gain = 0.18) {
  const c = A.ctx; if (!c) return;
  const o = c.createOscillator(), g = c.createGain();
  o.type = type; o.frequency.value = freq;
  g.gain.setValueAtTime(0.0001, c.currentTime + t0);
  g.gain.exponentialRampToValueAtTime(gain, c.currentTime + t0 + 0.02);
  g.gain.exponentialRampToValueAtTime(0.0001, c.currentTime + t0 + dur);
  o.connect(g).connect(c.destination);
  o.start(c.currentTime + t0); o.stop(c.currentTime + t0 + dur + 0.03);
}
export function tone(kind) {
  try {
    if (!A.ctx) unlock();
    if (!A.ctx) return;
    if (A.ctx.state === "suspended") A.ctx.resume();
    if (kind === "confirm") { beep(660, 0, 0.14); beep(880, 0.14, 0.2); }
    else if (kind === "alert") { [0, 0.28, 0.56].forEach((t) => { beep(880, t, 0.16, "triangle", 0.22); beep(660, t + 0.14, 0.12, "triangle", 0.2); }); }
    else if (kind === "radio") { beep(392, 0, 0.18, "sine", 0.16); beep(523, 0.2, 0.18, "sine", 0.16); beep(659, 0.4, 0.3, "sine", 0.16); }
    else if (kind === "tap") { beep(520, 0, 0.06, "sine", 0.1); }
  } catch { /* ignorar */ }
}

export function splitSentences(text) {
  return String(text).replace(/\s+/g, " ").match(/[^.!?]+[.!?]*/g)?.map((s) => s.trim()).filter(Boolean) || [];
}
const estMs = (t) => Math.max(1400, t.split(/\s+/).length * 430);

function utter(text, { lang = "es", rate = 0.95 }, token) {
  return new Promise((resolve) => {
    if (!hasTTS || A.broken) return resolve(false);
    let started = false, done = false;
    const finish = (v) => { if (!done) { done = true; clearTimeout(wd); resolve(v); } };
    const u = new SpeechSynthesisUtterance(text);
    const v = pickVoice(lang);
    if (v) { u.voice = v; u.lang = v.lang; } else u.lang = "es-PE";
    u.rate = rate; u.pitch = 1; u.volume = 1;
    u.onstart = () => { started = true; clearTimeout(wd); };
    u.onend = () => finish(started);
    u.onerror = () => finish(false);
    const wd = setTimeout(() => { if (!started) { try { speechSynthesis.cancel(); } catch { /* ignorar */ } A.broken = true; finish(false); } }, 900);
    try { speechSynthesis.cancel(); speechSynthesis.resume?.(); speechSynthesis.speak(u); } catch { finish(false); }
    // si el usuario detiene, token cambia: cancelar
    const iv = setInterval(() => { if (token !== A.token || done) { clearInterval(iv); if (!done) { try { speechSynthesis.cancel(); } catch { /* ignorar */ } finish(false); } } }, 120);
  });
}

// speak(["frase 1","frase 2"] | "texto largo", {label, lang, rate, chime, onSentence})
export async function speak(input, opts = {}) {
  const sentences = Array.isArray(input) ? input : splitSentences(input);
  if (!sentences.length) return;
  stop(false);
  const token = ++A.token;
  A.speaking = true;
  if (opts.chime !== false) { tone(opts.chime || "radio"); await sleep(opts.chime === "alert" ? 900 : 650); }
  if (token !== A.token) return;
  let mode = A.broken || !hasTTS ? "texto" : "voz";
  for (let i = 0; i < sentences.length; i++) {
    if (token !== A.token) return;
    const s = sentences[i];
    A.onCaption({ active: true, i, n: sentences.length, text: s, mode, label: opts.label || "", approx: !!opts.approx });
    opts.onSentence?.(i, s);
    const ok = mode === "voz" ? await utter(s, opts, token) : false;
    if (token !== A.token) return;
    if (!ok) {
      mode = "texto";
      A.onCaption({ active: true, i, n: sentences.length, text: s, mode, label: opts.label || "", approx: !!opts.approx });
      await sleep(estMs(s));
    }
  }
  if (token === A.token) { A.speaking = false; A.onCaption({ active: false }); opts.onSentence?.(-1, ""); tone("tap"); }
}
export function stop(emit = true) {
  A.token++;
  A.speaking = false;
  try { if (hasTTS) speechSynthesis.cancel(); } catch { /* ignorar */ }
  if (emit) A.onCaption({ active: false });
}
