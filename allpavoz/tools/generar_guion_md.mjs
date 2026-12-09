// Genera docs/guion_video_5min.md a partir de app/frontend/js/guion_data.js (fuente única del guion).
// Uso (Node 18 o más nuevo):  node tools/generar_guion_md.mjs
import { copyFileSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const aqui = dirname(fileURLToPath(import.meta.url));
const tmp = join(mkdtempSync(join(tmpdir(), "apv-")), "guion_data.mjs");
copyFileSync(join(aqui, "..", "app", "frontend", "js", "guion_data.js"), tmp);   // .js sin "type: module": se importa como .mjs
const G = await import(pathToFileURL(tmp).href);

const md = (s) => s.replace(/<code>(.*?)<\/code>/g, "`$1`").replace(/<b>(.*?)<\/b>/g, "**$1**");
const tl = G.lineaDeTiempo("normal"), tlL = G.lineaDeTiempo("lento"), tlR = G.lineaDeTiempo("rapido");
const palabras = G.PASOS.reduce((a, p) => a + p.frases.reduce((b, f) => b + (f.t ? G.palabras(f.t) : 0), 0), 0);

let o = `# Guion del video (máximo 5 minutos) · AllpaVoz 3K

> Generado desde \`app/frontend/js/guion_data.js\` (el mismo texto que lee el teleprompter). Si cambias el guion, edita ese archivo y corre \`node tools/generar_guion_md.mjs\`.

**Duración leyendo:** ${G.fmtTiempo(tl.total)} a ritmo normal (${G.fmtTiempo(tlR.total)} rápido · ${G.fmtTiempo(tlL.total)} lento). Límite oficial: ${G.fmtTiempo(G.LIMITE)}. Son ${palabras} palabras.

## Cómo grabarlo (la forma fácil)
1. Abre **https://allpavoz.vercel.app/guion.html** en tu computadora (Chrome o Edge). Es el teleprompter.
2. Pulsa **Abrir la app (ventana para grabar)**: se abre una ventana angosta, como un teléfono. **Esa es la que grabas.** Tienen que ser del mismo navegador.
3. Empieza a grabar solo esa ventana (con micrófono y audio del sistema, para que se oiga la voz de la app).
4. En el teleprompter pulsa **Empezar**. Hay una cuenta regresiva de 3 segundos y la app vuelve sola a Hoy.
5. Lee la frase resaltada. La app se mueve sola: cambia de pantalla, abre el mapa, desliza la lupa, lanza el aviso hablado y el boletín. Cuando salga el recuadro celeste **«La app habla»**, calla hasta que la voz termine (el teleprompter sigue solo).
6. Al final aparece «Fin del guion». Corta la grabación.

**Si la app no se mueve sola** (por ejemplo, grabas desde el celular): quita la marca «La app se mueve sola» y haz a mano lo que dice «Haz esto» en cada paso (abajo).
Teclas del teleprompter: Espacio = empezar o pausar · → siguiente paso · ← paso anterior · R = reiniciar.

## Guion paso a paso
`;
G.PASOS.forEach((p, i) => {
  o += `\n### Paso ${i + 1} · ${p.titulo} (${G.fmtTiempo(tl.pasos[i].start)} a ${G.fmtTiempo(tl.pasos[i].end)})\n**Se ve:** ${p.ve}\n\n`;
  p.frases.forEach((f) => { o += f.pausa != null ? `> 🔊 *${f.nota} (${f.pausa} s)*\n>\n` : `> ${f.t}\n>\n`; });
  o = o.replace(/>\n>\n$/, "");
  o += `\n**Haz esto a mano (si la app no se mueve sola):** ${p.haz.join(" ")}\n`;
});
o += `\n## Antes de grabar\n${G.ANTES.map(([, t]) => `- [ ] ${md(t)}`).join("\n")}\n\n## Después de grabar\n${G.DESPUES.map(([, t]) => `- [ ] ${md(t)}`).join("\n")}\n`;
o += `\n---\nNotas: «0.51879» se lee «cero punto cinco uno ocho siete nueve». «Open-Meteo» se dice «Open Mateo». El puntaje y todo número del ranking deben comprobarse el día de la grabación.\n`;
writeFileSync(join(aqui, "..", "docs", "guion_video_5min.md"), o, "utf8");
console.log(`docs/guion_video_5min.md generado (${tl.total.toFixed(0)} s a ritmo normal)`);
