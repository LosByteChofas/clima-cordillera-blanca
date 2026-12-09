// Guion del video pitch (máximo 5 minutos). FUENTE ÚNICA:
//   - lo lee el teleprompter (guion.html), que además mueve la app abierta con ?demo=1;
//   - docs/guion_video_5min.md se genera a partir de este archivo (tools/generar_guion_md.mjs).
// Cada frase puede traer acciones (do) que la app ejecuta cuando esa frase empieza:
//   reset · mode:chacra|jurado · tab:hoy|sembrar|mapa|comunidad · scenario:real|helada_negra|... · offline:on|off · lang:es|qu
//   click:SELECTOR · listen:SELECTOR:segundosMáx:frasesMáx · scroll:SELECTOR (con ? delante es opcional: si no existe, se omite) · open:SELECTOR · lupa:desde:hasta:ms · stopvoice
// Una "pausa" es un silencio del narrador mientras la app habla o muestra algo.

export const RITMO = { lento: 1.9, normal: 2.2, rapido: 2.5 };   // palabras por segundo al leer
export const LIMITE = 300;                                        // 5:00, límite oficial del video
export const META = 285;                                          // 4:45: margen para respirar
export const GAP_FRASE = 0.35;                                    // aire entre frases (s)
export const GAP_PASO = 1.0;                                      // al cambiar de paso: la app navega (s)

export const PASOS = [
  {
    id: "problema", titulo: "El problema y el usuario", ve: "Pantalla Hoy con el video de la laguna de fondo.",
    haz: ["Abre la app en Hoy (Huaraz) y déjala quieta unos segundos."],
    frases: [
      { t: "Somos Los ByteChofas, del Hackathon IA PUCP." },
      { t: "En el Callejón de Huaylas, una helada de una sola madrugada puede arruinar la papa de una familia." },
      { t: "Pensamos en esas familias agricultoras y en las juntas de regantes de Huaraz, Carhuaz, Yungay y Caraz." },
      { t: "Pero los pronósticos globales ven celdas de 27 kilómetros: no distinguen la quebrada de la ladera." },
      { t: "Esta es AllpaVoz 3K: un pronóstico que el agricultor puede escuchar." },
    ],
  },
  {
    id: "modelo", titulo: "El modelo (capa 1)", ve: "Vista Jurado: diagrama de las dos capas y Efecto Lupa Andina; el control se desliza solo del GFS al modelo.",
    haz: ["Toca el icono de lupa de arriba (Vista Jurado).", "Baja hasta «Efecto Lupa Andina» y toca «Pico de helada · 04:00».", "Arrastra el control del centro de izquierda a derecha."],
    frases: [
      { t: "La capa uno es nuestro ensamble de 54 redes neuronales, el mismo de nuestra entrega en Kaggle, con puntaje público de 0.51879.", do: ["mode:jurado"] },
      { t: "Lo entrenamos solo con la data oficial y lo validamos con corte temporal." },
      { t: "Toma el GFS, de 27 kilómetros, y lo baja a 3 kilómetros: 2 450 celdas sobre el relieve real.", do: ["scroll:#j-h-lupa", "click:#j-pico"] },
      { t: "Mira cómo, al mover el control, aparecen las hondonadas frías que el GFS no ve.", do: ["lupa:0.08:0.92:5200"] },
      { t: "La capa dos son reglas agronómicas que convierten esos números en decisiones." },
    ],
  },
  {
    id: "hoy", titulo: "Hoy: una frase y una voz", ve: "Hoy con helada negra simulada (chip «Simulación»): aviso hablado, Qué hacer, hora por hora y Mis cultivos.",
    haz: ["Vista Jurado → «Qué pronóstico ver» → «Simulación: helada negra». Vuelve con «App».", "Toca «Escuchar aviso» y calla mientras habla.", "Baja a «Qué hacer», «Temperatura hora por hora» y «Mis cultivos»."],
    frases: [
      { t: "Para ensayar una noche de helada usamos una simulación, y la app la marca en pantalla.", do: ["scenario:helada_negra", "mode:chacra", "tab:hoy"] },
      { t: "Lo primero que ve el agricultor es una frase y una voz." },
      { pausa: 21, nota: "La app habla el aviso completo: calla hasta que termine.", do: ["listen:#btn-listen:24:99"] },
      { t: "Si es helada negra, la que no deja escarcha y es la más difícil de notar, la app lo avisa antes de que ocurra.", do: ["stopvoice", "scroll:?.alert"] },
      { t: "Después, qué hacer y a qué hora,", do: ["scroll:#sec-todo"] },
      { t: "con recordatorios para el calendario del teléfono, que suenan aunque la app esté cerrada.", do: ["scroll:?#sec-rem"] },
      { t: "Más abajo, la temperatura hora por hora,", do: ["scroll:#h-noche"] },
      { t: "y cada cultivo con su propio límite de daño: unos en riesgo, otros con cuidado.", do: ["scroll:#h-crops"] },
    ],
  },
  {
    id: "sembrar", titulo: "Sembrar y dónde", ve: "Sembrar (decisión y Plan B) y luego Dónde: mapa con mejores zonas, zonas a evitar y «¿Cómo elegimos estas zonas?».",
    haz: ["Toca «Sembrar» y muestra la decisión y el Plan B.", "Toca «Dónde», alterna «Riesgo de helada» y «Temperatura mínima».", "Abre «¿Cómo elegimos estas zonas?»."],
    frases: [
      { t: "Antes de sembrar, la app dice si conviene o si hay que esperar, y da un Plan B.", do: ["tab:sembrar"] },
      { t: "El mapa muestra dónde sembrar, hasta 18 kilómetros de tu chacra:", do: ["tab:mapa"] },
      { t: "los números verdes son las mejores zonas, y las letras rojas, las que hay que evitar." },
      { t: "Y no es magia: aquí se abre cómo elegimos, con la temperatura de daño de cada cultivo, su altura y evitando las hondonadas frías.", do: ["scroll:#how", "open:#how"] },
      { t: "Todo con iconos y tramas, no solo color, para leerse con sol fuerte." },
    ],
  },
  {
    id: "comunidad", titulo: "Comunidad, radio y sin señal", ve: "Comunidad: avisos de vecinos y boletín para la radio (castellano y quechua); luego el chip «Sin señal».",
    haz: ["Toca «Comunidad». Muestra «Waze del Campo».", "Baja a «Para la radio», toca «Escuchar boletín» unos segundos y cambia a QU.", "Activa modo avión (o Vista Jurado → «Simular sin señal») y muestra que sigue funcionando."],
    frases: [
      { t: "En Comunidad, los vecinos avisan qué pasó en su chacra: cuenta un solo aviso por teléfono y se marca como sin verificar. Orienta, no es estadística.", do: ["tab:comunidad"] },
      { t: "Y cada mañana la app arma un boletín de menos de un minuto para la radio comunitaria, en castellano y en quechua ancashino.", do: ["scroll:#h-radio"] },
      { pausa: 7, nota: "La app empieza a leer el boletín: calla unos segundos.", do: ["listen:#btn-radio:8:1"] },
      { t: "El quechua es referencial y lo validaremos con hablantes.", do: ["stopvoice", "click:[data-lang=qu]"] },
      { t: "Y como en las quebradas no hay señal, la app se instala en el teléfono y sigue mostrando el último pronóstico guardado.", do: ["offline:on"] },
    ],
  },
  {
    id: "honestidad", titulo: "Honestidad del dato", ve: "Vista Jurado → «Pronóstico del modelo»: fecha de la corrida, equipo y archivo; chip Archivo o Simulación.",
    haz: ["Vista Jurado → «Qué pronóstico ver» → «Pronóstico real del modelo».", "Baja a «Pronóstico del modelo» y toca «Consultar el pronóstico del modelo»."],
    frases: [
      { t: "Somos honestos con el dato: si el pronóstico es de otro día, la app lo dice con su fecha; si es simulación, lo marca.", do: ["offline:off", "lang:es", "scenario:real", "mode:jurado", "scroll:#j-h-live"] },
      { t: "Las redes corrieron en una GPU con el GFS de Open-Meteo, y la app lee ese resultado guardado: no lo maquillamos.", do: ["click:#j-live"] },
      { t: "Aquí: fecha de la corrida, equipo y archivo." },
    ],
  },
  {
    id: "cierre", titulo: "Por qué es distinto y próximos pasos", ve: "De vuelta en Hoy, con el logo.",
    haz: ["Vuelve a Hoy y quédate quieto mientras cierras."],
    frases: [
      { t: "A diferencia de una app de clima común, no entrega un número suelto: entrega una decisión por cultivo, hablada y que funciona sin señal.", do: ["mode:chacra", "tab:hoy", "scroll:top"] },
      { t: "Próximos pasos: calibrar con estaciones del SENAMHI, avisar por WhatsApp a las juntas de regantes y validar el quechua con hablantes." },
      { t: "AllpaVoz 3K: la ciencia del clima, en la voz del agricultor. Gracias." },
    ],
  },
];

// ---------------------------------------------------------------- línea de tiempo (se calcula igual en el teleprompter, las pruebas y los documentos)
export const palabras = (s) => (s.match(/\S+/g) || []).length;

export function lineaDeTiempo(ritmo = "normal") {
  const wps = RITMO[ritmo] || RITMO.normal;
  const items = []; let t = 0;
  PASOS.forEach((p, pi) => {
    if (pi > 0) t += GAP_PASO;
    const inicioPaso = t;
    p.frases.forEach((f, fi) => {
      const dur = f.pausa != null ? f.pausa : palabras(f.t) / wps + GAP_FRASE;
      items.push({ paso: pi, frase: fi, start: t, dur, end: t + dur, pausa: f.pausa != null, texto: f.t || f.nota, do: f.do || [] });
      t += dur;
    });
    p.start = inicioPaso; p.end = t;
  });
  return { items, total: t, pasos: PASOS.map((p) => ({ id: p.id, start: p.start, end: p.end })) };
}

export const fmtTiempo = (s) => { s = Math.max(0, Math.round(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

// ---------------------------------------------------------------- listas (las muestra el teleprompter y las copia docs/guion_video_5min.md)
export const ANTES = [
  ["pron", "Pronóstico de hoy: en la PC del modelo corre <code>python app\\export_snapshot.py</code> y sube <code>app/static/snapshot.json</code> al repositorio (la app lo toma en menos de 10 minutos). Si no puedes, graba igual: la app muestra la fecha del pronóstico y el guion ya lo dice."],
  ["abrir", "Pulsa <b>Abrir la app</b>: se abre una ventana angosta, como un teléfono. <b>Esa</b> es la ventana que vas a grabar."],
  ["audio", "Sube el volumen de la computadora para que se oiga la voz de la app y pruébala una vez («Escuchar aviso»). Cierra otras pestañas con sonido y activa No molestar."],
  ["mic", "Prueba el micrófono: di una frase y mira que el medidor se mueva."],
  ["grab", "Graba solo la ventana de la app, con micrófono y audio del sistema (Xbox Game Bar: <code>Win+G</code>; también OBS, Loom o Clipchamp). No graba esta página del guion."],
  ["ensayo", "Haz un ensayo completo con <b>Empezar</b> y revisa que marque menos de 4:45."],
  ["rank", "Si dices en voz alta un puesto del ranking, verifica ese número hoy en Kaggle (el guion no dice ninguno)."],
];
export const DESPUES = [
  ["dur", "Revisa el video: dura 5:00 o menos y se oyen tu voz y la voz de la app."],
  ["subir", "Súbelo con enlace que abra cualquiera (YouTube «Público» o «No listado»; Drive «Cualquiera con el enlace»). Ábrelo en una ventana de incógnito para comprobarlo."],
  ["readme", "Pega el enlace del video en <code>README.md</code> y en <code>REPORTE_PRODUCTO.md</code> (línea «Video») y sube el cambio al repositorio."],
  ["kaggle", "Kaggle: marca tus 2 finales (<code>submission_v5_v3</code> y otra que se reproduzca desde el repo; no <code>v15_*</code>) antes de las 23:59."],
  ["form", "Formulario: A) 2 finales marcadas, B) enlace del repositorio público, C) enlace del producto, D) enlace del video. Envíalo antes de las 20:00; el límite es 23:59."],
];
