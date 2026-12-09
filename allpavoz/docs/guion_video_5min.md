# Guion del video (máximo 5 minutos) · AllpaVoz 3K

> Generado desde `app/frontend/js/guion_data.js` (el mismo texto que lee el teleprompter). Si cambias el guion, edita ese archivo y corre `node tools/generar_guion_md.mjs`.

**Duración leyendo:** 4:40 a ritmo normal (4:12 rápido · 5:17 lento). Límite oficial: 5:00. Son 517 palabras.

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

### Paso 1 · El problema y el usuario (0:00 a 0:33)
**Se ve:** Pantalla Hoy con el video de la laguna de fondo.

> Somos Los ByteChofas, del Hackathon IA PUCP.
>
> En el Callejón de Huaylas, una helada de una sola madrugada puede arruinar la papa de una familia.
>
> Pensamos en esas familias agricultoras y en las juntas de regantes de Huaraz, Carhuaz, Yungay y Caraz.
>
> Pero los pronósticos globales ven celdas de 27 kilómetros: no distinguen la quebrada de la ladera.
>
> Esta es AllpaVoz 3K: un pronóstico que el agricultor puede escuchar.
>

**Haz esto a mano (si la app no se mueve sola):** Abre la app en Hoy (Huaraz) y déjala quieta unos segundos.

### Paso 2 · El modelo (capa 1) (0:34 a 1:13)
**Se ve:** Vista Jurado: diagrama de las dos capas y Efecto Lupa Andina; el control se desliza solo del GFS al modelo.

> La capa uno es nuestro ensamble de 54 redes neuronales, el mismo de nuestra entrega en Kaggle, con puntaje público de 0.51879.
>
> Lo entrenamos solo con la data oficial y lo validamos con corte temporal.
>
> Toma el GFS, de 27 kilómetros, y lo baja a 3 kilómetros: 2 450 celdas sobre el relieve real.
>
> Mira cómo, al mover el control, aparecen las hondonadas frías que el GFS no ve.
>
> La capa dos son reglas agronómicas que convierten esos números en decisiones.
>

**Haz esto a mano (si la app no se mueve sola):** Toca el icono de lupa de arriba (Vista Jurado). Baja hasta «Efecto Lupa Andina» y toca «Pico de helada · 04:00». Arrastra el control del centro de izquierda a derecha.

### Paso 3 · Hoy: una frase y una voz (1:14 a 2:20)
**Se ve:** Hoy con helada negra simulada (chip «Simulación»): aviso hablado, Qué hacer, hora por hora y Mis cultivos.

> Para ensayar una noche de helada usamos una simulación, y la app la marca en pantalla.
>
> Lo primero que ve el agricultor es una frase y una voz.
>
> 🔊 *La app habla el aviso completo: calla hasta que termine. (21 s)*
>
> Si es helada negra, la que no deja escarcha y es la más difícil de notar, la app lo avisa antes de que ocurra.
>
> Después, qué hacer y a qué hora,
>
> con recordatorios para el calendario del teléfono, que suenan aunque la app esté cerrada.
>
> Más abajo, la temperatura hora por hora,
>
> y cada cultivo con su propio límite de daño: unos en riesgo, otros con cuidado.
>

**Haz esto a mano (si la app no se mueve sola):** Vista Jurado → «Qué pronóstico ver» → «Simulación: helada negra». Vuelve con «App». Toca «Escuchar aviso» y calla mientras habla. Baja a «Qué hacer», «Temperatura hora por hora» y «Mis cultivos».

### Paso 4 · Sembrar y dónde (2:21 a 3:00)
**Se ve:** Sembrar (decisión y Plan B) y luego Dónde: mapa con mejores zonas, zonas a evitar y «¿Cómo elegimos estas zonas?».

> Antes de sembrar, la app dice si conviene o si hay que esperar, y da un Plan B.
>
> El mapa muestra dónde sembrar, hasta 18 kilómetros de tu chacra:
>
> los números verdes son las mejores zonas, y las letras rojas, las que hay que evitar.
>
> Y no es magia: aquí se abre cómo elegimos, con la temperatura de daño de cada cultivo, su altura y evitando las hondonadas frías.
>
> Todo con iconos y tramas, no solo color, para leerse con sol fuerte.
>

**Haz esto a mano (si la app no se mueve sola):** Toca «Sembrar» y muestra la decisión y el Plan B. Toca «Dónde», alterna «Riesgo de helada» y «Temperatura mínima». Abre «¿Cómo elegimos estas zonas?».

### Paso 5 · Comunidad, radio y sin señal (3:01 a 3:46)
**Se ve:** Comunidad: avisos de vecinos y boletín para la radio (castellano y quechua); luego el chip «Sin señal».

> En Comunidad, los vecinos avisan qué pasó en su chacra: cuenta un solo aviso por teléfono y se marca como sin verificar. Orienta, no es estadística.
>
> Y cada mañana la app arma un boletín de menos de un minuto para la radio comunitaria, en castellano y en quechua ancashino.
>
> 🔊 *La app empieza a leer el boletín: calla unos segundos. (7 s)*
>
> El quechua es referencial y lo validaremos con hablantes.
>
> Y como en las quebradas no hay señal, la app se instala en el teléfono y sigue mostrando el último pronóstico guardado.
>

**Haz esto a mano (si la app no se mueve sola):** Toca «Comunidad». Muestra «Waze del Campo». Baja a «Para la radio», toca «Escuchar boletín» unos segundos y cambia a QU. Activa modo avión (o Vista Jurado → «Simular sin señal») y muestra que sigue funcionando.

### Paso 6 · Honestidad del dato (3:47 a 4:12)
**Se ve:** Vista Jurado → «Pronóstico del modelo»: fecha de la corrida, equipo y archivo; chip Archivo o Simulación.

> Somos honestos con el dato: si el pronóstico es de otro día, la app lo dice con su fecha; si es simulación, lo marca.
>
> Las redes corrieron en una GPU con el GFS de Open-Meteo, y la app lee ese resultado guardado: no lo maquillamos.
>
> Aquí: fecha de la corrida, equipo y archivo.
>

**Haz esto a mano (si la app no se mueve sola):** Vista Jurado → «Qué pronóstico ver» → «Pronóstico real del modelo». Baja a «Pronóstico del modelo» y toca «Consultar el pronóstico del modelo».

### Paso 7 · Por qué es distinto y próximos pasos (4:13 a 4:40)
**Se ve:** De vuelta en Hoy, con el logo.

> A diferencia de una app de clima común, no entrega un número suelto: entrega una decisión por cultivo, hablada y que funciona sin señal.
>
> Próximos pasos: calibrar con estaciones del SENAMHI, avisar por WhatsApp a las juntas de regantes y validar el quechua con hablantes.
>
> AllpaVoz 3K: la ciencia del clima, en la voz del agricultor. Gracias.
>

**Haz esto a mano (si la app no se mueve sola):** Vuelve a Hoy y quédate quieto mientras cierras.

## Antes de grabar
- [ ] Pronóstico de hoy: en la PC del modelo corre `python app\export_snapshot.py` y sube `app/static/snapshot.json` al repositorio (la app lo toma en menos de 10 minutos). Si no puedes, graba igual: la app muestra la fecha del pronóstico y el guion ya lo dice.
- [ ] Pulsa **Abrir la app**: se abre una ventana angosta, como un teléfono. **Esa** es la ventana que vas a grabar.
- [ ] Sube el volumen de la computadora para que se oiga la voz de la app y pruébala una vez («Escuchar aviso»). Cierra otras pestañas con sonido y activa No molestar.
- [ ] Prueba el micrófono: di una frase y mira que el medidor se mueva.
- [ ] Graba solo la ventana de la app, con micrófono y audio del sistema (Xbox Game Bar: `Win+G`; también OBS, Loom o Clipchamp). No graba esta página del guion.
- [ ] Haz un ensayo completo con **Empezar** y revisa que marque menos de 4:45.
- [ ] Si dices en voz alta un puesto del ranking, verifica ese número hoy en Kaggle (el guion no dice ninguno).

## Después de grabar
- [ ] Revisa el video: dura 5:00 o menos y se oyen tu voz y la voz de la app.
- [ ] Súbelo con enlace que abra cualquiera (YouTube «Público» o «No listado»; Drive «Cualquiera con el enlace»). Ábrelo en una ventana de incógnito para comprobarlo.
- [ ] Pega el enlace del video en `README.md` y en `REPORTE_PRODUCTO.md` (línea «Video») y sube el cambio al repositorio.
- [ ] Kaggle: marca tus 2 finales (`submission_v5_v3` y otra que se reproduzca desde el repo; no `v15_*`) antes de las 23:59.
- [ ] Formulario: A) 2 finales marcadas, B) enlace del repositorio público, C) enlace del producto, D) enlace del video. Envíalo antes de las 20:00; el límite es 23:59.

---
Notas: «0.51879» se lee «cero punto cinco uno ocho siete nueve». «Open-Meteo» se dice «Open Mateo». El puntaje y todo número del ranking deben comprobarse el día de la grabación.
