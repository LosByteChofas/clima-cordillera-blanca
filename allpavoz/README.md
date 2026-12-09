# AllpaVoz 3K · alertas de helada y labores de campo · Callejón de Huaylas

App para el agricultor, pensada para el celular: dice **si va a helar** (y de qué tipo), **qué cultivos quedan protegidos**, **cuándo sembrar**,
**dónde sembrar**, **cuándo fumigar o regar**, y arma un **boletín para la radio** en castellano y quechua. Está publicada en https://allpavoz.vercel.app. Se instala como app (PWA) y abre sin señal.
La **Vista Jurado** (`/#jurado`) enseña cómo piensa por dentro, sin maquillaje.

## Qué hay en cada pantalla
| Pantalla | Qué ve el agricultor |
|---|---|
| **Hoy** | Mínima de la madrugada (01 a 06 h) y tipo de helada (blanca o negra), aviso por voz, **qué hacer** (se puede mandar por WhatsApp), **recordatorios al calendario del teléfono**, temperatura **hora por hora (la noche o 48 h)**, **mis cultivos** (papa nativa, maíz amiláceo, quinua, palta: tranquilo / con cuidado / en riesgo, con una frase que responde qué sembrar), próximas noches, mejor hora para fumigar y regar, "tu quebrada en detalle" (modelo de 3 km frente al GFS de 27 km) y botón para instalar la app. |
| **Sembrar** | ¿Puedo sembrar? con Plan B (si el pronóstico es el guardado, lo dice con su fecha y no promete «hoy»), sacos de semilla protegidos / con cuidado / en riesgo, próximas noches, campaña y altitud. |
| **Dónde** | Mapa de 3 km: riesgo de helada o temperatura mínima, mejores y peores chacras (1, 2, 3 y A) hasta 18 km de tu chacra, hondonadas donde se acumula el aire frío, toque en una chacra para ver su veredicto y «Usar como mi chacra». Dice para qué cultivo calcula, explica con qué criterio elige («¿Cómo elegimos estas zonas?») y avisa cuando no hay helada cerca o no hay terreno a la altura del cultivo. |
| **Comunidad** | "Waze del Campo" (¿helaron tus cultivos?): avisos de vecinos **sin verificar**, un solo aviso por teléfono y distrito en 24 h (repetir no suma, cambiar de respuesta reemplaza el anterior); no cambian el pronóstico ni se usan como estadística. **Boletín de radio** en castellano y quechua con voz, WhatsApp, copiar y `.txt`; menciona los avisos solo si hay 3 o más. |
| **Vista Jurado** | Cómo se llega a la decisión: Efecto Lupa Andina (GFS 27 km frente a modelo 3 km), inspector de celda, consulta al pronóstico del modelo, escenarios de simulación, modo sin señal. |

Pensada para manos con guantes y sol fuerte: botones de al menos 48 px, nada se entiende solo por el color (iconos, texto y tramas), voz en cada aviso.

## De dónde sale el pronóstico (sin maquillaje)
- **Pronóstico real.** El modelo del equipo (`v5_v3`, 54 redes) corre en una GPU con el GFS de Open-Meteo y guarda su resultado en un
  `snapshot.json` (48 h, grilla 70×35 de 3 km; temperatura, humedad y rapidez del viento). El que viene incluido está en `app/backend/data/snapshot.json`.
- **La app lo lee y lo convierte en decisiones de campo** (capa 2: reglas agronómicas escritas en Python). No vuelve a correr las redes
  en el servidor, porque los pesos suman cientos de MB y Vercel no los carga.
- **Si el archivo ya no cubre la hora actual**, la app lo dice en pantalla ("Pronóstico del 29 de noviembre, no el de hoy"), lo marca con el chip
  **Archivo** y escribe las fechas completas ("Noche del domingo 29 de noviembre"). Nunca hace pasar un archivo por el de hoy.
- **Simulación.** En la Vista Jurado, "Qué pronóstico ver" permite ensayar noches de helada con un simulador físico. Todo lo que sale de ahí
  lleva el chip **Simulación** y un aviso, y solo lo ve quien lo eligió.
- **Datos dudosos.** Si una hora suelta se sale mucho de su entorno (pasa a las 19:00 de Perú en el archivo actual, fuera de la madrugada), la
  gráfica la marca como "dato dudoso" y no entra en el aviso.

## Grabar el video (modo demo)
Para que el video muestre siempre lo mismo y dure menos de 5 minutos, la app trae un **teleprompter** en `/guion.html` (en tu PC: http://localhost:8000/guion.html; publicada: https://allpavoz.vercel.app/guion.html).
1. Ábrelo en Chrome o Edge (en computadora) y pulsa **Abrir la app (ventana para grabar)**: se abre la app en una ventana angosta (`/?demo=1`). Esa es la ventana que se graba.
2. Pulsa **Empezar**. El teleprompter resalta cada frase con un reloj (4:40 a ritmo normal; límite 5:00) y **mueve la app sola** por los 7 pasos: Hoy, Vista Jurado con la lupa, aviso hablado, Sembrar y Dónde, Comunidad y radio (castellano, quechua y «sin señal») y el cierre. Mientras la app habla el aviso, el teleprompter espera a que termine.
3. Teclas: `Espacio` pausa o sigue, `←` y `→` cambian de paso, `R` reinicia. Trae las listas «Antes de grabar» y «Después de grabar»; si la app no se mueve sola, cada paso trae un «Haz esto» para hacerlo a mano.

`?demo=1` solo sirve para esto: sin ese parámetro el modo demo ni se carga, y teleprompter y app solo se hablan si están abiertos en el mismo navegador. El guion en papel está en `docs/guion_video_5min.md`; se genera con `node tools/generar_guion_md.mjs` desde el mismo archivo que lee el teleprompter (`app/frontend/js/guion_data.js`).

## Poner la app a correr en tu PC
```powershell
cd allpavoz
python -m pip install -r requirements.txt
python -m uvicorn app.backend.main:app --port 8000
```
Abre http://localhost:8000 (o `iniciar.bat`). Vista Jurado: http://localhost:8000/#jurado. Necesita Python 3.10 o más nuevo (probado con 3.10, 3.11, 3.12 y 3.13) y cuatro paquetes (`requirements.txt`: fastapi, uvicorn, numpy y pydantic).

## Publicarla en Vercel (doble clic)
1. Abre `desplegar.bat` (necesita Node.js; la primera vez Vercel pide iniciar sesión).
2. Cuando termine, abre `https://TU-PROYECTO.vercel.app/api/health`: debe decir `"status":"ok"`, el modelo y la fecha del pronóstico.

Por dentro: `vercel.json` publica `app/frontend` como sitio estático y `api/index.py` como función Python (`/api/*`). En Vercel el escenario simulado
y los avisos de comunidad viajan en cookies del visitante (cada petición puede caer en un servidor distinto y el disco es de solo lectura).

## Actualizar el pronóstico
El pronóstico de hoy lo genera el motor del equipo (`python app/export_snapshot.py` en la raíz del repositorio → `app/static/snapshot.json`). Hay tres formas de que la app lo use:
1. **Automática.** Sube ese `snapshot.json` al repositorio del equipo (rama `feat/modelo-v5` o `main`, ruta `app/static/snapshot.json`). La app publicada en Vercel consulta GitHub cada 10 minutos
   y usa el archivo **más nuevo y válido**; si GitHub no responde o el archivo es raro, sigue con el que ya tiene. En `/api/health` se ve cuál usa (`provider.origin`) y el estado de la consulta (`provider.remote`).
2. **Arrastrar y publicar.** Arrastra el `snapshot.json` encima de `actualizar_y_desplegar.bat`: lo revisa, lo copia y publica.
3. **En tu PC.** `python actualizar_pronostico.py ruta\snapshot.json` lo revisa y lo copia a `app/backend/data/snapshot.json`.

Todo archivo nuevo se valida antes de usarse: forma `70×35`, horas seguidas, valores posibles (temperatura, humedad, viento), al menos una madrugada completa; y solo reemplaza al actual si es **más nuevo**.

## Variables de entorno (todas opcionales)
| Variable | Efecto |
|---|---|
| `ALLPAVOZ_PROVIDER` | `auto` (por defecto: usa el pronóstico real si existe), `snapshot` o `mock` (solo simulador). |
| `ALLPAVOZ_SNAPSHOT` | Ruta de otro `snapshot.json` local. |
| `ALLPAVOZ_SNAPSHOT_URL` | Direcciones (separadas por coma) de `snapshot.json` remotos. `off` apaga la consulta. Sin configurar: activa en Vercel con el repositorio del equipo, apagada en tu PC. |
| `ALLPAVOZ_SNAPSHOT_TTL` / `ALLPAVOZ_SNAPSHOT_TIMEOUT` | Segundos entre consultas (600) y espera máxima por consulta (2,5). |

## Qué se probó (8 dic 2026)
- **Python**: 3.10, 3.11, 3.12 y 3.13 con las versiones de hoy de `requirements.txt`; en 3.11 también con las versiones mínimas (fastapi 0.110, numpy 1.26, pydantic 2.6). La instalación y el arranque de este README se probaron en un entorno vacío.
- **Pantallas** (Playwright, móvil 360/390/430 px y escritorio): sin fallas con el pronóstico real y con el simulador, 53 de 53 de las funciones nuevas (gráfica de 48 h, mis cultivos, recordatorios `.ics`, compartir, mapa, radio, instalar, desborde horizontal, consola sin errores) 24 de 24 de la versión 2 (criterio del mapa, «qué sembrar», texto honesto con pronóstico guardado y cuadro elegido en el mapa) y 17 de 17 de la versión 3 (avisos de la Comunidad: repetir no suma, cambiar de respuesta reemplaza, se recuerda al recargar, otro teléfono cuenta aparte, cola sin señal, textos «sin verificar» y boletín con 3 o más avisos).
- **Todos los botones**: recorrido automático de 180 controles (86 con el pronóstico real y 94 con helada negra simulada, en todas las pantallas); todos responden. El único aviso es el selector de distrito de la Vista Jurado, que no hace nada por sí solo: solo elige el destino del botón «Ir».
- **API**: 336 llamadas (6 distritos × 4 cultivos × endpoints) en los 4 escenarios sin error; reglas de honestidad comprobadas (archivo, simulación, recordatorios solo a futuro) y distancias y altura medidas desde el cuadro elegido.
- **Motor agronómico con relojes fijos**: 42 de 42 (helada en curso, noche que falta, recordatorios, picos dudosos, fumigar después de helada, cultivos, texto de siembra con pronóstico guardado, criterio del mapa, boletín de radio con avisos y con pronóstico guardado: castellano, quechua y WhatsApp).
- **Actualización remota**: 17 de 17 con un servidor que imita a GitHub (archivo bueno, viejo, dañado, valores imposibles, 404, sin conexión, varias direcciones, TTL) y una consulta real al repositorio del equipo.
- **Modo demo y teleprompter (versión 1.4.0)**: 30 de 30 comprobaciones (conexión con la app, 7 pasos, duración bajo 5:00, toma completa con el reloj acelerado y el estado de la app comprobado en cada paso, ninguna acción fallida, consola sin errores ni respuestas 4xx/5xx, pausa y reanudar, salto de pasos, ritmos y avisos de duración, texto grande y el caso de la app cerrada) y 3 de 3 con la voz simulada (la app dice el aviso y el teleprompter sigue al terminar).
- **Modo Vercel**: 16 de 16 con dos servidores detrás de un proxy y disco de solo lectura (escenario y avisos por cookie, sin mezclar visitantes; un aviso por teléfono y distrito aunque cambie el identificador; el boletín no difunde avisos de un solo teléfono).

### Repetir las pruebas del motor y de la API (sin navegador, cerca de un minuto)
```bash
python -m pip install httpx2                  # solo para las pruebas (si el error pide otro nombre, instala ese; con fastapi 0.110 usar httpx<0.28)
python tests/test_motor.py                    # motor agronómico con relojes fijos: 42 comprobaciones
python tests/test_api.py                      # recorrido de la API: 42 comprobaciones (336 llamadas)
python tests/test_pronostico_remoto.py        # actualización remota con un servidor local de prueba: 17 comprobaciones
```
Cada una termina con `RESUMEN: N de N` y código de salida 0 si todo pasa. Las pruebas de pantalla (Playwright), las del modo demo, el recorrido de botones y las del modo Vercel se hicieron en el entorno de desarrollo y **no están incluidas** en esta carpeta.

## Límites conocidos
- El pronóstico real incluido es del **29 de noviembre** hasta que se genere uno nuevo; la app lo declara como archivo. Con ese pronóstico todas las noches salen "sin helada": es lo que dijo el modelo; para ver alertas hay que usar los escenarios de simulación.
- El modelo no corre dentro de Vercel; el botón "Consultar el pronóstico del modelo" relee el resultado guardado y recalcula la decisión de campo en vivo.
- Los avisos de la Comunidad se guardan solo en el teléfono de cada visitante: compartirlos entre agricultores necesita una base de datos (pendiente). Además no están verificados (sin cuentas ni ubicación comprobada; quien borre los datos del navegador puede avisar otra vez), por eso no se usan como estadística ni cambian el pronóstico.
- Los recordatorios usan el calendario del teléfono (archivo `.ics`); no hay notificaciones push.
- El texto en quechua ancashino es **referencial**: debe revisarlo un hablante de la zona antes de difundirlo por radio.
- Hallazgo para el equipo del modelo: el archivo del 29 de noviembre trae, cada día a las 00 UTC (19:00 de Perú), una hora aislada y más fría que su entorno (hasta 9 °C menos) en cientos de celdas. No cae dentro de la madrugada y no cambia ningún aviso, pero conviene revisar el encadenado de los bloques de 24 h o la primera hora del día al exportar.

## Estructura
`api/index.py` (función de Vercel) · `app/backend` (API FastAPI, capas 1 y 2, `data/snapshot.json`) · `app/frontend` (PWA estática, sin build) ·
`app/frontend/guion.html` (teleprompter) · `vercel.json` · `requirements.txt` · `actualizar_pronostico.py` · `desplegar.bat` · `actualizar_y_desplegar.bat` · `iniciar.bat` · `tests/` (pruebas del motor y de la API) · `tools/` (generador del guion en papel) · `docs/` (guion del video y `docs/entrega/`: README y REPORTE finales para el repositorio del equipo y hoja de tareas del grupo).
