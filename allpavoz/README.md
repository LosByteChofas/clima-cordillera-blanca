# AllpaVoz 3K · alertas de helada para el Callejón de Huaylas

**Ya está publicada: abre https://allpavoz.vercel.app desde el celular o la computadora. No hay nada que instalar.**
Vista técnica para el jurado: https://allpavoz.vercel.app/#jurado

## Qué es y para quién
Una app para pequeños agricultores y juntas de regantes de Huaraz, Carhuz, Yungay, Caraz y alrededores. Dice si va a helar esta madrugada (y de qué tipo), qué cultivos quedan protegidos, cuándo sembrar, dónde sembrar y cuándo fumigar o regar. Cada aviso se puede **escuchar**, y arma un boletín para la radio comunitaria en castellano y quechua. Se instala como app y sigue abriendo sin señal.

## Cómo probarla en 2 minutos (jurado)
1. Abre https://allpavoz.vercel.app. Verás **Hoy**: la mínima de la madrugada y si hay helada.
2. Toca **Escuchar aviso**: la app lo dice en voz alta.
3. Baja por Hoy: *Qué hacer*, temperatura hora por hora, lectura del pronosticador y *Mis cultivos*. En *Recordatorios*, **Agregar** abre tu calendario con el evento listo.
4. Visita **Sembrar**, **Dónde** (mapa de 3 km) y **Comunidad** (avisos de vecinos y boletín de radio).
5. Toca la **lupa** de arriba (Vista Jurado) para ver cómo decide: Efecto Lupa Andina, consulta del pronóstico del modelo y modo sin señal.
6. Si esta noche no hay helada, para ver una alerta: Vista Jurado → *Qué pronóstico ver* → **Simulación: helada negra** → volver a la app. Todo lo simulado lleva la etiqueta **Simulación**.

## Qué hace cada pantalla
| Pantalla | Qué ve el agricultor |
|---|---|
| **Hoy** | Mínima de la madrugada y tipo de helada (blanca o negra), aviso por voz, qué hacer y a qué hora (se comparte por WhatsApp), recordatorios al calendario, temperatura hora por hora, lectura tipo meteorólogo, próximas noches y cada cultivo frente a su límite de daño. |
| **Sembrar** | ¿Puedo sembrar? con Plan B, según cultivo, altitud y próximas noches. |
| **Dónde** | Mapa de 3 km hasta 18 km de tu chacra: mejores zonas, zonas a evitar y hondonadas frías, con el criterio a la vista. |
| **Comunidad** | Avisos de vecinos (siempre «sin verificar») y boletín de radio en castellano y quechua, con voz. |
| **Vista Jurado** | Cómo se llega a la decisión, sin maquillaje. |

Pensada para manos con guantes y sol fuerte: botones grandes, nada se entiende solo por el color y voz en cada aviso.

## De dónde sale el pronóstico (sin maquillaje)
- **Capa 1, el modelo:** el ensamble `v5_v3` de 54 redes neuronales, el mismo de nuestra submission de Kaggle (0.51879 en el leaderboard público). Baja el GFS de Open-Meteo (27 km) a una grilla de 3 km (70×35).
- **Capa 2, reglas agronómicas** escritas en Python: convierten esos números en decisiones de campo.
- **Cómo llega a la app:** las redes corren en una computadora con el GFS actual y guardan su resultado en `snapshot.json` (48 h). La app publicada lee ese archivo y lo convierte en decisiones. No vuelve a correr las redes en el servidor, porque los pesos suman cientos de MB y Vercel no los carga.
- **El pronóstico incluido en este repositorio es del 8 de diciembre de 2026.** Si el archivo ya no cubre la hora actual, la app lo dice en pantalla, lo marca con la etiqueta *Archivo* y escribe la fecha completa. Nunca hace pasar un archivo por el de hoy.
- Para ver alertas con noches sin helada hay que usar los escenarios de **Simulación** (Vista Jurado). Lo simulado siempre se marca.

## Correrla en tu computadora
Necesitas Python 3.10 o más nuevo. Desde la carpeta `allpavoz/` del repositorio:
python -m pip install -r requirements.txt
python -m uvicorn app.backend.main:app --port 8000
Abre http://localhost:8000 (Vista Jurado: http://localhost:8000/#jurado). Solo usa 4 paquetes: fastapi, uvicorn, numpy y pydantic.

## Actualizar el pronóstico
En la raíz del repositorio: `python app/export_snapshot.py` carga los 54 checkpoints de `models/` con el GFS actual y escribe `app/static/snapshot.json`. Al subirlo a GitHub, la app publicada lo toma sola (consulta cada 10 minutos y usa el archivo más nuevo y válido). `/api/health` muestra cuál está usando. Todo archivo nuevo se valida antes de usarse.

## Publicar tu propia copia en Vercel
Abre `desplegar.bat` (necesita Node.js; la primera vez Vercel pide iniciar sesión). Al terminar, `https://TU-PROYECTO.vercel.app/api/health` debe decir `"status":"ok"`.

## Pruebas (sin navegador, cerca de un minuto)
python -m pip install httpx2 # solo para las pruebas (si pide otro nombre, instala ese)
python tests/test_motor.py # motor agronómico: 42 comprobaciones
python tests/test_api.py # recorrido de la API: 44 comprobaciones
python tests/test_pronostico_remoto.py # actualización remota: 17 comprobaciones
Cada una termina con `RESUMEN: N de N` y código de salida 0 si todo pasa.

## Límites conocidos
- El modelo no corre dentro de Vercel: el botón «Consultar el pronóstico del modelo» relee el resultado guardado y recalcula la decisión de campo en vivo.
- Los avisos de la Comunidad se guardan solo en el teléfono de cada visitante y no están verificados: no cambian el pronóstico ni se usan como estadística. Compartirlos entre agricultores necesita una base de datos (pendiente).
- Los recordatorios se abren en Google Calendar de uno en uno, o se bajan juntos en un archivo `.ics`. No hay notificaciones push.
- El texto en quechua ancashino es referencial: debe revisarlo un hablante de la zona antes de difundirlo por radio.

## Estructura
`api/index.py` (función de Vercel) · `app/backend` (API FastAPI, capas 1 y 2, `data/snapshot.json`) · `app/frontend` (app web estática, sin build) · `vercel.json` · `requirements.txt` · `tests/` · `docs/` (guion del video y textos de entrega).