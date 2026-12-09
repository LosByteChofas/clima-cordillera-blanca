# Reporte del producto · Los ByteChofas

**Integrantes:** Edwin Piero Badillo Castillo, Diego Rodolfo Miranda Falcon, Alvaro Matias Salazar Zapata, Diego Alejandro Sotelo Atuncar
**Producto:** **AllpaVoz 3K** — alertas de helada y labores de campo para el Callejón de Huaylas · https://allpavoz.vercel.app (código en `allpavoz/`; también se ejecuta en local, ver [README.md](README.md))
**Video pitch:** https://www.youtube.com/watch?v=0R0m6fW8W-s

---

## 1. ¿Qué modelo o arquitectura usaron?

Un **ensamble heterogéneo `v5_v3` de 54 checkpoints**, entrenado solo con la data oficial (`train.npz`, `static.npz`) y optimizado directamente sobre la métrica de Kaggle (`1 − mean(RMSE_v / S_v)`).
Entradas: ventana de GFS `[-6, -3, -2, -1, 0, +1, +2, +3, +6]` h, gradientes sinópticos, divergencia y vorticidad; en la grilla de 3 km, 14 canales del relieve (DEM suavizado, pendientes, orientación, índices de posición topográfica TPI 3/7/15, latitud y longitud), la proyección del viento sobre la ladera y la presión de vapor / VPD de Magnus.
Familias: cinco `v4` (24 checkpoints: `PhysResUNet`, `ConvNeXtUNet`, `SpectralUNO`, `FullDaySTUNet`, `FlatPhysDilatedNet`), un especialista nocturno de las 00 UTC (5) y una mezcla con modelos base verificados (25: `ctrl_w128` con peso 0.85 y `modelo_v3.pt` con 0.15), con pesos por variable en `models/blend_config_v5.json`.
**Validación temporal estricta** (sin fuga del futuro): corte consecutivo en junio de 2024, `dev` (1–15 jun) y `hold` (16–30 jun).

| | |
|---|---|
| Arquitectura | Ensamble `v5_v3`: 5 familias `v4` + especialista 00 UTC + `ctrl_w128`/`v3` |
| Parámetros / tamaño de los pesos | 54 checkpoints, ≈158 MB en total (ninguno de más de 7 MB) + `models/static_ref.npz` (10 KB) |
| Score en el leaderboard público | **0.51879** (`submission_v5_v3.csv`) |
| Score en validación local (`dev` / `hold`) | 0.51017 / 0.50359 con el ensamble OOF `v5` (frente a 0.47985 / 0.47687 de `ctrl_w128`) |
| Tiempo de inferencia (48 h) y hardware | 15,27 s la primera vez en GPU CUDA (GTX 1650, fp32); menos de 15 ms desde la caché del motor |

## 2. ¿Para quién es y qué problema le resuelve?

Para **pequeños y medianos agricultores y juntas de regantes del Callejón de Huaylas** (la app trae Huaraz, Carhuaz, Yungay, Caraz, Recuay y Cátac, y cualquier punto elegido en el mapa).
Una helada de unas horas, sobre todo la **negra** (sin escarcha visible), puede arruinar la papa o la quinua de una familia. Hoy el pronóstico global (GFS, ~27 km) promedia en una celda el fondo del valle y las laderas, y no muestra las hondonadas donde se acumula el aire frío: el agricultor recibe un número suavizado y decide a ciegas cuándo cubrir, regar, sembrar o fumigar.
Con AllpaVoz 3K la chacra sabe **qué va a pasar esta madrugada y qué hacer a qué hora**, con una frase y una voz.

## 3. ¿Cuál es la propuesta de valor del producto?

Convierte las 2 450 celdas de 3 km del modelo en **una decisión que el agricultor entiende y puede ejecutar**: aviso hablado, qué hacer (con la mejor hora para regar y fumigar), estado de cada cultivo frente a su propio límite de daño, dónde sembrar en un radio de 18 km, recordatorios en el calendario del teléfono, boletín de radio de menos de un minuto en castellano y quechua, y funcionamiento sin señal.
El valor de la resolución se ve en números. En la corrida del 29 de noviembre, a las 04:00 del 30 de noviembre, la celda más fría de la zona llega a **−3,2 °C según el modelo de 3 km y a −1,6 °C según el GFS**, y **634 de las 2 450 celdas (26 %) quedan 2 °C o más por debajo del GFS** (Vista Jurado, Efecto Lupa Andina). Son diferencias entre el modelo y el GFS, no mediciones en campo.

## 4. ¿Por qué tu producto es diferente a algo usual?

1. **Una decisión por cultivo, no un número suelto.** Distingue helada negra y blanca y evalúa papa, maíz, quinua y palta contra su propia temperatura de daño, su altura y la época de siembra.
2. **Hecha para el campo.** Voz en cada aviso, botones grandes, nada depende solo del color (iconos y tramas), temperatura hora por hora, recordatorios `.ics`, instalación como app y modo sin señal con el último pronóstico guardado.
3. **Honestidad sobre el dato.** Si el pronóstico es de otro día se muestra como **Archivo** con su fecha completa; si es simulación, como **Simulación**; las horas aisladas dudosas se marcan y no entran en el aviso.
4. **Criterio a la vista.** El mapa «Dónde» explica cómo elige las zonas (temperatura de daño del cultivo, altura donde se da, cercanía y hondonadas frías evitadas) y avisa cuando no hay helada cerca. La Vista Jurado enseña la decisión por dentro: lupa GFS 27 km frente a modelo 3 km, inspector de celda y la corrida real (fecha, equipo, archivo).
5. **Radio comunitaria.** Boletín en castellano y quechua ancashino (texto referencial, pendiente de validar con hablantes), listo para WhatsApp.
6. **Comunidad sin inflar los datos.** «Waze del Campo» cuenta un solo aviso por teléfono y distrito en 24 h, lo rotula «sin verificar» y no lo usa para cambiar el pronóstico.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **Corrida del modelo (`app/export_snapshot.py`).** Descarga el GFS actual de Open-Meteo, ejecuta los 54 checkpoints de `models/` y guarda 48 h de temperatura, humedad y rapidez del viento en la grilla `70×35` (`snapshot.json`), junto con el GFS comparable.
2. **Capa 1 · proveedor de pronóstico (`allpavoz/app/backend/services/forecast_provider.py`).** Lee el snapshot, lo valida (forma, horas seguidas, valores posibles) y, en Vercel, consulta el repositorio cada 10 minutos y usa el archivo más nuevo y válido. No vuelve a ejecutar las redes en el servidor (PyTorch y los pesos superan el tamaño que admite una función de Vercel).
3. **Capa 2 · motor agronómico (`agronomy_engine.py`).** Sobre la madrugada (01 a 06 h de Perú) calcula la mínima, el punto de rocío, el tipo de helada, el estado de cada cultivo, las mejores horas para fumigar y regar, el aviso, los recordatorios y el boletín. Los textos salen de plantillas y reglas (sin LLM): son auditables y no inventan datos.
4. **Interfaz (`allpavoz/app/frontend`).** PWA sin build: Hoy, Sembrar, Dónde y Comunidad. Aporta la voz del teléfono (síntesis del navegador), el calendario `.ics`, el enlace a WhatsApp y la caché sin conexión. `app/main.py` (ChacraClima 3K) es el visor técnico del mismo modelo, que carga los 54 pesos en vivo.

## 6. Limitaciones y próximos pasos

**Limitaciones**
- El modelo se entrenó con datos de febrero a junio de 2024 y su verdad de referencia es el WRF, no estaciones; en eventos convectivos o vientos de microquebrada menores de 3 km hay incertidumbre.
- El pronóstico se actualiza cuando se genera un snapshot nuevo (no corre dentro de Vercel): sin uno de hoy, la app muestra el archivo con su fecha.
- Los umbrales de daño (papa −2 °C, maíz −2 °C, quinua −3 °C, palta −1 °C) y las alturas de cada cultivo son valores de referencia, no calibrados en campo: la app es una guía y pide confirmar con el técnico agrario (INIA, AgroRural).
- Los avisos de la Comunidad son de vecinos y no están verificados (sin cuentas, quien borre los datos del navegador puede avisar otra vez); en Vercel se guardan en el teléfono de cada visitante.
- El quechua del boletín es referencial hasta que lo validen hablantes.
- El archivo del 29 de noviembre trae una hora aislada y más fría a las 00 UTC cada día (fuera de la madrugada, sin efecto en los avisos); su origen está por revisar en la exportación del snapshot.

**Próximos pasos**
1. Calibrar el modelo con estaciones del SENAMHI y ajustar con datos de campo los umbrales por cultivo.
2. Enviar el aviso por WhatsApp o SMS a las juntas de regantes cuando un distrito entre en alerta.
3. Audios en quechua grabados y validados por hablantes de Áncash.
4. Una base de datos para compartir los avisos de la comunidad entre agricultores, con verificación.
5. Renovar el snapshot automáticamente cada mañana con una tarea programada.
