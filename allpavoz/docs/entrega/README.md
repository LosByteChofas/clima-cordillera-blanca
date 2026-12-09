# AllpaVoz 3K · Los ByteChofas (Hackathon IA PUCP 2026)

**Un pronóstico de heladas a 3 km que el agricultor puede escuchar: Callejón de Huaylas, en castellano y quechua ancashino.**
Un ensamble de 54 redes neuronales convierte el pronóstico global GFS (~27 km) en un mapa de 3 km (grilla `70×35`: humedad, temperatura y viento) y un motor de reglas agronómicas
lo traduce en decisiones de campo: ¿va a helar?, ¿qué cultivos quedan protegidos?, ¿cuándo sembrar, fumigar o regar?, ¿qué decir por la radio comunitaria?

| | |
|---|---|
| **Producto en línea** | https://allpavoz.vercel.app (Vista Jurado: https://allpavoz.vercel.app/#jurado) |
| **Video pitch (≤ 5 min)** | [PEGAR ENLACE PÚBLICO DEL VIDEO] |
| **Reporte técnico** | [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md) |
| **Modelo del producto** | ensamble `v5_v3` (54 checkpoints), submission `submission_v5_v3.csv`: **0.51879** en el leaderboard público de Kaggle |
| **Equipo** | Edwin Piero Badillo Castillo · Diego Rodolfo Miranda Falcon · Alvaro Matias Salazar Zapata · Diego Alejandro Sotelo Atuncar |

## Qué hace y para quién
Para pequeños y medianos agricultores y juntas de regantes del Callejón de Huaylas (Huaraz, Carhuaz, Yungay, Caraz, Recuay, Cátac y cualquier punto elegido en el mapa).
Una helada de pocas horas, sobre todo la **negra** (sin escarcha visible), puede arruinar la papa o la quinua de una familia, y el GFS de 27 km no distingue la quebrada de la ladera.

- **Hoy:** aviso en una frase y con voz (mínima de la madrugada y tipo de helada, blanca o negra), **qué hacer y a qué hora**, recordatorios al calendario del teléfono, temperatura hora por hora y el estado de cada cultivo (papa nativa, maíz amiláceo, quinua, palta) frente a su propio límite de daño.
- **Sembrar y Dónde:** si conviene sembrar o esperar (con Plan B) y un mapa de 3 km con las mejores zonas y las zonas a evitar hasta 18 km de tu chacra, con el criterio a la vista.
- **Comunidad y radio:** avisos de vecinos (sin verificar, uno por teléfono) y un boletín de menos de un minuto para la radio, en castellano y en quechua ancashino (el quechua es referencial y falta validarlo con hablantes), listo para WhatsApp.
- **Hecha para el campo:** botones grandes, nada depende solo del color, voz en cada aviso, se instala como app (PWA) y sigue mostrando el último pronóstico guardado **sin señal**.
- **Vista Jurado:** muestra cómo se decide: Efecto Lupa Andina (GFS 27 km frente al modelo de 3 km), inspector de celda, consulta al pronóstico del modelo (fecha de la corrida, equipo, archivo) y escenarios de simulación.

## Pruébalo en un minuto (sin instalar nada)
1. Abre https://allpavoz.vercel.app (mejor en el celular).
2. Toca el icono de la lupa de arriba (**Vista Jurado**) → **Qué pronóstico ver** → **Simulación: helada negra**, y vuelve a la app: toca **Escuchar aviso**, **Sembrar**, **Dónde** y **Comunidad**.
3. La app siempre dice de qué dato habla: **Archivo** con fecha si el pronóstico no es de hoy, **Simulación** si ensayas una helada.

## Instalar y ejecutar en tu computadora (4 pasos · Python 3.10 o más nuevo)
```bash
git clone --depth 1 https://github.com/LosByteChofas/clima-cordillera-blanca.git
cd clima-cordillera-blanca/allpavoz
python -m pip install -r requirements.txt
python -m uvicorn app.backend.main:app --port 8000      # abre http://localhost:8000
```
No pide claves ni descargas (**no hay ninguna clave de API en el código**): el pronóstico del modelo viene guardado en `allpavoz/app/backend/data/snapshot.json` y la app lo convierte en decisiones.
Más detalle (variables, despliegue en Vercel, pruebas): [allpavoz/README.md](allpavoz/README.md). Si ya tienes corriendo ChacraClima (usa también el puerto 8000), cambia `--port 8000` por otro número.

## El modelo y el pronóstico de hoy (de punta a punta)
```bash
pip install -r requirements.txt      # el de la raíz del repositorio (PyTorch y demás)
python app/export_snapshot.py        # carga los 54 checkpoints de models/ + GFS actual de Open-Meteo -> app/static/snapshot.json (~15 s con GPU)
python allpavoz/actualizar_pronostico.py app/static/snapshot.json   # valida y copia a allpavoz/app/backend/data/snapshot.json
```
Si se sube `app/static/snapshot.json` a GitHub, la app publicada en Vercel lo toma sola (consulta cada 10 minutos y usa el archivo **más nuevo y válido**).
El motor necesita PyTorch y unos 158 MB de pesos, más de lo que admite una función de Vercel; por eso una GPU corre el modelo y AllpaVoz lee su resultado. **`app/` carga los mismos 54 pesos de `models/` en vivo** (ver abajo).

## Visor técnico ChacraClima 3K (`app/`): el mismo modelo, en vivo
Carga los 54 checkpoints de `models/` y muestra los mapas de 3 km (IA `v5_v3`, GFS 27 km, diferencia IA − GFS y relieve) hora por hora. No necesita la carpeta `data/` ni Node.js; usa GPU CUDA si la hay y, si no, CPU.
```bash
python -m pip install -r requirements.txt     # en la raíz del repositorio (incluye PyTorch)
python app/main.py                            # abre http://127.0.0.1:8000
```
La primera carga descarga el GFS actual de Open-Meteo y corre los 54 modelos una vez; las consultas siguientes responden en milisegundos.

## Estructura del repositorio
```text
├── README.md · REPORTE_PRODUCTO.md · requirements.txt
├── allpavoz/        ← PRODUCTO: AllpaVoz 3K (FastAPI + PWA sin build) · README propio · pruebas en allpavoz/tests
├── app/             ← motor del modelo: motor_clima.py (carga los 54 checkpoints), gfs_forecast.py, export_snapshot.py
│                      + ChacraClima 3K, visor técnico del mismo modelo (mapas por variable y comparador 27 km vs 3 km): python app/main.py
├── models/          ← pesos de v5_v3 (54 checkpoints, ninguno de más de 7 MB) + blend_config_v5.json
├── train/           ← submission_notebook.ipynb (reproducible) y módulos de entrenamiento
└── data/            ← aquí se baja la data de Kaggle (no se sube a GitHub)
```

## Reproducir el entrenamiento y la submission (`train/`)
El modelo del producto es **exactamente** el de la submission `submission_v5_v3.csv` (**0.51879** en el leaderboard público). Con la data oficial de Kaggle en `data/` (`train.npz`, `test.npz`, `static.npz`, `sample_submission.csv`):
```bash
jupyter notebook train/submission_notebook.ipynb
```
El notebook usa rutas relativas a la raíz del repositorio, semillas fijas y solo la data oficial. Primero comprueba que estén los 54 checkpoints (si falta alguno, lo entrena de forma reanudable) y después genera `submission.csv` (646 800 filas, sin nulos) con los pesos de mezcla `blend_config_v5.json`. Sus salidas quedan guardadas en el propio notebook.

Las submissions finales se eligieron entre las que se reproducen desde este repositorio. La rama `feat/v5-fusion` guarda experimentos posteriores (compuestos calculados fuera de línea) que no son submissions finales y no forman parte de lo que se entrega.

## Honestidad sobre los datos
- El pronóstico del modelo es **precalculado** (48 h): si ya no cubre la hora actual, la app lo dice en pantalla con su fecha; nunca hace pasar un archivo por el de hoy.
- Los umbrales de daño por cultivo (papa −2 °C, maíz −2 °C, quinua −3 °C, palta −1 °C) y las alturas de siembra son **valores de referencia**, no calibrados en campo; la app pide confirmar con el técnico agrario (INIA, AgroRural).
- Los avisos de la Comunidad no están verificados: no cambian el pronóstico ni se usan como estadística.

Limitaciones y próximos pasos: [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md).

## Referencia
Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
