# AllpaVoz 3K

**Aviso de heladas a 3 km para el Callejón de Huaylas, que el agricultor puede leer y escuchar, en castellano y en quechua.**

Proyecto del equipo **Los ByteChofas** para el Hackathon IA PUCP 2026.

| | |
|---|---|
| **La app, en línea** | https://allpavoz.vercel.app |
| **Video (máximo 5 min)** | https://www.youtube.com/watch?v=0R0m6fW8W-s |
| **Reporte del producto** | [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md) |
| **Modelo que usa la app** | `v5_v3`: 54 redes neuronales. Es la submission `submission_v5_v3.csv`, **0.51879** en el leaderboard público de Kaggle |
| **Integrantes** | Edwin Piero Badillo Castillo, Diego Rodolfo Miranda Falcon, Alvaro Matias Salazar Zapata, Diego Alejandro Sotelo Atuncar |

## Qué es y para quién

Una helada de pocas horas puede malograr la papa, el maíz o la quinua de una familia. La peor es la helada negra, porque no deja escarcha y nadie la ve venir. El pronóstico global (GFS) trabaja con celdas de unos 27 km y no distingue una quebrada fría de una ladera más cálida.

Nuestro modelo toma ese pronóstico y lo baja a celdas de 3 km sobre la Cordillera Blanca. A partir de ahí, la app le dice al agricultor, con palabras simples:

- si va a helar esta madrugada, a qué hora y de qué tipo;
- qué hacer y cuándo, según su cultivo (papa, maíz, quinua, palta);
- cuándo conviene sembrar, fumigar o regar, y en qué zonas sembrar;
- un boletín corto para la radio comunitaria, en castellano y en quechua ancashino.

Está pensada para pequeños y medianos agricultores y juntas de regantes de Huaraz, Carhuaz, Yungay, Caraz, Recuay y Cátac, o de cualquier punto que se elija en el mapa.

## Cómo abrir la app

**Opción 1. En línea, sin instalar nada (la más fácil).** Abre https://allpavoz.vercel.app, mejor desde el celular. En el celular también se puede instalar como app y sigue funcionando sin señal con el último pronóstico guardado.

**Opción 2. En tu computadora.** Necesitas Python 3.10 o más nuevo.

```bash
git clone --depth 1 https://github.com/LosByteChofas/clima-cordillera-blanca.git
cd clima-cordillera-blanca/allpavoz
python -m pip install -r requirements.txt
python -m uvicorn app.backend.main:app --port 8000
```

Luego abre http://localhost:8000 en el navegador. No pide claves ni descargas: el pronóstico del modelo ya viene guardado en `allpavoz/app/backend/data/snapshot.json`. (Si ya tienes algo usando el puerto 8000, cambia el número.)

## Cómo se usa

1. **Hoy**: el aviso de la noche en una frase, con voz. Debajo, qué hacer y a qué hora, la temperatura hora por hora y una breve lectura del pronosticador.
2. **Sembrar y Dónde**: si conviene sembrar o esperar, y un mapa de 3 km con las mejores zonas y las que conviene evitar.
3. **Comunidad**: avisos de vecinos y el boletín de radio, listo para compartir por WhatsApp.
4. **Vista Jurado** (el icono de la lupa, arriba): muestra cómo decide la app. Compara el GFS de 27 km con el modelo de 3 km, deja revisar celda por celda y permite probar escenarios. Para ver una alerta fuerte: **Qué pronóstico ver → Simulación: helada negra**, y vuelve a la pantalla principal.

La app siempre dice de qué dato habla: «Archivo» con su fecha si el pronóstico no es de hoy, y «Simulación» si estás probando un escenario.

## Cómo funciona por dentro

```
GFS actual (Open-Meteo) → 54 redes neuronales (3 km) → reglas agronómicas → aviso, mapa y radio
```

- El modelo corre en una GPU con el GFS del día y deja un archivo de 48 horas (`snapshot.json`). La app publicada lo lee y toma decisiones con esos datos. Las redes no corren dentro de Vercel porque PyTorch y 158 MB de pesos no caben ahí.
- Para generar el pronóstico de hoy (con el repositorio completo y las dependencias de la raíz):

```bash
python -m pip install -r requirements.txt
python app/export_snapshot.py     # baja el GFS actual y corre los 54 modelos de models/
```

  Si ese `app/static/snapshot.json` se sube a GitHub, la app publicada lo toma sola en unos 10 minutos.
- `app/` es el visor técnico **ChacraClima 3K**. Carga los mismos 54 pesos en vivo y muestra los mapas del modelo y del GFS hora por hora: `python app/main.py` y abre http://127.0.0.1:8000.

## Reproducir la submission de Kaggle

El modelo de la app es el de la submission `submission_v5_v3.csv`. Para regenerarla, con los datos oficiales de Kaggle (`train.npz`, `test.npz`, `static.npz` y `sample_submission.csv`) dentro de `data/`:

```bash
jupyter notebook train/submission_notebook.ipynb
```

El notebook usa solo la data oficial y semillas fijas. Primero revisa que estén los 54 checkpoints (si falta alguno, lo entrena y puede continuar donde se quedó). Después genera `submission.csv` con 646 800 filas y sin nulos. Las salidas ya están guardadas dentro del notebook.

La rama `feat/v5-fusion` guarda experimentos posteriores que no son submissions finales y no forman parte de lo que se entrega.

## Estructura del repositorio

```text
├── README.md, REPORTE_PRODUCTO.md, requirements.txt
├── allpavoz/   la app: AllpaVoz 3K (FastAPI y una web sin paso de compilación), con sus pruebas en allpavoz/tests
├── app/        el motor del modelo (motor_clima.py, gfs_forecast.py, export_snapshot.py) y el visor ChacraClima
├── models/     pesos de v5_v3 (54 checkpoints) y blend_config_v5.json
├── train/      submission_notebook.ipynb y el código de entrenamiento
└── data/       aquí se pone la data de Kaggle (no se sube a GitHub)
```

## Lo que hay que tener presente

- El pronóstico es **precalculado** (48 horas). Si ya no cubre la hora actual, la app lo dice en pantalla con su fecha, nunca lo hace pasar por el de hoy.
- Los límites de daño por cultivo (papa −2 °C, maíz −2 °C, quinua −3 °C, palta −1 °C) y las alturas de siembra son valores de referencia, no están calibrados en campo. La app recomienda confirmarlos con un técnico agrario (INIA, AgroRural).
- Los avisos de la Comunidad no están verificados y no cambian el pronóstico.
- El quechua es referencial: falta validarlo con hablantes.
- No hay ninguna clave de API en el código.

Más detalle, límites y próximos pasos: [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md).

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
