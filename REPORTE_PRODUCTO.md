# Reporte del producto · Los ByteChofas

**Integrantes:** Diego Miranda Falcon, SoteloDiego
**Producto:** Se ejecuta en local (ver README.md y `app/ejemplo_producto.py`)
**Video pitch:** [pendiente]

---

## 1. ¿Qué modelo o arquitectura usaron?

Construimos un **ensamble multifamilia físicamente guiado (`v15_final`)** entrenado estrictamente con los datos oficiales (`train.npz`, `static.npz`), integrando arquitecturas ortogonales de última generación sobre features físicas sin *drift* estacional (`v6 → v8_cross → v9`):

1. **Especialistas Físicos `v15` (`features_v9` — advección PDE exacta del WRF, ciclo diurno ±12h/±24h, Sky-View Factor, profundidad de valle, barreras upwind y Froude):**
   - **`ThermoSpecialistNet` y `ThermoDewNet`:** predicen $(T_d, T)$ y derivan la humedad relativa (`RH`) de forma diferenciable vía **Magnus-Tetens**.
   - **`WindSpecialistNet` y `WindFlowNet`:** predicen residuales de viento rotados al eje de la Cordillera Blanca (`32°`) con pérdida vectorial y de gradientes espaciales.
   - **`FullDay3DPhysNet` (Wind y Thermo):** red 3D espaciotemporal real (`Conv3d` + *Temporal Transformer* sobre las 24h del día aislando el reinicio de `00 UTC`).
   - **Especialistas *Direct-Causal* (`base='clim'`, causales):** máxima ortogonalidad frente a redes basadas en interpolación GFS.
2. **Arquitecturas ortogonales `v6/v8/v10/v11`:** `PhysResUNet`, `ConvNeXtUNet` (7×7), `SpectralUNO` (operador espectral Fourier 2D), `TopoMeshGNN` (red de grafos dirigida por relieve y advección upwind), `FullDayPhysNet` y especialista `00 UTC` (`spec00_v6`).
3. **Ancla estable `v5+` y `4-familias` (congelada):** 12-CNN + `PhysAttenNet` + `SynopticFiLMNet` + `SpectralFNO-FiLMNet` + `modelo_v3`, preservada para máxima estabilidad estacional.
4. **Adaptación de dominio *Noisy Student* R1 + Calibración física:** 1 ronda de *pseudo-labeling* con enmascaramiento estricto de `00 UTC`, suavizado temporal gaussiano 1-DOF por variable (`SIGMAS_T`), calibración solar híbrida (`Hora` y `Elev × Hora` en `U`) y corrección espacial 2D de consenso nocturno/`03 UTC`.

| | |
|---|---|
| Arquitectura | Ensamble multifamilia `v15_final`: Especialistas `v9` + `FullDay3D` + `Direct-Causal` + `TopoMeshGNN` + `SpectralUNO` + `ConvNeXt` + `v5+` + `4f` + *Noisy Student* R1 |
| Parámetros / tamaño de los pesos | Pesos FP16 en `models/` (todos los archivos individuales `< 15 MB`) |
| Score en el leaderboard público | **0.52454** (`submission_v15_final.csv`, md5 `5cffa6ea661f`) |
| Score en validación local (OOF `v15`) | `dev` (1–15 Jun): **0.51644** · `hold` (16–30 Jun): **0.51017** (`00 UTC`: `0.9082`) |
| Tiempo de inferencia (792 horas de test / 33 días) y hardware | ~40 segundos en NVIDIA GeForce RTX 4060 Ti (8 GB VRAM) |

## 2. ¿Para quién es y qué problema le resuelve?

Está dirigido a **agricultores altoandinos, guías de alta montaña y autoridades locales de gestión de riesgos** en el Callejón de Huaylas y la Cordillera Blanca. Hoy toman decisiones críticas (protección de cultivos ante heladas nocturnas, planificación de ascensos en nevados y alertas por vientos fuertes) usando pronósticos globales de ~27 km (GFS) que promedian valles y cumbres en una sola celda y subestiman el enfriamiento nocturno y la canalización del viento en quebradas.

## 3. ¿Cuál es la propuesta de valor del producto?

Convierte un pronóstico global grueso (27 km) en mapas locales de **3 km de resolución** en ~2 segundos en GPU local, permitiendo anticipar **heladas puntuales por quebrada, rachas de viento orográfico y humedad extrema** sin depender de horas de cómputo en supercomputadoras con WRF.

## 4. ¿Por qué tu producto es diferente a algo usual?

Las aplicaciones meteorológicas comunes muestran el pronóstico interpolado de modelos globales (27 km) sin modelar la interacción física entre el viento sinóptico, la pendiente del terreno y el microclima andino. Nuestro modelo combina operadores espectrales (FNO), atención espacial global y física orográfica ($\vec{v}\cdot\nabla\text{DEM}$) entrenados directamente sobre simulaciones WRF de 3 km sobre la Cordillera Blanca.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. [`app/gfs_forecast.py`](app/gfs_forecast.py) descarga el pronóstico GFS actual (grilla `17×13`) desde Open-Meteo con caché local y arma ventanas causales `[t-2, t-1, t]`.
2. `predecir()` en [`app/ejemplo_producto.py`](app/ejemplo_producto.py) ejecuta el ensamble de 4 familias cargando los pesos de `models/` y devuelve mapas de `70×35` (`RH, T, U, V`) a 3 km.
3. `alerta_heladas()` identifica las celdas donde la temperatura desciende por debajo de 0 °C, calcula la hora local (Lima) de la mínima y genera un mapa de alerta visual sobre el relieve (`app/salidas/alerta_heladas.png`).

## 6. Limitaciones y próximos pasos

* **Limitaciones:** El modelo fue entrenado con datos de febrero a junio y evaluado en julio–agosto; los eventos convectivos extremos muy localizados y la varianza máxima de ráfagas de viento tienden a suavizarse al promediar múltiples redes.
* **Próximos pasos:** Desplegar alertas automáticas vía WhatsApp/Telegram para comunidades agrícolas, agregar mapas de riesgo por índice de viento + sensación térmica para montañistas, e incorporar reentrenamiento estacional continuo conforme se acumulen nuevos meses de pronóstico.
