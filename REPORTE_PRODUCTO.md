# Reporte del producto · Los ByteChofas

**Integrantes:** Diego Miranda Falcon, SoteloDiego
**Producto:** Se ejecuta en local (ver README.md y `app/ejemplo_producto.py`)
**Video pitch:** [pendiente]

---

## 1. ¿Qué modelo o arquitectura usaron?

Construimos un **ensamble heterogéneo de 4 familias de arquitecturas físicas** (`24` checkpoints en total) entrenado estrictamente con los datos oficiales (`train.npz`, `static.npz`) y ventana causal `[t-2, t-1, t]`:

1. **Ensamble Base 12-CNN (`RedCNN`):** 12 redes convolucionales residuales ($w=128$, 6 con codificación horaria seno/coseno y 6 one-hot) que predicen anomalías respecto a la climatología horaria del WRF.
2. **`PhysAttenNet` (3 semillas):** Convoluciones dilatadas multiescala ($d=1,2,4$) + **Self-Attention espacial global** sobre tokens $35 \times 17$ + cabezas separadas para termodinámica (`RH, T`) y dinámica (`U, V`), con residual físico directo del GFS, forzamiento orográfico ($\vec{v}\cdot\nabla\text{DEM}$), ponderación por recencia y EMA.
3. **`SynopticFiLMNet` (3 semillas):** Arquitectura dual-escala que codifica primero la **grilla sinóptica completa `17×13` del GFS** (`Conv3d` + Self-Attention sobre los 221 nodos) antes de proyectar a `70×35`, con **condicionamiento FiLM por hora UTC** ($\gamma(h), \beta(h)$) para separar `00 UTC` de `03–21 UTC`.
4. **`SpectralFNO-FiLMNet` (5 semillas, 12 épocas óptimas):** **Fourier Neural Operator 2D (`rfft2`/`irfft2`)** combinado con convoluciones locales, rama sinóptica y FiLM, optimizado con pérdida directa de la métrica de competencia.
5. **Ancla causal `modelo_v3`:** U-Net causal sobre residual lineal por píxel (8% de peso).

| | |
|---|---|
| Arquitectura | Ensamble 4 familias: 12-CNN + PhysAttenNet + SynopticFiLMNet + SpectralFNO-FiLMNet (+ v3) |
| Parámetros / tamaño de los pesos | ~350 MB en `models/` (todos los archivos `< 58 MB` en formato FP16/FP32) |
| Score en el leaderboard público | **0.51085** (`0.51085` en 4 familias; versión `fno12_5seeds` lista) |
| Score en validación local | `dev` (1–15 Jun): **0.51076** · `hold` (16–30 Jun): **0.49992** |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~1–2 segundos en NVIDIA GeForce RTX 4060 Ti (8 GB VRAM) |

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
