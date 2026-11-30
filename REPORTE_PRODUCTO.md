# Reporte del producto · Los ByteChofas

**Integrantes:** Edwin Piero Badillo Castillo, Diego Rodolfo Miranda Falcon, Alvaro Matias Salazar Zapata, Diego Alejandro Sotelo Atuncar  
**Producto:** **ChacraClima 3K** — Alerta Microclimática Agrícola para la Cordillera Blanca (se ejecuta en local y funciona como PWA offline en móvil, ver [README.md](README.md))  
**Modelo utilizado:** Ensamble oficial `submission_v5_v3` (**54 checkpoints**, `0.51879` en Kaggle Public LB)  
**Video pitch:** [Pendiente de enlace]

---

## 1. ¿Qué modelo o arquitectura usaron?

Construimos un **ensamble heterogéneo de 6 familias neuronales + 1 modelo especialista nocturno (`v5_v3`)**, entrenado exclusivamente con la data oficial (`data/train.npz` y `data/static.npz`) y optimizado directamente sobre la métrica oficial de Kaggle (`KaggleMetricLoss`: `1 - mean(RMSE_v / S_v)`):

- **Entradas físicas y ventana GFS:** ventana simétrica de GFS `[-6, -3, -2, -1, 0, +1, +2, +3, +6]` h (respetando huecos por timestamp UTC exacto), gradientes sinópticos esféricos, divergencia y vorticidad; en grilla de 3 km (`70×35`) integramos **14 canales topográficos del DEM** (`dem`, relieve suavizado, anomalía subgrilla, pendientes `dz/dx`, `dz/dy`, magnitud, orientación sin/cos, laplaciana, índices de posición topográfica `TPI 3/7/15`, latitud/longitud), **proyección física del viento sobre ladera** (`u·dz/dx + v·dz/dy`, `-u·dz/dy + v·dz/dx`) y presión de vapor / déficit hídrico de Magnus (`e`, `VPD`).
- **Familias globales `v4` (24 checkpoints):** `PhysResUNet`, `ConvNeXtUNet`, `SpectralUNO` (Fourier 2D), `FullDaySTUNet` (Transformer temporal de 24 h por día UTC completo) y `FlatPhysDilatedNet`.
- **Especialista nocturno `00 UTC` (5 checkpoints):** `ZeroUTCSpecialistNet` sobre base Ridge para capturar el régimen de enfriamiento de las 00:00 UTC.
- **Mezcla con modelos base verificados (25 checkpoints):** `ctrl_w128` (`models/ensamble/net_*.pt`, peso 0.85) + `models/modelo_v3.pt` (peso 0.15), ponderados por variable (`RH`, `T`, `U`, `V`) en `models/blend_config_v5.json`.
- **Validación temporal estricta (sin fuga de futuro):** corte temporal consecutivo en junio 2024: `dev` (1–15 jun) y `hold` (16–30 jun).

| Métrica / Especificación | Valor |
|---|---|
| Arquitectura | Ensamble `v5_v3` (5 familias `v4` + especialista `00 UTC` + `ctrl_w128`/`v3`) |
| Parámetros / tamaño de los pesos | 54 checkpoints (`158.24 MB` total en `models/`; todos los archivos < 7 MB) + `models/static_ref.npz` (`10 KB`) |
| Score en el leaderboard público | **`0.51879`** (`submission_v5_v3.csv`, puesto #4) |
| Score en validación local (`dev` / `hold`) | **`0.51017`** (`dev`) / **`0.50359`** (`hold`) en ensamble OOF `v5` (vs. `0.47985` / `0.47687` en `ctrl_w128`) |
| Tiempo de inferencia (48 h de pronóstico) y hardware | **`15.27 s`** primera ejecución en NVIDIA GTX 1650 (`fp32`); **`< 15 ms`** desde caché `forecast_cache_v5_v3.npz` (con fallback automático a CPU) |

---

## 2. ¿Para quién es y qué problema le resuelve?

Está diseñado para **pequeños y medianos agricultores y juntas de regantes del Callejón de Huaylas y Conchucos** (Huaraz, Caraz, Yungay, Carhuaz, Marcará, Recuay, Olleros, Cátac, Chavín, San Marcos y Huari).

Hoy, las apps meteorológicas globales (grilla de ~27 km) promedian en una sola celda el fondo agrícola del valle con laderas más bajas o picos nevados. Por eso un agricultor recibe una temperatura suavizada (p. ej. `+8.2 °C`) cuando su quebrada caerá varios grados más abajo, o desconoce cuándo el viento local provocará deriva al fumigar. Con **ChacraClima 3K**, decide con anticipación concreta **cuándo aplicar riego anti-helada, cubrir almácigos, en qué franja horaria exacta fumigar sin pérdida de insumo y cuánta demanda hídrica (`VPD`) enfrentará su parcela**.

---

## 3. ¿Cuál es la propuesta de valor del producto?

**Transforma un ensamble climático de 54 redes neuronales (`0.51879` Kaggle) en decisiones agrícolas accionables a 3 km de resolución, en español y quechua Áncash, listas para operar incluso en chacras sin señal móvil.** Permite anticipar enfriamientos locales ocultos para el GFS de 27 km, evitar fumigaciones perdidas por viento fuerte y distribuir alertas compactas en 1 clic por WhatsApp.

---

## 4. ¿Por qué tu producto es diferente a algo usual?

1. **Comparador físico en vivo 27 km vs. 3 km:** Muestra en el mismo mapa y curva horaria la diferencia exacta (`IA − GFS` en °C, viento y humedad) causada por el relieve real (`DEM`), demostrando al instante por qué el pronóstico global se queda corto en la Cordillera Blanca.
2. **Accesibilidad cultural y offline real:** Interfaz bilingüe **Español / Quechua Áncash** de alto contraste para lectura al sol, instalada como **PWA (Progressive Web App)** con caché en el dispositivo (`Service Worker` + `localStorage`) para consultar alertas y recomendaciones dentro de quebradas sin cobertura, además de texto listo para **WhatsApp/SMS**.
3. **Salidas agronómicas derivadas de las 4 variables (`RH, T, U, V`):** No entrega números meteorológicos sueltos, sino tres semáforos accionables: **helada radiativa** (`T` + calma de viento), **ventana óptima de fumigación** (viento + `RH` + `VPD`) y **riego / estrés hídrico**.

---

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **Ingesta con caché (`app/gfs_forecast.py`):** Descarga el pronóstico horario actual del GFS desde Open-Meteo (`past_hours=36`, `forecast_hours=60`) con caché en disco cada 3 horas (y fallback offline automático).
2. **Motor de inferencia oficial (`app/motor_clima.py`):** Pasa la serie continua por exactamente los **54 checkpoints de `submission_v5_v3`** cargando `models/static_ref.npz` y `models/blend_config_v5.json` (sin necesitar `data/train.npz`), produciendo el tensor `(48, 70, 35, 4)` (`RH`, `T`, `U`, `V`) en 3 km y su contraparte bilineal GFS 27 km.
3. **Motor agronómico y PWA (`app/main.py` + `app/static/`):** Calcula punto de rocío, déficit de presión de vapor (`VPD`), riesgo radiativo por calma nocturna y mejor ventana diurna de fumigación; genera los mapas interactivos `Leaflet`, las curvas 48 h `Chart.js`, las alertas en **Español / Quechua Áncash** y el mensaje de WhatsApp.

---

## 6. Limitaciones y próximos pasos

- **Limitaciones actuales:** El modelo fue entrenado con datos oficiales de febrero a junio de 2024 (época húmeda a inicio de seca); en eventos convectivos extremos o vientos muy locales de microquebrada menores a 3 km puede existir incertidumbre residual. La app no incluye aún medición en sitio de humedad de suelo.
- **Próximos pasos:**
  1. **Calibración post-proceso con estaciones SENAMHI** dentro de `app/motor_clima.py` (regla permitida solo en producto) para ajustar sesgos por piso altitudinal.
  2. **Envío automatizado vía bot de WhatsApp / SMS** para juntas de regantes cuando un distrito entre en alerta roja.
  3. **Audios cortos generados en Quechua Áncash** para agricultores con baja lectoescritura.
