# ChacraClima 3K · Los ByteChofas (Hackathon IA PUCP 2026)

**Alertas microclimáticas agrícolas a 3 km para la Cordillera Blanca (Callejón de Huaylas y Conchucos), en Español y Quechua Áncash.**

Convierte el pronóstico global GFS (~27 km) en mapas de alta resolución (~3 km, grilla `70×35`) de humedad relativa (`RH`), temperatura (`T`) y viento (`U, V`), y traduce esas salidas físicas en decisiones concretas de campo: **riesgo de helada radiativa, ventana segura de fumigación y riego por estrés hídrico (`VPD`)**, con comparador en vivo **27 km vs. 3 km** y soporte **PWA offline-first**.

- **Equipo:** **Los ByteChofas** — Edwin Piero Badillo Castillo · Diego Rodolfo Miranda Falcon · Alvaro Matias Salazar Zapata · Diego Alejandro Sotelo Atuncar
- **Score Kaggle Public LB (`submission_v5_v3.csv`):** **`0.51879`** (puesto #4)
- **Video pitch:** *[Agregar enlace antes de la entrega]*
- **Reporte técnico completo:** [REPORTE_PRODUCTO.md](REPORTE_PRODUCTO.md)

---

## Qué hace el producto (`app/`)

- **Mapa interactivo 3 km (`70×35`):** Alterna entre **IA 3 km (`v5_v3`)**, **GFS 27 km**, mapa diferencial **`IA − GFS`** y **Relieve (`DEM`)**, con selector temporal hora por hora (48 h) y clic libre en cualquier parcela.
- **Comparador físico 27 km vs. 3 km:** Muestra la corrección real en °C y horas bajo `0 °C` que el GFS global oculta al suavizar valles y laderas andinas.
- **Tres semáforos agronómicos:**
  1. **Riesgo de Helada:** Combina `T` mínima prevista con calma nocturna de viento (`≤ 2.5 m/s`) para detectar heladas radiativas.
  2. **Ventana de Fumigación:** Identifica la franja diurna óptima con viento moderado (`0.8–4.0 m/s`), `RH` adecuada y bajo riesgo de evaporación (`VPD`).
  3. **Riego y Estrés Hídrico:** Calcula déficit de presión de vapor (`VPD`) y sugiere riego temprano o riego nocturno anti-helada.
- **Bilingüe y listo para zonas con poca señal:** Toggle **Español / Quechua Áncash**, botón de **alerta compacta para WhatsApp** y caché **PWA (`Service Worker` + `localStorage`)** para consultar la última descarga sin conexión.

---

## Cómo instalar y ejecutar en pocos pasos

> **No requiere descargar `data/` ni Node.js.** El repositorio ya incluye los 54 checkpoints de `submission_v5_v3` y la referencia ligera del relieve (`models/static_ref.npz`). Detecta GPU CUDA automáticamente y hace fallback transparente a CPU.

```bash
# 1. Crear entorno virtual e instalar dependencias
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Iniciar la aplicación web (FastAPI + PWA)
python app/main.py
```

Luego abre en tu navegador: **`http://127.0.0.1:8000`**

*(La primera carga descarga el GFS actual de Open-Meteo y ejecuta los 54 modelos una vez, guardando `app/gfs_cache.npz` y `app/forecast_cache_v5_v3.npz`; todas las consultas posteriores responden en milisegundos.)*

---

## Reproducibilidad del modelo (`train/`)

El modelo usado en la aplicación corresponde **exactamente** a la submission **`submission_v5_v3.csv` (`0.51879` en Kaggle)**. Para reproducir el entrenamiento y la generación de `submission.csv` desde cero con la data oficial de Kaggle en `data/` (`train.npz`, `test.npz`, `static.npz`, `sample_submission.csv`):

```bash
jupyter notebook train/submission_notebook.ipynb
```

Estructura clave del repositorio:

```text
├── README.md
├── REPORTE_PRODUCTO.md
├── requirements.txt
├── app/
│   ├── main.py              ← Servidor FastAPI + rutas API y PWA
│   ├── motor_clima.py       ← Motor de inferencia oficial (ensamble v5_v3, 54 redes)
│   ├── gfs_forecast.py      ← Descarga GFS actual desde Open-Meteo con caché
│   └── static/              ← Interfaz Editorial Swiss Bento PWA (HTML/CSS/JS + Offline SW)
├── models/
│   ├── v4/                  ← 29 checkpoints (PhysResUNet, ConvNeXt, UNO, STUNet, FlatDil, Spec00)
│   ├── ensamble/            ← 24 checkpoints CNN base (ctrl_w128)
│   ├── modelo_v3.pt         ← U-Net causal complementario
│   ├── blend_config_v5.json ← Pesos óptimos por variable y régimen
│   └── static_ref.npz       ← Grilla y DEM oficial de Cordillera Blanca (sin data privada)
└── train/
    ├── submission_notebook.ipynb ← Notebook reproducible de entrenamiento y submission
    └── v4/                  ← Módulos de entrenamiento OOF, física y optimización del ensamble
```
