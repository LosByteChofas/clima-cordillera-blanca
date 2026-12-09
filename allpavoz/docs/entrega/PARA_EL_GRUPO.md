# AllpaVoz 3K · para el grupo · cierre HOY martes 8 de diciembre, 23:59 (hora de Lima)

Lo que se necesita para entregar ya está armado. Aquí está quién hace qué, en orden. Meta: **enviar el formulario antes de las 20:00** y dejar el resto de la noche de margen.

## 0. Decisiones ya tomadas (si alguien no está de acuerdo, avisen en el grupo ahora)
- **Producto oficial:** AllpaVoz 3K → https://allpavoz.vercel.app. ChacraClima 3K queda dentro del repositorio como visor técnico del mismo modelo (`app/`), que sí carga los 54 pesos en vivo.
- **Modelo del producto:** `v5_v3` (54 redes), `submission_v5_v3.csv`, **0.51879**.
- **Finales de Kaggle (regla de la Guía: «tu submission tiene que poder reproducirse desde tu repositorio»):** `submission_v5_v3` (0.51879), que reproduce el notebook de `train/`, y una segunda cuyo código y pesos estén en el repo. **No marcar `v15_final` ni `v15_sweet`**: dependen de predicciones guardadas y archivos OOF que no están en el repositorio. Si no marcan `v5_v3`, hay que cambiar el modelo que dicen README y REPORTE.

## 1. Quién hace qué (todo puede ir en paralelo)
| Quién | Tarea | Tiempo |
|---|---|---|
| **Diego M.** | Publicar la versión 1.4.0 en Vercel (`desplegar.bat`, ver `LEEME_PRIMERO.md`). Sin esto no existe `/guion.html` en la web. | 5 min |
| **Quien tenga la PC con GPU y los pesos** | Pronóstico de **hoy**: `python app\export_snapshot.py` y subir `app/static/snapshot.json` al repositorio. La app lo toma sola en unos 15 minutos. Si no se puede, se graba igual: la app dice la fecha del pronóstico. | 10–15 min |
| **Quien administre el repositorio** | Pasos de la sección 2. | 15 min |
| **Quien grabe** | Sección 3 (video). Necesita la versión 1.4.0 publicada, o correr la app en su PC con `iniciar.bat`. | 30–45 min |
| **Quien envíe el formulario** | Sección 4, con el enlace del video ya pegado. | 10 min |

## 2. Repositorio (`LosByteChofas/clima-cordillera-blanca`)
Hoy la página principal muestra la plantilla de los organizadores: el trabajo está en la rama `feat/modelo-v5`. El jurado entra por la rama principal, así que hay que fusionar.
1. En una carpeta nueva: `git clone https://github.com/LosByteChofas/clima-cordillera-blanca.git` y `git checkout feat/modelo-v5`.
2. Copiar a la raíz: la carpeta **`allpavoz/`** completa, y reemplazar **`README.md`** y **`REPORTE_PRODUCTO.md`** por los nuevos (están en `allpavoz/docs/entrega/`). **No copiar** `.env.local` ni `.vercel`.
3. `git add allpavoz README.md REPORTE_PRODUCTO.md` · `git commit -m "Entrega final: AllpaVoz 3K, README y REPORTE"` · `git push`.
4. En GitHub: **Pull requests → New pull request** → base `main`, compare `feat/modelo-v5` → Create → **Merge**. (Si prefieren, Settings → Branches → cambiar la rama por defecto a `feat/modelo-v5`.)
5. Settings → General → **Change visibility → Public**. Compruébenlo abriendo el repositorio en una ventana de incógnito: debe verse el README de AllpaVoz, la carpeta `models/` y `train/submission_notebook.ipynb`.
6. No mezclen la rama `feat/v5-fusion` (1 GB de pesos de experimentos que no son finales) en `main`: el README ya la nombra como rama aparte.
7. Revisen que el `README.md` diga el enlace del video (ver 3.7) y que `requirements.txt` de la raíz tenga las versiones que usaron (hoy tiene `>=`; si pueden, `pip freeze` del entorno de entrenamiento).
8. El README ya no presenta `v15_final` como final. Si no marcan `v5_v3`, avisen: hay que cambiar el modelo que dicen README y REPORTE.

## 3. Video (máximo 5:00, enlace público)
1. Abran **https://allpavoz.vercel.app/guion.html** (Chrome o Edge, en computadora; si corren la app en su PC con `iniciar.bat`, es http://localhost:8000/guion.html). Es el teleprompter: tiene el texto, el reloj y las listas de «Antes de grabar» y «Después de grabar».
2. Pulsen **Abrir la app (ventana para grabar)**: aparece la app en una ventana angosta. **Esa** es la ventana que se graba (con micrófono y audio del sistema para que se oiga la voz de la app: Xbox Game Bar con `Win+G`, OBS, Loom o Clipchamp).
3. Hagan **un ensayo completo** con **Empezar**: la app se mueve sola por los 7 pasos mientras leen la frase resaltada. Con el ritmo «Normal» dura **4:40**; «Rápido» dura 4:12 y «Lento» 5:17, que pasa de 5:00 (el teleprompter lo avisa): no usen «Lento» en la toma final.
4. Cuando el teleprompter diga «La app habla el aviso completo: calla hasta que termine», **callen**: la app lee el aviso (unos 20 s) y el teleprompter sigue solo al terminar.
5. Graben la toma buena. Revisen que dure 5:00 o menos y que se oigan las dos voces.
6. Súbanlo con enlace que abra cualquiera (YouTube «Público» o «No listado», o Drive «Cualquiera con el enlace») y ábranlo en incógnito para comprobarlo.
7. Peguen el enlace en `README.md` y `REPORTE_PRODUCTO.md` (donde dice `[PEGAR ENLACE PÚBLICO DEL VIDEO]`), y súbanlo al repositorio (`git add`, `commit`, `push`; si ya fusionaron, directo a `main`).
8. Si graban desde el celular o la app no se mueve sola: quiten la marca «La app se mueve sola» y sigan los «Haz esto» de cada paso. El guion completo está en `docs/guion_video_5min.md`.

## 4. Formulario: qué se entrega (A–D)
| | Entregable | Cómo comprobarlo |
|---|---|---|
| **A** | 2 submissions finales marcadas en Kaggle | En Kaggle, antes de las 23:59: `submission_v5_v3` + la mejor submission que se reproduzca desde el repo (no `v15_*`). |
| **B** | URL del repositorio público | Abierto en incógnito se ve el README de AllpaVoz. |
| **C** | Producto (enlace o README para correrlo) | https://allpavoz.vercel.app responde, `/api/health` dice `"status":"ok"`; el README trae los 4 pasos para correrlo. |
| **D** | Video público de 5 minutos o menos | El enlace abre en incógnito y dura ≤ 5:00. |

Antes de enviar, relean la **Guía del participante** por si pide algo más del video (por ejemplo, que aparezcan los integrantes) o del formulario. Si dicen en voz alta un puesto del ranking, verifíquenlo hoy en Kaggle: el guion no dice ninguno.

## 5. Mensaje para el grupo (WhatsApp)
Está en `MENSAJE_PARA_EL_GRUPO.txt`.
