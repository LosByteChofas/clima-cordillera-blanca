# Diego · qué hacer ahora (martes 8 de diciembre) — cierre 23:59 hora de Lima

Versión **1.4.0**. La app y los entregables están hechos y probados. Lo que falta solo lo pueden hacer ustedes; cada paso dice cuánto tarda y quién.

## Lo nuevo de la 1.4.0
- **Teleprompter para grabar el video:** `/guion.html` (en https://allpavoz.vercel.app/guion.html una vez publicada). Muestra el texto frase por frase con reloj (4:40 a ritmo normal; límite 5:00), abre la app en una ventana angosta y **la mueve sola** por los 7 pasos: pasa de Hoy a la Vista Jurado, desliza la lupa, lanza el aviso hablado y espera a que termine, abre el mapa y «¿Cómo elegimos estas zonas?», lee el inicio del boletín, cambia a quechua y simula «sin señal». Trae las listas «Antes» y «Después de grabar». Si la app no se mueve sola, cada paso trae su «Haz esto».
- **Entregables finales** en `docs/entrega/`: `README.md` y `REPORTE_PRODUCTO.md` (para la raíz del repositorio), `PARA_EL_GRUPO.md` (quién hace qué, pasos del repositorio, formulario A a D) y `MENSAJE_PARA_EL_GRUPO.txt`. El guion en papel está en `docs/guion_video_5min.md` (se genera del mismo archivo que lee el teleprompter).
- **Arreglo importante:** los 4 pasos del README para correr la app **fallaban en una PC limpia** (faltaba `uvicorn` en `requirements.txt`). Ya está y se probó en un entorno vacío con los mismos comandos.
- Sin cambios para el agricultor: lo de las versiones anteriores sigue igual (v3.1: boletín de radio correcto con pronóstico guardado; v3: un solo aviso por teléfono en la Comunidad; v2: criterio del mapa «Dónde»).

## A. Publicar la 1.4.0 (5 min, tú)
1. Abre `AllpaVoz3K_para_repo_v4.zip` y **copia la carpeta `allpavoz` a una carpeta nueva en `Descargas`** (por ejemplo `AllpaVoz3K_para_repo_v4`), como las veces anteriores.
2. Doble clic en **`desplegar.bat`** (dentro de esa carpeta `allpavoz`). Espera «Production: https://allpavoz.vercel.app».
   - Si el `.bat` no abre: en PowerShell, `cd $HOME\Downloads\AllpaVoz3K_para_repo_v4\allpavoz` y `npx.cmd vercel --prod --yes` (en PowerShell se escribe `npx.cmd`, no `npx`).
3. Abre https://allpavoz.vercel.app/api/health → debe decir `"status":"ok"` y `"version":"1.4.0-snapshot"`. Luego abre https://allpavoz.vercel.app/guion.html: debe verse el teleprompter.
4. **No subas a GitHub** `.env.local` ni la carpeta `.vercel` que crea Vercel.
Mientras no haya pronóstico nuevo verás el chip **Archivo** y el aviso «Pronóstico del 29 de noviembre»: es lo correcto, la app no finge que es de hoy.

## B. Pasar todo al grupo (5 min, tú)
Mándales `PARA_EL_GRUPO.md` y el texto de `MENSAJE_PARA_EL_GRUPO.txt`. Decisiones que dejé escritas y que el grupo debe confirmar: el producto oficial es AllpaVoz 3K (ChacraClima queda en `app/` como visor técnico) y las finales de Kaggle recomendadas.

## C. Pronóstico de hoy (10 a 15 min, quien tenga el motor del equipo)
El que viene incluido es del 29 de noviembre. En la PC con los pesos y la GPU:
```powershell
python app\export_snapshot.py          # modelo + GFS de hoy -> app\static\snapshot.json (unos 15 s con GPU)
```
Después, **una** de estas dos: subir ese archivo al repositorio (`git add app/static/snapshot.json`, commit y push a `feat/modelo-v5` o `main`: en unos 15 minutos la app publicada lo toma sola) o arrastrarlo encima de `actualizar_y_desplegar.bat`.
Comprueba en `/api/health` que `provider.origin` y la fecha cambiaron. **Hazlo antes de grabar**, así el video empieza con el pronóstico de hoy.

## D. Kaggle (5 min, tú)
Marca tus 2 finales **antes de las 23:59**: `submission_v5_v3` (0.51879), que usa el producto y reproduce el notebook de `train/`, y una segunda que se reproduzca desde el repo. **No marques `v15_final` ni `v15_sweet`**: la Guía exige que la submission se reproduzca desde el repositorio y esas no. Si no marcas `v5_v3`, hay que cambiar el modelo que dicen README y REPORTE.

## E. Repositorio (quien lo administre; pasos en `PARA_EL_GRUPO.md`)
La página principal de `LosByteChofas/clima-cordillera-blanca` muestra la plantilla de los organizadores; el trabajo está en `feat/modelo-v5`. Hay que subir `allpavoz/` + los dos documentos, fusionar a `main` y poner el repositorio en público. Compruébalo en una ventana de incógnito.

## F. Avisar al equipo del modelo
El pronóstico del 29 de noviembre trae, cada día a las 00 UTC (19:00 de Perú), una hora aislada más fría que su entorno (hasta 9 °C) en cientos de celdas. No afecta ningún aviso (cae fuera de la madrugada), pero parece un fallo al encadenar los bloques de 24 h o en la primera hora del día al exportar. Revisar `export_snapshot.py` y el motor.

## Lo que no pude hacer por ti
- Publicar en tu Vercel (no tengo tu sesión): por eso el doble clic.
- Correr el modelo de hoy (no tengo los pesos ni la GPU) ni grabar el video.
- Marcar las finales de Kaggle, hacer público el repositorio, subir al repositorio del equipo ni enviar el formulario.
