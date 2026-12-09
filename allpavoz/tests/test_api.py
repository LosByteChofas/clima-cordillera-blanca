# Recorrido de la API en proceso: distritos x cultivos x endpoints, pronóstico real y 3 simulaciones, reglas de honestidad.
# Uso: python tests/test_api.py   (necesita httpx2: python -m pip install httpx2 (si el error pide otro nombre, instala ese); con fastapi 0.110 usar httpx<0.28)
# Termina con 'RESUMEN: N de N' y código de salida 0 si todo pasa.
# Recorrido completo de la API (en proceso, sin red): todos los distritos x cultivos x endpoints, con el pronóstico real
# (archivo) y con los 3 escenarios de simulación. Comprueba que nada falla y que se cumplen las reglas de honestidad.
import sys, os, json, itertools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]      # carpeta allpavoz/
sys.path.insert(0, str(ROOT))
os.environ["ALLPAVOZ_SNAPSHOT_URL"] = "off"
from fastapi.testclient import TestClient
from app.backend import main
R = []
def ok(n, c, e=""): c = bool(c); R.append(c); print(("OK   " if c else "FALLA"), n, ("| " + str(e)[:300]) if e else "", flush=True)
c = TestClient(main.app)
dist = c.get("/api/districts").json()
ids = [d["id"] for d in (dist["districts"] if isinstance(dist, dict) else dist)]
crops = ["papa_nativa", "maiz_amilaceo", "quinua", "palta"]
ok("6 distritos del Callejón", len(ids) == 6, ids)

def sweep(tag, cookies=None):
    c.cookies.clear()
    if cookies: c.cookies.set("apv_scn", cookies)
    bad = []
    n = 0
    for d in ids:
        r = c.get("/api/crops/overview", params={"district": d}); n += 1
        if r.status_code != 200 or len(r.json()["crops"]) != 4: bad.append(("overview", d, r.status_code))
        for cr in crops:
            for path in ("/api/home", "/api/sowing/advice", "/api/topography"):
                r = c.get(path, params={"district": d, "crop": cr}); n += 1
                if r.status_code != 200: bad.append((path, d, cr, r.status_code, r.text[:120]))
        for path in ("/api/radio/bulletin",):
            r = c.get(path, params={"district": d, "crop": "papa_nativa"}); n += 1
            if r.status_code != 200: bad.append((path, d, r.status_code))
    ok(f"[{tag}] {n} llamadas sin error", not bad, bad[:3])

sweep("real (archivo)")
sweep("sim: normal", "normal"); sweep("sim: helada blanca", "helada_blanca"); sweep("sim: helada negra", "helada_negra")

# honestidad con el pronóstico real (archivo del 29 nov)
c.cookies.clear()
h = c.get("/api/home", params={"district": "huaraz", "crop": "papa_nativa"}).json()
ok("archivo: la fuente se declara real/precalculada y vieja", h["source"]["kind"] == "precalculado" and h["source"].get("stale") in (True, None), h["source"])
ok("archivo: sin recordatorios (todo es del pasado)", h["reminders"] == [], h["reminders"])
ok("archivo: la noche se nombra con fecha absoluta", "noviembre" in h["tonight"]["label"].lower(), h["tonight"]["label"])
ok("archivo: la gráfica no marca 'ahora'", h["outlook"]["now_idx"] is None)
ok("archivo: hay comparación con el GFS", h["downscale"] and "GFS" in h["downscale"]["text"], h["downscale"] and h["downscale"]["text"][:100])
ok("archivo: texto para compartir presente y honesto", "AllpaVoz" in h["share_text"] and ("noviembre" in h["share_text"].lower() or "archivo" in h["share_text"].lower()), h["share_text"][:160].replace("\n", " | "))
ov = c.get("/api/crops/overview", params={"district": "huaraz"}).json()
ok("resumen de cultivos: 4 y con etiqueta legible", len(ov["crops"]) == 4 and all(x["label"] for x in ov["crops"]), [(x["short"], x["label"]) for x in ov["crops"]])
# picos aislados: los puntos sospechosos nunca están dentro de la madrugada
pts = h["outlook"]["points"]
ok("picos sospechosos fuera de la madrugada (01–06 h)", not [p for p in pts if p["suspect"] and p["in_window"]], [p["hour_peru"] for p in pts if p["suspect"]][:4])
ok("el titular usa solo la madrugada", "madrugada" in h["outlook"]["headline"], h["outlook"]["headline"])
disc = h["outlook"].get("discussion", [])
ok("lectura del pronosticador: 2 a 5 frases de texto", 2 <= len(disc) <= 5 and all(isinstance(s, str) and len(s) > 20 for s in disc), disc)
ok("lectura del pronosticador: sin probabilidades inventadas", not any("%" in s and "probab" in s.lower() for s in disc))
print("   ", " | ".join(disc))

# simulación: recordatorios para el futuro real y no más de lo prometido
c.cookies.set("apv_scn", "helada_negra")
h = c.get("/api/home", params={"district": "huaraz", "crop": "papa_nativa"}).json()
ok("simulación: hay recordatorios futuros", len(h["reminders"]) >= 1, [r["title"] for r in h["reminders"]])
ok("simulación: cada recordatorio tiene fecha/hora y aviso previo", all(r.get("start_utc") or r.get("start_peru") for r in h["reminders"]), h["reminders"][:1])
ok("simulación: se declara como simulación", h["source"]["kind"] == "simulado", h["source"]["kind"])
ok("simulación: sin comparación GFS (no es el modelo)", h["downscale"] is None)

# salud y proveedor
c.cookies.clear()
hl = c.get("/api/health").json()
ok("health: ok + origen + remoto", hl["status"] == "ok" and hl["provider"].get("origin") and "remote" in hl["provider"], {k: hl["provider"].get(k) for k in ("origin", "remote")})
# cuadro elegido en el mapa o por GPS: todo se mide desde ESE cuadro (caso real: distrito Huaraz con un cuadro de Caraz)
c.cookies.clear()
ta = c.get("/api/topography", params={"district": "huaraz", "cell": "45,8", "crop": "palta"}).json()
tb = c.get("/api/topography", params={"district": "caraz", "crop": "palta"}).json()
zs = ta["safe"] + ta["avoid"]
ok("cuadro elegido: ninguna zona queda a decenas de km (antes salía '64,3 km')", zs and all(z["distance_km"] <= 18 for z in zs), [(z["where"], z["distance_km"]) for z in zs])
ok("cuadro elegido: mismas zonas que el distrito de ese cuadro (±1 km)", [z["cell"] for z in ta["safe"]] == [z["cell"] for z in tb["safe"]]
   and all(abs(x["distance_km"] - y["distance_km"]) <= 1 for x, y in zip(ta["safe"], tb["safe"])), ([z["distance_km"] for z in ta["safe"]], [z["distance_km"] for z in tb["safe"]]))
ok("cuadro elegido: la altura del lugar es la del cuadro (2 292 m), no la del distrito", ta["location"]["town_alt_m"] == 2292, ta["location"]["town_alt_m"])
sa = c.get("/api/sowing/advice", params={"district": "huaraz", "cell": "45,8", "crop": "papa_nativa"}).json()
ok("cuadro elegido: la papa se juzga con la altura del cuadro (2 292 m: fuera de su rango)", sa["altitude"]["ok"] is False, sa["altitude"])
ov2 = c.get("/api/crops/overview", params={"district": "huaraz", "cell": "45,8"}).json()
lab = {x["short"]: x["label"] for x in ov2["crops"]}
ok("cuadro elegido: resumen de cultivos con la altura del cuadro (papa y quinua 'Altitud no ideal'; maíz y palta sí)",
   lab["Papa"] == "Altitud no ideal" and lab["Quinua"] == "Altitud no ideal" and lab["Maíz"] != "Altitud no ideal" and lab["Palta"] != "Altitud no ideal", lab)

# el mapa dice con qué criterio elige y cuándo no hay helada o no hay terreno cerca
tp = c.get("/api/topography", params={"district": "huaraz", "crop": "papa_nativa"}).json()
ok("mapa: trae cultivo, radio y criterios en español", tp["crop_name"] == "Papa nativa" and tp["radius_km"] == 18 and len(tp["criteria"]) >= 5 and all(isinstance(x, str) and x for x in tp["criteria"]), tp["criteria"][:2])
ok("mapa: pronóstico real sin helada que dañe la papa → lo avisa", tp["no_frost_nearby"] is True and tp["safe_kind"] == "protegida" and tp["avoid"] == [], (tp["no_frost_nearby"], tp["counts"]))
tpa = c.get("/api/topography", params={"district": "huaraz", "crop": "palta"}).json()
ok("mapa: palta en Huaraz → sin terreno a su altura cerca y lo declara", tpa["nearby_cells"] == 0 and tpa["alt_range"] == [1800, 2600] and tpa["safe"] == [], (tpa["nearby_cells"], tpa["alt_range"]))

# siembra con pronóstico archivado: ni la pantalla ni la voz dicen "hoy"
for cid in ("papa_nativa", "quinua"):
    sw = c.get("/api/sowing/advice", params={"district": "huaraz", "crop": cid}).json()
    txt = (sw["decision"]["headline"] + " " + sw["decision"]["detail"] + " " + sw["voice"]["es"]).lower()
    ok(f"siembra ({cid}) con archivo: nombra la fecha del pronóstico y no promete 'hoy'",
       sw["decision"]["headline"].startswith("Con el pronóstico del 29 de noviembre") and "puedes sembrar" not in txt and "ese pronóstico no es el de hoy" in txt, sw["decision"]["headline"])

# avisos de la comunidad ("Waze del Campo"): un solo aviso por teléfono y distrito en 24 h, textos honestos, boletín con 3 o más avisos
import tempfile
_tmp = tempfile.TemporaryDirectory()
_real_store = main.store
main.store = main.CommunityStore(Path(_tmp.name) / "community.json")      # almacén limpio: no deja archivos en la carpeta
c.cookies.clear()
def post(obs, cid="tel-A", d="catac", **kw):
    body = {"district": d, "observation": obs, "crop": None}
    if cid: body["client_id"] = cid
    return c.post("/api/community/confirm", json=body).json()
t0 = c.get("/api/community/summary", params={"district": "catac"}).json()
ok("avisos: sin avisos al empezar", t0["tally"]["total"] == 0, t0["tally"])
a = post("helo")
ok("avisos: el primer aviso cuenta 1", a["ok"] and not a["duplicate"] and not a["replaced"] and a["tally"]["helo"] == 1 and a["tally"]["total"] == 1, a["tally"])
rep3 = [post("helo") for _ in range(3)]
ok("avisos: repetir lo mismo 3 veces no suma (antes se podía votar varias veces)", all(x["duplicate"] for x in rep3) and rep3[-1]["tally"]["total"] == 1, rep3[-1]["tally"])
r = post("no_helo")
ok("avisos: cambiar de respuesta reemplaza el aviso anterior", r["replaced"] and not r["duplicate"] and r["tally"]["helo"] == 0 and r["tally"]["no_helo"] == 1 and r["tally"]["total"] == 1, r["tally"])
o = post("helo", cid="tel-B")
ok("avisos: otro teléfono cuenta aparte", o["tally"]["total"] == 2 and o["tally"]["helo"] == 1 and o["tally"]["no_helo"] == 1, o["tally"])
y = post("dano_hojas", d="yungay")
ok("avisos: el mismo teléfono puede avisar en otro distrito", y["tally"]["total"] == 1 and y["tally"]["dano_hojas"] == 1, y["tally"])
n1 = post("helo", cid=None, d="recuay"); n2 = post("helo", cid=None, d="recuay")
ok("avisos: omitir el identificador tampoco permite votar de nuevo", n1["tally"]["total"] == 1 and n2["duplicate"] and n2["tally"]["total"] == 1, (n1["tally"], n2["tally"]))
txt = " ".join(x["message"] for x in (a, rep3[0], r))
ok("avisos: mensajes honestos (sin verificar, no cambia el pronóstico, no prometen mejorarlo)", "sin verificar" in txt and "no cambia el pronóstico" in txt and "mejorar" not in txt, txt[:220])
sm = c.get("/api/community/summary", params={"district": "catac"}).json()
ok("avisos: la nota del resumen aclara que no son estadística", "sin verificar" in sm["note"] and "no se usan como estadística" in sm["note"], sm["note"])
bl = lambda: " ".join(c.get("/api/radio/bulletin", params={"district": "catac", "crop": "papa_nativa"}).json()["sentences_es"])
ok("boletín: con 2 avisos no se menciona a la comunidad", "dicen que helaron" not in bl(), bl()[-160:])
post("helo", cid="tel-C")
ok("boletín: con 3 avisos de teléfonos distintos sí, como 'sin verificar'", "Avisos de vecinos, sin verificar: 2 de 3 dicen que helaron sus chacras." in bl(), bl()[-200:])
# Vercel: cada teléfono es su cookie; repetir no suma, cambiar reemplaza y la cookie no crece sin límite
main.SERVERLESS = True; c.cookies.clear()
v1 = post("helo", d="huaraz", cid="x"); v2 = post("helo", d="huaraz", cid="y"); v3 = post("no_helo", d="huaraz", cid="z")
ok("Vercel (cookie del visitante): repetir no suma, cambiar reemplaza (aunque cambie el identificador)", v2["duplicate"] and v3["replaced"] and v3["tally"]["total"] == 1 and v3["tally"]["no_helo"] == 1, (v2["duplicate"], v3["tally"]))
for dd in ids: post("helo", d=dd, cid="x")
for k in range(10): post("no_helo" if k % 2 else "helo", d=ids[k % 6], cid="x")
ck = c.cookies.get("apv_c") or ""
ok("Vercel: la cookie de avisos queda por debajo de 4 000 bytes tras 20 avisos", 0 < len(ck) < 4000, len(ck))
main.SERVERLESS = False; c.cookies.clear()
main.store = _real_store; _tmp.cleanup()

print("\nRESUMEN:", sum(R), "de", len(R)); sys.exit(0 if all(R) else 1)
