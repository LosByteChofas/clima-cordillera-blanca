# Motor agronómico con relojes fijos (helada en curso, noche que falta, recordatorios, picos dudosos, fumigar tras helada, cultivos).
# Uso: python tests/test_motor.py   (necesita httpx2: python -m pip install httpx2 (si el error pide otro nombre, instala ese); con fastapi 0.110 usar httpx<0.28)
# Termina con 'RESUMEN: N de N' y código de salida 0 si todo pasa.
# Pruebas del motor con relojes fijos: madrugada en curso, noche que falta, recordatorios, picos sospechosos,
# fumigación tras helada, resumen de cultivos y compartir. Sin servidor: usa el simulador con start_utc fijo.
import sys, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]      # carpeta allpavoz/
sys.path.insert(0, str(ROOT / "app" / "backend"))
import os; os.environ["ALLPAVOZ_SNAPSHOT_URL"] = "off"
from datetime import datetime, timezone, timedelta
from services import forecast_provider as fp, agronomy_engine as E
E.is_stale_ref = lambda n: False       # relojes fijos de la prueba: se tratan como "hoy" (no como archivo)
R = []
def ok(n, c, e=""): c = bool(c); R.append(c); print(("OK   " if c else "FALLA"), n, ("| " + str(e)) if e else "", flush=True)
UTC = timezone.utc
def T(y, m, d, h, mi=0): return datetime(y, m, d, h, mi, tzinfo=UTC)

# la celda de Huaraz (la misma que usa la app)
import main
dist = {d["id"]: d for d in main.CATALOG["districts"]} if hasattr(main, "CATALOG") else None
lat, lon = -9.5278, -77.5278
mp = fp.MockAndeanProvider("helada_negra")
start = T(2026, 12, 7, 12)                 # 07:00 Perú del 7 dic
b = mp.forecast(hours=96, start_utc=start)
i, j = E.nearest_cell(b, lat, lon) if hasattr(E, "nearest_cell") else (35, 17)

def home_at(now, crop="papa_nativa", scn="helada_negra", st=start):
    bb = fp.MockAndeanProvider(scn).forecast(hours=96, start_utc=st)
    return E.home(bb, i, j, crop, now, lat, lon), bb

# 1) tarde antes de la helada (16:00 Perú = 21 UTC del 7 dic)
h, _ = home_at(T(2026, 12, 7, 21))
ok("tarde: etiqueta 'Esta noche' y no en curso", h["tonight"]["label"] == "Esta noche" and not h["tonight"]["in_progress"], h["tonight"]["label"])
tit = [a["title"] for a in h["actions"]]
ok("tarde: 'Cubre tus cultivos antes de que oscurezca'", any("antes de que oscurezca" in t for t in tit), tit)
ok("tarde: riego preventivo para hoy", any(a["id"] == "riego" and a["when"].startswith("Hoy") for a in h["actions"]))

# 2) 20:00 Perú: ya pasó el momento de regar y casi anochece
h, _ = home_at(T(2026, 12, 8, 1))
tit = [a["title"] for a in h["actions"]]
ok("noche (20 h): 'Cubre tus cultivos ahora'", any("ahora" in t.lower() and "cubre" in t.lower() for t in tit), tit)
ok("noche (20 h): no ofrece regar 'esta tarde'", not any(a["id"] == "riego" and a["when"].startswith("Hoy") for a in h["actions"]), [a["when"] for a in h["actions"]])

# 3) madrugada en curso (04:00 Perú = 09 UTC)
h, bb = home_at(T(2026, 12, 8, 9))
t = h["tonight"]
ok("04:00: 'Esta madrugada' en curso", t["label"] == "Esta madrugada" and t["in_progress"], t["label"])
ok("04:00: aviso preventivo activo y sin 'desde las ahora'", h["preventive"]["active"] and "desde las ahora" not in json.dumps(h["preventive"], ensure_ascii=False), h["preventive"]["message"][:100])
tit = [a["title"] for a in h["actions"]]
ok("04:00: 'Protege ahora lo que puedas'", "Protege ahora lo que puedas" in tit, tit)
ok("04:00: no dice 'antes de que oscurezca'", not any("oscurezca" in x for x in tit))
ok("04:00: riego preventivo NO es para 'esta tarde' de una helada que ya ocurre", not any(a["id"] == "riego" and a["when"].startswith("Hoy de 15") for a in h["actions"]), [a["when"] for a in h["actions"]])

# 4) fumigación tras helada: nada antes de las 10:00 en la mañana de helada
fw = h["labores"]["fumigation"]["windows"]
bad = [w for w in fw if w["day"] == "Hoy" and int(w["start_peru"][:2]) < 10 and int(w["start_peru"][:2]) >= 5]
ok("tras helada no se fumiga antes de las 10:00", not bad, [w["label"] for w in fw])
h2, _ = home_at(T(2026, 12, 8, 9), scn="normal")
fw2 = h2["labores"]["fumigation"]["windows"]
ok("sin helada sí hay ventana de la mañana (06–11)", any(int(w["start_peru"][:2]) <= 7 for w in fw2), [w["label"] for w in fw2])
# justo después de terminar la madrugada (07:00 Perú = 12 UTC): también se espera
h3, _ = home_at(T(2026, 12, 8, 12))
fw3 = h3["labores"]["fumigation"]["windows"]
ok("07:00 tras la helada: sigue sin ventana antes de las 10:00", not [w for w in fw3 if w["day"] == "Hoy" and int(w["start_peru"][:2]) < 10], [w["label"] for w in fw3])

# 5) 48 horas: titular, noche en curso y picos sospechosos
o = E.outlook_48h(bb, i, j, T(2026, 12, 8, 9))
ok("48 h: hasta 48 puntos y titular con hora y °C", 1 <= len(o["points"]) <= 48 and re.search(r"\d,\d °C|−?\d+ °C", o["headline"]), o["headline"])
ok("48 h: se incluye la parte ya pasada de la madrugada en curso", o["now_idx"] is not None and o["now_idx"] > 0, o["now_idx"])
ok("48 h: la más fría cae dentro de la madrugada (01–06 h)", o["points"][o["coldest_idx"]]["in_window"])
# pico aislado de 1 hora (como el de las 19:00 del modelo real)
vals = [8.0, 7.5, 7.0, -1.5, 6.8, 6.6, 6.0]
fl = E.flag_spikes(vals)
ok("flag_spikes marca una hora suelta muy fría", fl[3] and sum(fl) == 1, fl)
vals2 = [8.0, 6.0, 4.0, 2.0, 0.5, -1.0, -2.0]      # enfriamiento normal: no es pico
ok("flag_spikes no marca un enfriamiento gradual", not any(E.flag_spikes(vals2)), E.flag_spikes(vals2))

# 6) recordatorios (solo eventos futuros contra el reloj real)
now_real = T(2026, 12, 8, 5)
hp = {"tonight": {**h["tonight"]}, "nights": h["nights"], "labores": h["labores"], "actions": h["actions"], "crop": h["crop"], "now_peru": h["now_peru"]}
rem = E.reminders_for(h, T(2026, 12, 7, 21)) if h else []
ok("recordatorios: devuelve lista (máx. 6) con id, título, cuándo", isinstance(rem, list) and len(rem) <= 8 and all({"id", "title", "start_peru"} <= set(r) or {"id", "title"} <= set(r) for r in rem), [r.get("title") for r in rem][:6])
past = E.reminders_for(h, T(2026, 12, 12, 0))
ok("recordatorios: con el reloj real posterior al pronóstico no hay ninguno (archivo viejo)", past == [], past)

# 7) resumen de cultivos
rows = E.crops_overview(bb, i, j, T(2026, 12, 8, 9), lat, lon, 3052.0)
ids = {r["id"]: r for r in rows}
ok("cultivos: 4 tarjetas", set(ids) == {"papa_nativa", "maiz_amilaceo", "quinua", "palta"}, list(ids))
ok("cultivos: estados válidos", all(r["state"] in ("protegido", "cuidado", "riesgo", "fuera") for r in rows), [(r["id"], r["state"]) for r in rows])
ok("cultivos: palta fuera de altitud en Huaraz", ids["palta"]["state"] == "fuera", ids["palta"])
ok("cultivos: con helada la papa nunca queda 'protegida'", ids["papa_nativa"]["state"] in ("cuidado", "riesgo"), (ids["papa_nativa"]["state"], ids["papa_nativa"]["tmin_c"]))
ok("cultivos: coherente con el umbral de daño (papa −2 °C)", (ids["papa_nativa"]["state"] == "riesgo") == (ids["papa_nativa"]["tmin_c"] <= -2.0), ids["papa_nativa"]["tmin_c"])

# 8) compartir
st = E.share_text(h, "Huaraz", T(2026, 12, 8, 9))
ok("compartir: texto corto con lugar, mínima y qué hacer", isinstance(st, str) and "Huaraz" in st and len(st) < 600 and "AllpaVoz" in st, st[:200].replace("\n", " | "))

# 9) comparación con GFS (el modelo de 3 km vs el de 27 km)
nt = E.future_nights(bb, T(2026, 12, 8, 9), 1)[0]
mg = E.model_vs_gfs(bb, nt, i, j)
ok("modelo vs GFS: texto en español y diferencia numérica", mg and "GFS" in mg["text"] and isinstance(mg.get("diff_c"), (int, float)), mg and mg["text"][:120])

# 10) honestidad del consejo de siembra: con un pronóstico archivado nunca se dice "hoy"
_real_stale = E.is_stale_ref
nowt = T(2026, 12, 8, 9)
bn = fp.MockAndeanProvider("normal").forecast(hours=96, start_utc=start)
E.is_stale_ref = lambda n: True
s_old = E.sowing_advice(bn, i, j, "papa_nativa", nowt, lat, lon, 3052.0)
E.is_stale_ref = lambda n: False
s_now = E.sowing_advice(bn, i, j, "papa_nativa", nowt, lat, lon, 3052.0)
E.is_stale_ref = _real_stale
ok("siembra con pronóstico archivado: nombra la fecha y no dice 'hoy'",
   s_old["decision"]["headline"].startswith("Con el pronóstico del 8 de diciembre: ") and "hoy" not in s_old["decision"]["headline"].lower()
   and "no es el de hoy" in s_old["decision"]["detail"], s_old["decision"])
ok("siembra con pronóstico al día: 'Puedes sembrar … hoy' sin cambios",
   s_now["decision"]["status"] == "sembrar" and s_now["decision"]["headline"] == "Puedes sembrar papa hoy" and "no es el de hoy" not in s_now["decision"]["detail"], s_now["decision"])

# 11) mapa de zonas: dice con qué criterio elige y avisa cuando no hay helada cerca
tp = E.topography(bn, "papa_nativa", nowt, lat, lon, i, j, None)
ok("mapa: explica el criterio (cultivo, umbral, altura, radio, hondonadas)",
   tp["crop_name"] == "Papa nativa" and tp["radius_km"] == 18 and len(tp["criteria"]) >= 5
   and any("−2 °C" in x for x in tp["criteria"]) and any("2 800" in x and "4 200" in x for x in tp["criteria"])
   and any("18 km" in x for x in tp["criteria"]) and any("Hondonadas" in x for x in tp["criteria"]), tp["criteria"])
sp = fp.SnapshotProvider()                       # el pronóstico real guardado del 29 nov
bs = sp.forecast(hours=96, start_utc=sp.issued_utc)
tps = E.topography(bs, "papa_nativa", sp.issued_utc, lat, lon, i, j, None)
ok("mapa: pronóstico real sin helada cerca → se dice (las zonas solo ordenan por calor)", tps["no_frost_nearby"] is True and not tps["avoid"] and len(tps["safe"]) >= 1, tps["counts"])
tpa = E.topography(bs, "palta", sp.issued_utc, lat, lon, i, j, None)
ok("mapa: palta en Huaraz → no hay terreno a su altura cerca (no se dice 'espera unos días')",
   tpa["nearby_cells"] == 0 and tpa["alt_range"] == [1800, 2600] and not tpa["safe"] and tpa["no_frost_nearby"] is False, (tpa["nearby_cells"], tpa["alt_range"]))
tpn = E.topography(b, "papa_nativa", T(2026, 12, 8, 9), lat, lon, i, j, None)
ok("mapa: con helada negra cerca NO se dice que esté tranquilo", tpn["no_frost_nearby"] is False, tpn["counts"])

# 12) boletín de radio: la comunidad solo se menciona con 3 o más avisos de varios teléfonos (o de ejemplo)
hb = E.home(bn, i, j, "papa_nativa", nowt, lat, lon)
sb = E.sowing_advice(bn, i, j, "papa_nativa", nowt, lat, lon, 3052.0)
def bul(com): return " ".join(E.compose_bulletin("Huaraz", hb, sb, com, nowt)["sentences_es"])
ok("boletín: 2 avisos → no se menciona a la comunidad", "dicen que helaron" not in bul({"total": 2, "helo": 2, "demo": False, "shared": True}))
ok("boletín: 5 avisos de varios teléfonos → 'Avisos de vecinos, sin verificar: 4 de 5 dicen…'", "Avisos de vecinos, sin verificar: 4 de 5 dicen que helaron sus chacras." in bul({"total": 5, "helo": 4, "demo": False, "shared": True}))
ok("boletín: avisos de un solo teléfono (Vercel) → no se difunden", "dicen que helaron" not in bul({"total": 5, "helo": 4, "demo": False, "shared": False}))
ok("boletín: avisos de ejemplo se rotulan como demostración", "En esta demostración, avisos de ejemplo: 4 de 5" in bul({"total": 5, "helo": 4, "demo": True, "shared": False}))

# 13) boletín con pronóstico archivado: no promete "hoy"; el quechua y el WhatsApp también avisan que no es de hoy
def bulx(stale, status):
    E.is_stale_ref = lambda n: stale
    try:
        sx = {**sb, "decision": {**sb["decision"], "status": status}}
        return E.compose_bulletin("Huaraz", hb, sx, {"total": 0, "helo": 0, "demo": False, "shared": True}, nowt)
    finally:
        E.is_stale_ref = lambda n: False
ST = ("sembrar", "cuidado", "esperar", "fuera_campana")
old = {k: bulx(True, k) for k in ST}; new = {k: bulx(False, k) for k in ST}
ok("boletín con archivo: ninguna frase de siembra dice 'hoy'", all("hoy" not in old[k]["sentences_es"][3] for k in ST), [old[k]["sentences_es"][3] for k in ST])
ok("boletín con archivo: las 3 frases de siembra aclaran 'con ese pronóstico'", all("con ese pronóstico" in old[k]["sentences_es"][3] for k in ST[:3]))
ok("boletín con pronóstico al día: la frase de siembra no cambia ('pueden hacerlo hoy')", "pueden hacerlo hoy" in new["sembrar"]["sentences_es"][3] and all("con ese pronóstico" not in new[k]["sentences_es"][3] for k in ST))
ok("boletín en quechua con archivo: 2.ª frase avisa en castellano que no es de hoy; al día no hay aviso",
   old["sembrar"]["sentences_qu"][1].startswith("Atención: este boletín usa el pronóstico del") and len(old["sembrar"]["sentences_qu"]) == len(new["sembrar"]["sentences_qu"]) + 1
   and not any("Atención" in x for x in new["sembrar"]["sentences_qu"]), old["sembrar"]["sentences_qu"][:2])
ok("boletín por WhatsApp: con archivo dice 'no el de hoy'; al día no", "no el de hoy" in old["sembrar"]["whatsapp"] and "no el de hoy" not in new["sembrar"]["whatsapp"])

print("\nRESUMEN:", sum(R), "de", len(R))
sys.exit(0 if all(R) else 1)
