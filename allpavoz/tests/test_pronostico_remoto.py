# Actualización remota del pronóstico contra un servidor local que imita a GitHub (bueno, viejo, dañado, 404, sin red, TTL).
# Uso: python tests/test_pronostico_remoto.py   (necesita httpx2: python -m pip install httpx2 (si el error pide otro nombre, instala ese); con fastapi 0.110 usar httpx<0.28)
# Termina con 'RESUMEN: N de N' y código de salida 0 si todo pasa.
# Prueba de la actualización remota con un servidor HTTP local que hace de "GitHub raw".
import json, os, sys, threading, time, http.server, socketserver, importlib, copy
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]      # carpeta allpavoz/
sys.path.insert(0, str(ROOT / "app" / "backend"))
os.environ["ALLPAVOZ_PROVIDER"] = "auto"
SNAP = json.load(open(str(ROOT / "app" / "backend" / "data" / "snapshot.json")))

from datetime import datetime, timedelta
def variant(**kw):
    """Copia del snapshot con 'computed_at' coherente: las 48 h empiezan en la hora de emisión (hora UTC redondeada)."""
    d = copy.deepcopy(SNAP)
    for k, v in kw.items(): d["meta"][k] = v
    ca = d["meta"]["computed_at"]
    st = datetime.strptime(ca[:16], "%Y-%m-%d %H:%M") + timedelta(hours=5)
    st = st.replace(minute=0)
    d["times_utc"] = [(st + timedelta(hours=k)).strftime("%Y%m%d%H") for k in range(48)]
    return d
FILES = {}
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = FILES.get(self.path)
        if body is None: self.send_response(404); self.end_headers(); return
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
socketserver.ThreadingTCPServer.allow_reuse_address = True
srv = socketserver.ThreadingTCPServer(("127.0.0.1", 8811), H); srv.daemon_threads = True
threading.Thread(target=srv.serve_forever, daemon=True).start()
B = "http://127.0.0.1:8811"
R = []
def ok(n, c, e=""): R.append(("OK  " if c else "FALLA", n, e)); print(R[-1][0], n, e, flush=True)

def fresh(urls, ttl="0.5"):
    os.environ["ALLPAVOZ_SNAPSHOT_URL"] = urls; os.environ["ALLPAVOZ_SNAPSHOT_TTL"] = ttl; os.environ["ALLPAVOZ_SNAPSHOT_TIMEOUT"] = "1.5"
    for m in [m for m in sys.modules if m.startswith("services")]: del sys.modules[m]
    from services import forecast_provider as fp
    fp._PROVIDER = None
    return fp

# 1) sin URL: usa el incluido
fp = fresh("off")
p = fp.get_provider(); ok("sin URL: archivo incluido", p.origin == "incluido en la app", p.origin)
ok("sin URL: remote_urls vacío", fp.remote_urls() == [])

# 2) remoto MÁS NUEVO y válido: lo usa
FILES["/new.json"] = json.dumps(variant(computed_at="2026-12-08 05:10 Lima", model="v5_v3_kaggle_0.51879")).encode()
fp = fresh(B + "/new.json"); p = fp.get_provider()
ok("remoto más nuevo: se usa", p.origin.startswith("remoto") and (p.issued_utc.year == 2026 and p.issued_utc.month == 12 and p.issued_utc.day == 8), p.origin + " | " + fp.remote_status()["status"])
h = p.health(); ok("health muestra origen remoto y detalle", h["origin"].startswith("remoto") and "repositorio del equipo" in h["detail"], h["issued_peru"])
ok("tras 8-dic 05:10 el archivo caduca (stale) o cubre según reloj", isinstance(h["stale"], bool))

# 3) remoto MÁS VIEJO que el incluido: lo ignora
FILES["/old.json"] = json.dumps(variant(computed_at="2026-11-01 05:10 Lima")).encode()
fp = fresh(B + "/old.json"); p = fp.get_provider(); ok("remoto más viejo: se ignora", p.origin == "incluido en la app", fp.remote_status()["status"])

# 4) archivo dañado (JSON roto) y archivo con valores imposibles
FILES["/bad.json"] = b"{ esto no es json"
fp = fresh(B + "/bad.json"); p = fp.get_provider(); ok("JSON roto: se ignora", p.origin == "incluido en la app", fp.remote_status()["status"])
d = variant(computed_at="2026-12-08 06:00 Lima"); d["ia_tc10"][100] = 9999
FILES["/crazy.json"] = json.dumps(d).encode()
fp = fresh(B + "/crazy.json"); p = fp.get_provider(); ok("valores imposibles (999 °C): se ignora", p.origin == "incluido en la app", fp.remote_status()["status"])
d = variant(computed_at="2026-12-08 06:00 Lima"); d["shape"] = [48, 70, 34]
FILES["/shape.json"] = json.dumps(d).encode()
fp = fresh(B + "/shape.json"); p = fp.get_provider(); ok("rejilla distinta: se ignora", p.origin == "incluido en la app", fp.remote_status()["status"])

# 5) 404 y servidor caído
fp = fresh(B + "/no-existe.json"); p = fp.get_provider(); ok("404: se ignora", p.origin == "incluido en la app", fp.remote_status()["status"])
t0 = time.time(); fp = fresh("http://127.0.0.1:9/nada.json"); p = fp.get_provider(); dt = time.time() - t0
ok("servidor caído: sigue con el incluido sin colgarse", p.origin == "incluido en la app" and dt < 4, f"{dt:.2f}s · " + fp.remote_status()["status"])

# 6) varias URLs: elige la más nueva válida
FILES["/mid.json"] = json.dumps(variant(computed_at="2026-12-07 20:00 Lima")).encode()
FILES["/newest.json"] = json.dumps(variant(computed_at="2026-12-08 07:30 Lima")).encode()
fp = fresh(",".join([B + "/mid.json", B + "/bad.json", B + "/newest.json", B + "/no-existe.json"])); p = fp.get_provider()
ok("varias URLs: gana la más nueva válida", "newest" in p.origin, p.origin)

# 7) TTL: se vuelve a consultar y toma una versión aún más nueva; si luego falla, conserva la última buena
FILES["/live.json"] = json.dumps(variant(computed_at="2026-12-08 06:00 Lima")).encode()
fp = fresh(B + "/live.json", ttl="0.4"); p1 = fp.get_provider()
FILES["/live.json"] = json.dumps(variant(computed_at="2026-12-08 09:00 Lima")).encode(); time.sleep(0.6); p2 = fp.get_provider()
ok("TTL: toma la versión nueva sin reiniciar", p2.issued_utc > p1.issued_utc, str(p2.issued_utc))
del FILES["/live.json"]; time.sleep(0.6); p3 = fp.get_provider()
ok("si luego falla, conserva la última buena", p3.issued_utc == p2.issued_utc, fp.remote_status()["status"])

# 8) dentro del TTL no vuelve a consultar
fp = fresh(B + "/new.json", ttl="60"); fp.get_provider(); n0 = fp._Remote.checked
fp.get_provider(); ok("dentro del TTL no consulta de nuevo", fp._Remote.checked == n0)

# 9) la app completa con el remoto: /api/home responde y el origen llega a /api/health
os.environ["ALLPAVOZ_SNAPSHOT_URL"] = B + "/new.json"; os.environ["ALLPAVOZ_SNAPSHOT_TTL"] = "600"
for m in [m for m in sys.modules if m.startswith("services") or m in ("main", "schemas")]: del sys.modules[m]
import main
from fastapi.testclient import TestClient
c = TestClient(main.app)
j = c.get("/api/home?district=huaraz").json(); ok("API con remoto: /api/home 200 y fuente real", j["source"]["kind"] == "precalculado", j["source"]["issued_peru"])
hh = c.get("/api/health").json(); ok("API: /api/health informa origen", str(hh["provider"].get("origin", "")).startswith("remoto"), str(hh["provider"].get("origin")))
print("\nRESUMEN:", sum(1 for r in R if r[0].startswith("OK")), "de", len(R))
sys.exit(0 if all(r[0].startswith("OK") for r in R) else 1)
