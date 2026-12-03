# -*- coding: utf-8 -*-
"""
ATENEA · interfaz gráfica local para el Demo Day.

Usa el mismo motor que demo_atenea.py (modelo, RAG, agente, validador) y lo muestra en el navegador:
chat, grafo de acción en vivo, evidencia recuperada, herramienta y veredicto del validador.

Uso:  python app_atenea.py        → abre http://127.0.0.1:8765
Solo escucha en 127.0.0.1 (no queda expuesto en la red). Sin dependencias adicionales.
"""
import json, sys, threading, time, uuid, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import demo_atenea as A   # carga índice y modelos (≈10–20 s)

PUERTO = 8765
HTML = Path(__file__).with_name("interfaz_atenea.html")
TRABAJOS, CANDADO = {}, threading.Lock()   # un solo modelo en CPU: una consulta a la vez

def info():
    return dict(modelo=A.LLM_ID, embeddings=A.EMB_ID, fragmentos=len(A.CHUNKS), documentos=len(A.DOCS),
                cuarentena=sum(d.startswith("cuarentena") for d in A.DECISION),
                historicos=A.DECISION.count("histórico marcado"), umbral=A.UMBRAL, k=A.K, carga_s=round(A.T_CARGA, 1),
                docs=[dict(id=d["id"], titulo=d["titulo"], estado=d["estado"], tema=d["tema"]) for d in A.DOCS],
                escenarios=[dict(titulo=t, consultas=q) for t, q in A.ESCENARIOS])

def trabajar(jid, consulta):
    job = TRABAJOS[jid]
    with CANDADO:
        job["inicio"] = time.perf_counter()
        try:
            A.ACTUAL[0] = None
            job["estado"] = "corriendo"
            resp = A.atenea(consulta)
            job.update(respuesta=resp, traza=A.ACTUAL[0], estado="listo")
        except Exception as e:   # se muestra en la interfaz, no se oculta
            job.update(estado="error", error=f"{type(e).__name__}: {e}")
        finally:
            job["fin"] = time.perf_counter()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            b = HTML.read_bytes()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        elif u.path == "/api/info":
            self._json(info())
        elif u.path == "/api/estado":
            jid = parse_qs(u.query).get("id", [""])[0]
            job = TRABAJOS.get(jid)
            if not job: return self._json({"error": "trabajo desconocido"}, 404)
            tr = job.get("traza")
            if tr is None and A.ACTUAL[0] is not None and A.ACTUAL[0].consulta == job["consulta"] and job["estado"] != "en cola":
                tr = job["traza"] = A.ACTUAL[0]
            ini = job.get("inicio")
            self._json(dict(estado=job["estado"], error=job.get("error"), respuesta=job.get("respuesta"),
                            pasos=list(tr.pasos) if tr else [], datos=dict(tr.datos) if tr else {},
                            segundos=round((job.get("fin") or time.perf_counter()) - ini, 1) if ini else 0))
        else:
            self.send_error(404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/consulta": return self.send_error(404)
        n = int(self.headers.get("Content-Length") or 0)
        consulta = (json.loads(self.rfile.read(n) or b"{}").get("q") or "").strip()[:500]
        if not consulta: return self._json({"error": "consulta vacía"}, 400)
        jid = uuid.uuid4().hex[:10]
        TRABAJOS[jid] = dict(consulta=consulta, estado="en cola")
        threading.Thread(target=trabajar, args=(jid, consulta), daemon=True).start()
        self._json({"id": jid})

if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PUERTO), H)
    url = f"http://127.0.0.1:{PUERTO}"
    print(f"\nATENEA lista en {url}  (Ctrl+C para cerrar)", flush=True)
    if "--no-abrir" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
