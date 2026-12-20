"""Sube un árbol local a /content/<remote> del runtime vía la API de contenidos. Uso: colab_put.py local_dir remote_dir (URL y TOKEN por env)."""
import base64, json, os, sys, urllib.request
from pathlib import Path
URL, TOK = os.environ["COLAB_URL"].rstrip("/"), os.environ["COLAB_TOKEN"]
def put(path, body):
    req = urllib.request.Request(f"{URL}/api/contents/{path}", data=json.dumps(body).encode(), method="PUT",
                                 headers={"X-Colab-Runtime-Proxy-Token": TOK, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.status
local, remote = Path(sys.argv[1]), sys.argv[2].strip("/")
parts = remote.split("/")
for i in range(1, len(parts) + 1):
    try: put("/".join(parts[:i]), {"type": "directory"})
    except Exception: pass
for p in sorted(local.rglob("*")):
    rel = f"{remote}/{p.relative_to(local).as_posix()}"
    if p.is_dir():
        put(rel, {"type": "directory"})
    else:
        print(rel, p.stat().st_size, put(rel, {"type": "file", "format": "base64", "content": base64.b64encode(p.read_bytes()).decode()}))
