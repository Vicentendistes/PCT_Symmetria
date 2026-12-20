"""Vigilante local del orquestador Colab. Uso: python poller.py [max_minutos]
Cada POLL s lee /content/orq_state.json; baja cada corrida terminada (con SHA256 verificado) a
logs/paper_colab/<exp>/seed_<n>/; respalda last.ckpt de las activas cada hora. Cuando todo terminó y está
bajado, crea /content/DOWNLOADED y borra el runtime. Sale con una línea 'EVENT ...' para que el agente reaccione.
"""
import hashlib, json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, r"C:\Users\vicho\.colab-mcp")
import colab_mcp_proxy as mcp

RT = "runtimes/orq-a100"
SESSION = RT + "/sessions/poller"
DEST = Path(r"C:\Users\vicho\Escritorio\Tesis II\symmetry-detection-pct\logs\paper_colab")
LOCAL_STATE = Path(__file__).with_name("poller_state.json")
POLL, BACKUP = int(sys.argv[2]) if len(sys.argv) > 2 else 600, 3600
MAX_MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 110
T0 = time.time()
_id = 0
ls = json.loads(LOCAL_STATE.read_text()) if LOCAL_STATE.exists() else {"downloaded": [], "last_backup": 0}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def call(tool, args):
    global _id
    _id += 1
    rep = mcp.post({"jsonrpc": "2.0", "id": _id, "method": "tools/call", "params": {"name": tool, "arguments": args}})
    res = rep[-1].get("result", {})
    if res.get("isError"):
        raise RuntimeError(json.dumps(res)[:400])
    return json.loads(res["content"][0]["text"]) if res.get("content") else {}


def rexec(code):
    r = call("execute_code", {"session": SESSION, "code": code})
    return r.get("stdout", "")


mcp.post({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
    "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "poller", "version": "1"}}})

STATUS = r'''
import json, os, subprocess
p = "/content/orq_state.json"
st = json.load(open(p)) if os.path.exists(p) else {"phase": "setup"}
tail = subprocess.run("tail -c 600 /content/setup.log", shell=True, capture_output=True, text=True).stdout
alive = subprocess.run("pgrep -f extra/orq.py", shell=True, capture_output=True).returncode == 0
setup_alive = subprocess.run("pgrep -f extra/setup.sh", shell=True, capture_output=True).returncode == 0
print("@@" + json.dumps({"st": st, "setup_tail": tail, "orq_alive": alive, "setup_alive": setup_alive}))
'''

FILES = ["checkpoints/best.ckpt", "checkpoints_snapshot/last.ckpt", "metrics.csv", "status.json",
         "run_meta.json", "config_resolved.yaml", "colab.log"]


def sha_remote(run_dir):
    code = ("import hashlib, json, os\nout={}\n"
            f"for rel in {FILES!r}:\n"
            f"    p=os.path.join({run_dir!r}, rel)\n"
            "    if os.path.exists(p):\n"
            "        h=hashlib.sha256()\n"
            "        with open(p,'rb') as f:\n"
            "            for b in iter(lambda: f.read(1<<20), b''): h.update(b)\n"
            "        out[rel]=h.hexdigest()\n"
            "print('@@'+json.dumps(out))")
    return json.loads(rexec(code).split("@@")[-1])


def fetch(info, remote_path):
    req = urllib.request.Request(f"{info['url']}/files/{remote_path.lstrip('/')}",
                                 headers={"X-Colab-Runtime-Proxy-Token": info["token"]})
    return urllib.request.urlopen(req, timeout=600).read()


def download(j, final):
    info = call("get_runtime", {"name": RT})["connectionInfo"]
    dst = DEST / j["exp"] / f"seed_{j['seed']}"
    sums = sha_remote(j["run_dir"]) if final else {}
    files = FILES if final else ["checkpoints_snapshot/last.ckpt", "metrics.csv", "status.json"]
    lines = []
    for rel in files:
        try:
            data = fetch(info, f"{j['run_dir']}/{rel}")
        except Exception as e:
            log("  no bajó", rel, str(e)[:100]); continue
        h = hashlib.sha256(data).hexdigest()
        if final and sums.get(rel) != h:
            raise RuntimeError(f"SHA distinto en {rel}")
        out = dst / rel.replace("checkpoints_snapshot/", "checkpoints/")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part"); tmp.write_bytes(data); tmp.replace(out)
        lines.append(f"{h}  {out.relative_to(dst).as_posix()}")
    if final:
        (dst / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return dst


errors = 0
while True:
    try:
        raw = rexec(STATUS)
        S = json.loads(raw.split("@@")[-1])
        errors = 0
    except Exception as e:
        errors += 1
        msg = str(e)
        log("error:", msg[:200])
        if "NOT_FOUND" in msg or "not found" in msg.lower() or errors >= 6:
            print("EVENT runtime_gone_or_unreachable", flush=True); break
        time.sleep(60); continue
    st = S["st"]
    phase = st.get("phase")
    jobs = st.get("jobs", [])
    log(f"phase={phase} el={st.get('elapsed_h')}h estCU={st.get('est_cu')} smoke={st.get('smoke')}")
    for j in jobs:
        if j["state"] != "pending":
            log(f"  {j['exp']} s{j['seed']}: {j['state']} ep={j.get('epoch')} sec={j.get('epoch_sec')} best={j.get('best_val_loss')}")
    if phase == "setup" and not S["setup_alive"] and not S["orq_alive"]:
        log("setup tail:", S["setup_tail"][-400:])
        print("EVENT setup_failed", flush=True); break
    new_done = []
    for j in jobs:
        key = f"{j['exp']}/seed_{j['seed']}"
        if j["state"] in ("done", "failed", "interrupted") and key not in ls["downloaded"]:
            try:
                d = download(j, final=True)
                ls["downloaded"].append(key); new_done.append(f"{key}:{j['state']}")
                log("  bajado+SHA OK ->", d)
            except Exception as e:
                log("  descarga falló", key, str(e)[:200])
    if time.time() - ls["last_backup"] > BACKUP:
        for j in jobs:
            if j["state"] == "running":
                try:
                    download(j, final=False)
                except Exception as e:
                    log("  respaldo falló", j["exp"], str(e)[:120])
        ls["last_backup"] = time.time()
    LOCAL_STATE.write_text(json.dumps(ls))
    finals = [j for j in jobs if j["state"] in ("done", "failed", "interrupted")]
    if phase in ("all_done", "unassign") and all(f"{j['exp']}/seed_{j['seed']}" in ls["downloaded"] for j in finals):
        try:
            rexec("open('/content/DOWNLOADED','w').write('ok')")
        except Exception:
            pass
        try:
            call("delete_runtime", {"name": RT}); log("runtime borrado")
        except Exception as e:
            log("delete_runtime falló:", str(e)[:200])
        print("EVENT all_done_runtime_deleted", flush=True); break
    if new_done:
        print("EVENT job_done " + " ".join(new_done), flush=True); break
    if (time.time() - T0) / 60 > MAX_MIN:
        print("EVENT checkpoint_timer", flush=True); break
    time.sleep(POLL)
