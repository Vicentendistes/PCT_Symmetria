"""Orquestador desatendido para un runtime Colab (A100), lanzado por el agente vía MCP.

Corre desacoplado (setsid). Estado en /content/orq_state.json. Dos ranuras en paralelo en la misma GPU.
- Smoke de 2 épocas de PCT-MHA L6 global: decide si va (costo solo-GPU proyectado <= MAX_CU_L6).
- Cada job parte solo si cabe en el tope de horas (estimación con s/época medido).
- Tope global CAP_H: SIGINT a todo (fix a41dec7 deja last.ckpt) y luego SIGKILL si no sale.
- Copia last.ckpt a checkpoints_snapshot/ cada minuto (run_experiment lo borra al terminar con --skip-hub-sync).
- Al final espera /content/DOWNLOADED (lo crea el poller local tras bajar todo) hasta GRACE_MIN y se apaga (unassign).
"""
import json, os, shutil, signal, subprocess, time
from pathlib import Path

REPO = Path("/content/symmetry-detection-pct")
PY = "/content/venv/bin/python"
DATA = "/content/data/Symmetria-Hard-100k-preproc"
RUNS = Path("/content/runs")
LOGS = Path("/content/logs")
STATE = Path("/content/orq_state.json")
FLAG = Path("/content/DOWNLOADED")
CAP_H = float(os.environ.get("ORQ_CAP_H", "11.5"))
RATE_CU_H = 10.0          # A100 medido 2026-12-18 (~33-35 CU en 3.43 h)
MAX_CU_L6 = 75.0
GRACE_MIN = 45
PN_PAIRED_SEC = 70.0      # pointnet 200 ep en paralelo x2 (medido)

PNG = "configs/paper/core/pointnet_global_fair.yaml"
PND = "configs/paper/core/pointnet_dense.yaml"
L6G = "configs/paper/ablations/pct_mha_l6_global_head.yaml"
PNDW = "configs/paper/ablations/pointnet_dense_weighted_pool.yaml"
PNGW = "configs/paper/ablations/pointnet_global_weighted_pool.yaml"


def lr_cfg(lr):
    dst = REPO / f"configs/paper/ablations/_colab_png_lr{lr}.yaml"
    txt = (REPO / PNG).read_text().replace("learning_rate: 0.0003", f"learning_rate: {lr}")
    assert f"learning_rate: {lr}" in txt
    dst.write_text(txt)
    return str(dst.relative_to(REPO))


T0 = time.time()
st = {"t0": T0, "cap_h": CAP_H, "phase": "smoke", "smoke": None, "jobs": [], "events": []}


def save():
    st["elapsed_h"] = round((time.time() - T0) / 3600, 3)
    st["est_cu"] = round(st["elapsed_h"] * RATE_CU_H, 1)
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(st, indent=1)); tmp.replace(STATE)


def ev(msg):
    st["events"].append(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {msg}"); save()


def status(run_dir):
    try:
        return json.loads((Path(run_dir) / "status.json").read_text())
    except Exception:
        return {}


def launch(j):
    run_dir = RUNS / j["exp"] / f"seed_{j['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{j['exp']}_seed{j['seed']}.log"; log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "scripts/run_experiment.py", "--exp-id", j["exp"], "--seed", str(j["seed"]), "--config", j["cfg"],
           "--dataset", DATA, "--run-dir", str(run_dir), "--cache-dir", "/content/paper_cache",
           "--skip-preflight", "--skip-hub-sync", "--skip-eval", "--resume", "auto", "--launched-by", "agent",
           "--gpu", "0", "--min-free-gb", "5", "--backup-interval-min", "0", "--max-epochs", str(j["epochs"])]
    f = open(log, "ab")
    p = subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    j.update(state="running", pid=p.pid, run_dir=str(run_dir), log=str(log), started=time.time())
    return p


def snapshot(j):
    src = Path(j["run_dir"]) / "checkpoints" / "last.ckpt"
    try:
        m = src.stat().st_mtime
        if m > j.get("snap_mtime", 0):
            dst = Path(j["run_dir"]) / "checkpoints_snapshot"; dst.mkdir(exist_ok=True)
            shutil.copy2(src, dst / "last.ckpt.tmp"); os.replace(dst / "last.ckpt.tmp", dst / "last.ckpt")
            j["snap_mtime"] = m
    except FileNotFoundError:
        pass


def stop(procs):
    for p in procs.values():
        if p.poll() is None:
            try: os.kill(p.pid, signal.SIGINT)
            except ProcessLookupError: pass
    t = time.time()
    while time.time() - t < 300 and any(p.poll() is None for p in procs.values()):
        time.sleep(5)
    for p in procs.values():
        if p.poll() is None:
            p.kill(); p.wait()


class PidProc:
    """Proceso adoptado (huérfano de un orq anterior): vivo si /proc/<pid> existe y no es zombie."""
    def __init__(self, pid, run_dir):
        self.pid, self.run_dir, self.returncode = pid, run_dir, None
    def poll(self):
        try:
            if open(f"/proc/{self.pid}/stat").read().split()[2] != "Z":
                return None
        except FileNotFoundError:
            pass
        if self.returncode is None:
            self.returncode = 0 if status(self.run_dir).get("state") == "finished" else 1
        return self.returncode
    def kill(self):
        try: os.kill(self.pid, signal.SIGKILL)
        except ProcessLookupError: pass
    def wait(self):
        while self.poll() is None: time.sleep(2)


PRIO = {("T2_pct_mha_l6_global_head_hard100k", 13), ("T1_pointnet_global_fair_hard100k", 17),
        ("T1_pointnet_global_fair_hard100k", 29), ("pointnet_dense", 13)}
procs = {}
if os.environ.get("ORQ_RESUME"):
    st = json.loads(STATE.read_text()); T0 = st["t0"]; jobs = st["jobs"]
    for i, j in enumerate(jobs):
        if j["state"] == "running":
            procs[i] = PidProc(j["pid"], j["run_dir"])
    ev(f"orq reanudado; adopta {len(procs)} procesos")
elif os.environ.get("ORQ_JOB"):
    # Un solo trabajo, sin smoke: ORQ_JOB="exp,seed,config" (p. ej. PND-weighted o PNG-weighted del 2026-12-20).
    _exp, _seed, _cfg = os.environ["ORQ_JOB"].split(",")
    PRIO = {(_exp, int(_seed))}
    jobs = [{"exp": _exp, "seed": int(_seed), "cfg": _cfg, "epochs": 200, "kind": "pn", "state": "pending"}]
    st["jobs"] = jobs; st["phase"] = "train"; save()
else:
    # ---------------- smoke L6 global ----------------
    for _lr in (1e-4, 1e-3, 3e-4):
        lr_cfg(_lr)
    smoke = {"exp": "_smoke_l6g", "seed": 13, "cfg": L6G, "epochs": 2}
    p = launch(smoke); ev("smoke L6G lanzado")
    p.wait()
    s = status(smoke["run_dir"])
    sec = s.get("epoch_sec")
    go = bool(sec) and p.returncode == 0 and sec * 200 / 3600 * RATE_CU_H <= MAX_CU_L6
    st["smoke"] = {"rc": p.returncode, "epoch_sec": sec, "proj_cu_alone": round(sec * 200 / 3600 * RATE_CU_H, 1) if sec else None,
                   "go": go, "peak_vram_gb": s.get("peak_vram_gb")}
    shutil.rmtree(RUNS / "_smoke_l6g", ignore_errors=True)
    ev(f"smoke L6G: {st['smoke']}")

    jobs = []
    if go:
        jobs.append({"exp": "T2_pct_mha_l6_global_head_hard100k", "seed": 13, "cfg": L6G, "epochs": 200, "kind": "l6",
                     "est_sec": sec * 1.35})
    jobs += [
        {"exp": "T1_pointnet_global_fair_hard100k", "seed": 17, "cfg": PNG, "epochs": 200, "kind": "pn"},
        {"exp": "T1_pointnet_global_fair_hard100k", "seed": 29, "cfg": PNG, "epochs": 200, "kind": "pn"},
        {"exp": "pointnet_dense", "seed": 13, "cfg": PND, "epochs": 200, "kind": "pn"},
        {"exp": "T2_pointnet_dense_weighted_pool_hard100k", "seed": 13, "cfg": PNDW, "epochs": 200, "kind": "pn"},
        {"exp": "T1_3_png_lr_sweep_lr1e-4_ep40", "seed": 13, "cfg": "configs/paper/ablations/_colab_png_lr0.0001.yaml", "epochs": 40, "kind": "pn"},
        {"exp": "T1_3_png_lr_sweep_lr1e-3_ep40", "seed": 13, "cfg": "configs/paper/ablations/_colab_png_lr0.001.yaml", "epochs": 40, "kind": "pn"},
        {"exp": "T1_3_png_lr_sweep_lr3e-4_ep40", "seed": 13, "cfg": "configs/paper/ablations/_colab_png_lr0.0003.yaml", "epochs": 40, "kind": "pn"},
    ]
    for j in jobs:
        j["state"] = "pending"
    st["jobs"] = jobs; st["phase"] = "train"; save()

pn_sec = PN_PAIRED_SEC
while True:
    el_h = (time.time() - T0) / 3600
    # cosecha
    for i, p in list(procs.items()):
        j = jobs[i]; snapshot(j)
        s = status(j["run_dir"]); j["epoch"] = s.get("epoch"); j["best_val_loss"] = s.get("best_val_loss")
        j["epoch_sec"] = s.get("epoch_sec")
        if j["kind"] == "pn" and s.get("epoch_sec") and (s.get("epoch") or 0) >= 2:
            pn_sec = max(pn_sec * 0.5 + s["epoch_sec"] * 0.5, 30.0)
        if p.poll() is not None:
            j["rc"] = p.returncode; j["ended"] = time.time(); j["state_run"] = s.get("state")
            j["state"] = "done" if p.returncode == 0 and s.get("state") == "finished" else "failed"
            try: shutil.copy2(j["log"], Path(j["run_dir"]) / "colab.log")
            except OSError: pass
            del procs[i]; ev(f"{j['exp']} s{j['seed']} -> {j['state']} rc={p.returncode} ep={s.get('epoch')} best={s.get('best_val_loss')}")
    if el_h >= CAP_H:
        ev("TOPE de horas: SIGINT a activos")
        stop(procs)
        for i in list(procs):
            j = jobs[i]; j["state"] = "interrupted"; j["state_run"] = status(j["run_dir"]).get("state")
            shutil.copy2(j["log"], Path(j["run_dir"]) / "colab.log")
        procs.clear()
        for j in jobs:
            if j["state"] == "pending": j["state"] = "skipped_cap"
        break
    # lanza
    while len(procs) < 2:
        nxt = None
        for i, j in enumerate(jobs):
            if j["state"] != "pending":
                continue
            est_h = j["epochs"] * (j.get("est_sec") or pn_sec) / 3600
            if (j["exp"], j["seed"]) in PRIO or el_h + est_h <= CAP_H:
                nxt = i; break
            j["state"] = "skipped_budget"; ev(f"{j['exp']} s{j['seed']} no cabe ({est_h:.1f} h)")
        if nxt is None:
            break
        procs[nxt] = launch(jobs[nxt]); ev(f"lanza {jobs[nxt]['exp']} s{jobs[nxt]['seed']}")
    save()
    if not procs:
        break
    time.sleep(60)

st["phase"] = "all_done"; ev("cola terminada; espero DOWNLOADED")
t = time.time()
while time.time() - t < GRACE_MIN * 60 and not FLAG.exists():
    time.sleep(30)
st["phase"] = "unassign"; ev(f"apagando (flag={FLAG.exists()})")
try:
    from google.colab import runtime
    runtime.unassign()
except Exception as e:
    ev(f"unassign falló: {type(e).__name__}: {e}")
