# ==== Celda 6B · Cola automática + avisos Telegram + apagado de la GPU ====
# Requiere celdas 1-4 ya ejecutadas. Se le puede dar Play mientras la celda 6 corre: queda en espera y parte sola después.
import json, shutil, subprocess, time, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ---- Parámetros --------------------------------------------------------------------------------------------------
HARD = DATA / "Symmetria-Hard-100k-preproc"
COLA = [  # (exp_id, seed, config, dataset, checkpoint inicial o None). Mismos nombres que la cola del bot.
    # YA ENTRENADOS (2026-12-18, ~33 CU, 200 épocas) -> NO relanzar: Drive aún marca época 20 (desactualizado) y
    # reentrenar desde ahí quemaría ~33 CU de nuevo. Checkpoints finales en el PC local:
    #   logs/paper_colab/pointnet_dense/seed_17/checkpoints/best.ckpt  (val_loss 0.01880, ep 191)
    #   logs/paper_colab/pointnet_dense/seed_29/checkpoints/best.ckpt  (val_loss 0.01887, ep 199)
    # Para reactivarlos: subir logs/paper_colab/pointnet_dense/ a Drive y recién entonces descomentar.
    # ("pointnet_dense", 17, "configs/paper/core/pointnet_dense.yaml", HARD, None),
    # ("pointnet_dense", 29, "configs/paper/core/pointnet_dense.yaml", HARD, None),
    # YA ENTRENADOS (2026-12-20, cola MCP `orq-a100`, ~97 CU) -> NO relanzar; no están en Drive (solo en el PC,
    # logs/paper_colab/<exp>/seed_<n>/ con SHA256SUMS). Detalle en paper_hub/08_colab.md:
    #   T1_pointnet_global_fair_hard100k s17, s29 · pointnet_dense s13 · T2_pct_mha_l6_global_head_hard100k s13
    #   T1_3_png_lr_sweep_lr{1e-4,1e-3,3e-4}_ep40 s13
    # PENDIENTE para la próxima sesión (~16 CU):
    # ("T2_pointnet_dense_weighted_pool_hard100k", 13, "configs/paper/ablations/pointnet_dense_weighted_pool.yaml", HARD, None),
]
if not COLA:
    raise SystemExit("Cola vacía: pointnet_dense s17/s29 ya están entrenados (ver comentario). Agrega jobs nuevos a COLA para usar esta celda.")
EN_PARALELO = 2      # entrenamientos simultáneos en la misma GPU (1 = uno después del otro)
MAX_HORAS = 4.5      # tope total: al llegar, frena (retomable desde last.ckpt) y apaga. En A100 son ~43 CU como máximo
# Medido 2026-12-18 (pointnet_dense): A100 x2 en paralelo = 69.5 s/época c/u; T4 sola = 283 s/época (en T4 usar EN_PARALELO = 1)
APAGAR_AL_FINAL = True
POLL_SEG = 30
AVANCE_CADA_SEG = 600  # cada cuánto se edita (sin sonar) el mensaje de avance en Telegram
# ------------------------------------------------------------------------------------------------------------------


def _secreto(nombre):
    try:
        from google.colab import userdata
        return userdata.get(nombre)
    except Exception as e:
        print(f"⚠️ Sin secreto {nombre} ({type(e).__name__}): sigo sin avisos de Telegram")
        return None


TG_TOKEN = _secreto("TELEGRAM_BOT_TOKEN")
TG_CHAT = _secreto("TELEGRAM_CHAT_ID") if TG_TOKEN else None


def telegram(texto, editar=None):
    """Envía (o edita) un mensaje. Nunca lanza: un problema de red no puede detener la cola."""
    if editar is None:
        print(texto, flush=True)
    if not (TG_TOKEN and TG_CHAT):
        return None
    datos = {"chat_id": TG_CHAT, "text": texto[:3500]}
    if editar:
        datos["message_id"] = editar
    metodo = "editMessageText" if editar else "sendMessage"
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{TG_TOKEN}/{metodo}",
                                    data=urllib.parse.urlencode(datos).encode(), timeout=15) as r:
            return json.load(r)["result"]["message_id"]
    except Exception as e:
        print(f"⚠️ Telegram falló ({type(e).__name__})", flush=True)  # sin detalle: la URL contiene el token
        return None


def estado(run_dir):
    try:
        return json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def linea(nombre, run_dir):
    s = estado(run_dir)
    eta = f", faltan ~{s['eta_sec'] / 60:.0f} min" if s.get("eta_sec") else ""
    return f"{nombre}: época {s.get('epoch', '?')}/{s.get('max_epochs', '?')}, best val {s.get('best_val_loss')}{eta}"


def lanzar(exp_id, seed, config, dataset, init):
    run_dir = DRIVE_RUNS / exp_id / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Path("/content/logs") / f"{exp_id}_seed{seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "scripts/run_experiment.py", "--exp-id", exp_id, "--seed", str(seed), "--config", config,
           "--dataset", str(dataset), "--run-dir", str(run_dir), "--cache-dir", "/content/paper_cache",
           "--skip-preflight", "--skip-hub-sync", "--skip-eval", "--resume", "auto",
           "--gpu", "0", "--min-free-gb", "5", "--backup-interval-min", "0"]
    if init:
        cmd += ["--init-from-checkpoint", str(init)]
    with open(log, "ab") as f:
        proc = subprocess.Popen(cmd, cwd=REPO_DIR, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    return {"nombre": f"{exp_id} s{seed}", "dir": run_dir, "log": log, "proc": proc, "t0": time.time()}


def correr_cola():
    inicio, activos, resumen = time.time(), [], []
    pendientes = []
    for job in COLA:
        if estado(DRIVE_RUNS / job[0] / f"seed_{job[1]}").get("state") == "finished":
            resumen.append(f"⏭️ {job[0]} s{job[1]}: ya estaba terminado")
        else:
            pendientes.append(job)
    previo = globals().get("RUN_DIR")
    if previo and estado(previo):
        s = estado(previo)
        telegram(f"Celda 6 → {s.get('run_id')}: {s.get('state')}, época {s.get('epoch')}, best val {s.get('best_val_loss')}")
    msg = telegram(f"▶️ Cola en {GPU_LABEL}: {len(pendientes)} pendientes, hasta {EN_PARALELO} a la vez, tope {MAX_HORAS} h")
    ultimo = time.time()
    try:
        while pendientes or activos:
            while pendientes and len(activos) < EN_PARALELO:
                job = pendientes.pop(0)
                try:
                    activos.append(lanzar(*job))
                    telegram(f"🚀 Inicia {activos[-1]['nombre']}")
                except Exception as e:
                    resumen.append(f"❌ {job[0]} s{job[1]}: no partió ({type(e).__name__}: {e})")
                    telegram(resumen[-1])
            time.sleep(POLL_SEG)
            for a in [a for a in activos if a["proc"].poll() is not None]:
                activos.remove(a)
                shutil.copy2(a["log"], a["dir"] / "colab.log")
                ok = a["proc"].returncode == 0
                detalle = "" if ok else "\n" + a["log"].read_text(errors="replace")[-700:]
                resumen.append(f"{'✅' if ok else '❌'} {linea(a['nombre'], a['dir'])} ({(time.time() - a['t0']) / 3600:.1f} h)")
                telegram(resumen[-1] + detalle)
            if (time.time() - inicio) / 3600 >= MAX_HORAS and (activos or pendientes):
                resumen += [f"⏸️ {linea(a['nombre'], a['dir'])} (retomable)" for a in activos]
                resumen += [f"⏸️ {j[0]} s{j[1]}: no alcanzó a partir" for j in pendientes]
                break
            if activos and time.time() - ultimo >= AVANCE_CADA_SEG:
                ultimo = time.time()
                hora = datetime.now(timezone(timedelta(hours=-3))).strftime("%H:%M")
                texto = "\n".join([f"⏳ Avance ({hora})"] + [linea(a["nombre"], a["dir"]) for a in activos])
                print(texto, flush=True)
                if msg:
                    telegram(texto, editar=msg)
    finally:
        # kill y no SIGTERM: con SIGTERM run_experiment.py marca "finished" a medias y borra last.ckpt
        for a in activos:
            if a["proc"].poll() is None:
                a["proc"].kill()
                a["proc"].wait()
    return resumen


apagar = APAGAR_AL_FINAL
try:
    telegram("🏁 Cola terminada\n" + "\n".join(correr_cola()))
except KeyboardInterrupt:
    apagar = False  # la detuviste tú a mano: no apago la máquina
    telegram("✋ Cola detenida a mano. La GPU SIGUE encendida y gastando CU.")
except Exception as e:
    telegram(f"❌ La cola falló: {type(e).__name__}: {e}")
finally:
    if apagar:
        telegram("🔌 Guardando en Drive y apagando la GPU")
        try:
            from google.colab import drive
            drive.flush_and_unmount(timeout_ms=10 * 60 * 1000)
        except Exception as e:
            telegram(f"⚠️ Drive no confirmó el guardado ({type(e).__name__}); espero 2 min y apago igual")
            time.sleep(120)
        try:
            from google.colab import runtime
            runtime.unassign()
        except Exception as e:
            telegram(f"🚨 NO se pudo apagar la GPU ({type(e).__name__}). Desconéctala a mano: sigue gastando CU.")
