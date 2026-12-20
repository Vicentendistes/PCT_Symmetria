# Cola desatendida de Colab vía MCP

Scripts usados en la cola del 2026-12-20 (runtime `orq-a100`). La guía completa (costos, reglas, modelos entrenados) está en `paper_hub/08_colab.md`.

| Archivo | Dónde corre | Qué hace |
| :--- | :--- | :--- |
| `colab_put.py` | PC | Sube un directorio al runtime (`PUT /api/contents`, base64). Variables de entorno `COLAB_URL` y `COLAB_TOKEN`, sacadas de `get_runtime`. |
| `setup.sh` | runtime | Lanza el failsafe (apagado a las 13 h), clona el repo en un commit fijo, crea el venv, baja Hard-100k de HF, verifica el md5 contra `hard100k.md5` y arranca `orq.py`. |
| `orq.py` | runtime | Smoke de 2 épocas de L6-global con decisión de costo, luego 2 ranuras en paralelo con tope `CAP_H`. Respalda `last.ckpt` en `checkpoints_snapshot/`, detiene con SIGINT al llegar al tope y hace `unassign` si nadie confirma la descarga en 45 min. `ORQ_RESUME=1` adopta procesos ya lanzados. |
| `poller.py` | PC | Cada 10 min lee `/content/orq_state.json`, baja las corridas terminadas a `logs/paper_colab/<exp>/seed_<n>/` con `SHA256SUMS` verificado contra el remoto y respalda `last.ckpt` cada hora. Al terminar crea `/content/DOWNLOADED` y borra el runtime. Termina con `EVENT ...`, para que el agente lo relance o reaccione. |

Para otra cola, edita la lista `jobs` y las constantes de `orq.py`: `CAP_H`, `RATE_CU_H` y `PRIO`.
