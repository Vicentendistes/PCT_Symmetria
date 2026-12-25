# 🛸 PROYECTO MASTER: Detección de Simetría 3D con PCT

Este proyecto utiliza PyTorch y PyTorch Lightning para la detección densa de planos de simetría usando la arquitectura PCT_M1.

## Despliegue en Servidores RELELA (Desde Cero)

### 1. Requisito Previo: Instalación de Miniconda
Si al entrar al servidor ejecutas `conda` y el comando no existe, instala Miniconda directamente desde la terminal:

```bash
# Descargar el instalador oficial
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# Ejecutar la instalación
bash Miniconda3-latest-Linux-x86_64.sh

# INSTRUCCIONES DURANTE LA INSTALACIÓN:
# 1. Presiona Enter para leer la licencia (puedes presionar 'q' para saltar al final).
# 2. Escribe 'yes' para aceptar los términos.
# 3. Presiona Enter para aceptar la ruta por defecto (usualmente /home/tu_usuario/miniconda3).
# 4. MUY IMPORTANTE: Escribe 'yes' cuando pregunte si deseas inicializar Conda (conda init).

# Recargar la configuración para activar Conda sin tener que salir del servidor
source ~/.bashrc
```

### 2. Transferencia del Proyecto
* **Vía Git:** `git clone https://github.com/Vicentendistes/PCT_Symmetria.git` y luego `cd PCT_Symmetria`
* **Vía WinSCP:** Arrastra tu carpeta local `PCT_Symmetria` al servidor y entra a ella.

### 3. Configuración del Entorno Virtual (Aislado)
Para evitar corromper el entorno base del servidor, crearemos un entorno llamado `symclean` usando Conda para la gestión base y Pip para el control de paquetes.

```bash
# 1. Crear el entorno con Python 3.10 usando el archivo base
conda env create -f environment.yml

# 2. Activar el entorno
conda activate symclean


# 3. Instalar absolutamente todo (PyTorch con CUDA incluido) de una sola vez
pip install -r requirements.txt
```

### 4. Ejecución segura
Siempre usa `tmux` para evitar que el proceso muera si se corta la conexión SSH.

```bash
tmux new -s paper
conda activate symclean
```
*(Para salir dejándolo correr: `Ctrl+B` y luego `D`. Para volver: `tmux attach -t paper`).*

### 5. Entrenamiento (rama `paper`)
```bash
python -u scripts/run_experiment.py --exp-id <EXP_ID> --seed <SEED> \
  --config configs/paper/core/<CONFIG>.yaml --gpu <GPU> \
  --dataset Symmetria-Hard-100k-preproc --run-dir <RUN_DIR>
```
Agrega `--dry-run` para validar config, dataset y checkpoint de reanudación sin entrenar ni escribir archivos.

Si la carpeta ya tiene checkpoints, el runner se niega a empezar de cero: usa `--resume auto` para continuar u
`--overwrite` para archivar lo anterior en `_prev_<fecha>/`.

Antes de gastar GPU, compara la configuración con la corrida de referencia (falla si cambió algo no declarado):

```bash
python scripts/diff_run_config.py configs/paper/core/nueva.yaml logs/paper_relela/E16_pct_mha14_rsd01/seed_13 --allow model.w_rsd
```
`model.encoder_pooling` (`weighted | max | mean`) es opcional: si se omite, cada encoder usa su pooling nativo.

### 6. Evaluación
```bash
python -m src.metrics.evaluate --dataset <test.h5> --checkpoint <best.ckpt> --output-dir <OUT>
```

Los entrypoints previos a la rama `paper` (`main.py`, `main_pointnet.py`) y los resultados de la tesis
se archivaron fuera del repositorio; siguen disponibles en el historial de git.
