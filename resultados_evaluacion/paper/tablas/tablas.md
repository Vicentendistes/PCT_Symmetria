# Tablas del paper

Generadas por `scripts/make_tables.py`. No editar a mano.
Fuente: `evaluations.csv`, SHA-256 (saltos LF) `fc27774cb116a31c`.

Densas: DBSCAN + mean. Globales: sin agrupar (la tabla de robustez agrega el modo elegido en valid). Confianza > 0.9, distancia 1 % de la diagonal, mAP estándar, media ± desviación muestral entre semillas.

## Symmetria Hard-100k, test

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | F1@1° | Precisión@1° | Exacta@1° (%) | FP/fig@1° | mAP@1° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PNG` (PointNet, cabeza global, RSD 0.3) | 3/3 | s13 0.106 · s17 0.111 · s29 0.115 | 0.111 ± 0.005 | s13 0.264 · s17 0.284 · s29 0.284 | 0.277 ± 0.012 | 0.088 | 0.063 | 0.1 | 8.45 | 0.286 |
| `PND` (PointNet, cabeza densa, RSD 0.3) | 3/3 | s13 0.113 · s17 0.108 · s29 0.119 | 0.113 ± 0.005 | s13 0.276 · s17 0.289 · s29 0.275 | 0.280 ± 0.008 | 0.107 | 0.094 | 0.3 | 4.54 | 0.285 |
| `E14` (6 blq, RSD 0.1) | 4/4 | s13 0.343 · s17 0.266 · s29 0.382 · s42 0.373 | 0.341 ± 0.053 | s13 0.598 · s17 0.585 · s29 0.657 · s42 0.604 | 0.611 ± 0.032 | 0.294 | 0.317 | 20.1 | 2.29 | 0.466 |
| `E19` (14 blq, sin RSD) | 4/4 | s13 0.470 · s17 0.343 · s29 0.342 · s42 0.381 | 0.384 ± 0.060 | s13 0.823 · s17 0.602 · s29 0.760 · s42 0.597 | 0.696 ± 0.114 | 0.355 | 0.390 | 22.3 | 1.95 | 0.499 |
| `E16` (14 blq, RSD 0.1) | 4/4 | s13 0.676 · s17 0.228 · s29 0.404 · s42 0.389 | 0.424 ± 0.186 | s13 0.832 · s17 0.558 · s29 0.696 · s42 0.596 | 0.670 ± 0.122 | 0.378 | 0.412 | 28.6 | 1.97 | 0.534 |
| `E20` (14 blq, RSD 0.3) | 4/4 | s13 0.684 · s17 0.220 · s29 0.757 · s42 0.389 | 0.513 ± 0.252 | s13 0.831 · s17 0.513 · s29 0.841 · s42 0.587 | 0.693 ± 0.168 | 0.468 | 0.529 | 39.3 | 1.35 | 0.609 |

n = 7978 figuras (sin `cylinder` ni `revolution`; `All` las incluye).

## Ablaciones en Symmetria Hard-100k, test

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | F1@1° | Precisión@1° | Exacta@1° (%) | FP/fig@1° | mAP@1° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L6-global` (6 blq, cabeza global, RSD 0.1) | 4/4 | s13 0.565 · s17 0.519 · s29 0.496 · s42 0.566 | 0.537 ± 0.035 | s13 0.763 · s17 0.748 · s29 0.768 · s42 0.788 | 0.767 ± 0.017 | 0.348 | 0.261 | 0.1 | 5.66 | 0.629 |
| `L6-noFFN` (6 blq sin FFN, RSD 0.1) | 4/4 | s13 0.294 · s17 0.266 · s29 0.289 · s42 0.240 | 0.272 ± 0.025 | s13 0.598 · s17 0.592 · s29 0.606 · s42 0.584 | 0.595 ± 0.010 | 0.244 | 0.258 | 13.1 | 2.54 | 0.409 |
| `T2-5` (L6-global sin offset) | 2/2 | s13 0.522 · s17 0.470 | 0.496 ± 0.037 | s13 0.727 · s17 0.680 | 0.704 ± 0.033 | 0.293 | 0.216 | 0.0 | 6.29 | 0.597 |
| `L14-global` (14 blq, cabeza global, RSD 0.3) | 4/4 | s13 0.717 · s17 0.727 · s29 0.664 · s42 0.609 | 0.679 ± 0.054 | s13 0.790 · s17 0.778 · s29 0.768 · s42 0.750 | 0.772 ± 0.017 | 0.378 | 0.272 | 0.6 | 6.32 | 0.744 |
| `L14-query` (14 blq, cabeza query, RSD 0.3) | 1/1 | s13 0.513 | 0.513 | s13 0.710 | 0.710 | 0.276 | 0.175 | 0.0 | 11.71 | 0.610 |
| `E16 + warmup5` (14 blq, RSD 0.1, 5 ép de warmup) | 2/2 | s13 0.594 · s17 0.549 | 0.571 ± 0.032 | s13 0.822 · s17 0.811 | 0.817 ± 0.007 | 0.536 | 0.587 | 41.9 | 1.31 | 0.656 |
| `E20 + warmup5` (14 blq, RSD 0.3, 5 ép de warmup) | 2/2 | s17 0.646 · s42 0.652 | 0.649 ± 0.004 | s17 0.825 · s42 0.829 | 0.827 ± 0.003 | 0.595 | 0.655 | 52.1 | 1.08 | 0.719 |
| `E21 sin SO(3)` (14 blq, RSD 0.3, sin rotación SO(3)) | 2/2 | s13 0.497 · s29 0.462 | 0.480 ± 0.025 | s13 0.789 · s29 0.757 | 0.773 ± 0.023 | 0.469 | 0.495 | 35.2 | 1.73 | 0.581 |
| `PND` 10,5 M (ancho ×4.9, RSD 0.3) | 1/1 | s13 0.115 | 0.115 | s13 0.308 | 0.308 | 0.110 | 0.093 | 0.2 | 4.98 | 0.284 |
| `PND` + pooling ponderado | 1/1 | s13 0.077 | 0.077 | s13 0.194 | 0.194 | 0.080 | 0.068 | 0.1 | 5.08 | 0.252 |
| `PNG` + pooling ponderado | 1/1 | s13 0.090 | 0.090 | s13 0.216 | 0.216 | 0.079 | 0.057 | 0.1 | 8.01 | 0.267 |
| `PointNeXt-B` (cabeza global, RSD 0.1) | 2/2 | s13 0.265 · s29 0.283 | 0.274 ± 0.013 | s13 0.538 · s29 0.539 | 0.538 ± 0.001 | 0.187 | 0.131 | 0.0 | 8.13 | 0.410 |

n = 7978 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Con 1 o 2 semillas no se puede afirmar una diferencia entre modelos. `T2-5` muestra s13/s17 y `PointNeXt-B` s13/s29, de tres semillas planificadas en cada caso.

## Robustez al post-proceso, Symmetria Hard-100k, test

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | F1@1° | Precisión@1° | Exacta@1° (%) | FP/fig@1° | mAP@1° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L6-global` (6 blq, cabeza global, RSD 0.1), none (fijo) | 4/4 | s13 0.565 · s17 0.519 · s29 0.496 · s42 0.566 | 0.537 ± 0.035 | s13 0.763 · s17 0.748 · s29 0.768 · s42 0.788 | 0.767 ± 0.017 | 0.348 | 0.261 | 0.1 | 5.66 | 0.629 |
| `L6-global` (6 blq, cabeza global, RSD 0.1), DBSCAN + mean, min_samples 1 (valid) | 4/4 | s13 0.578 · s17 0.527 · s29 0.451 · s42 0.529 | 0.521 ± 0.053 | s13 0.818 · s17 0.793 · s29 0.790 · s42 0.820 | 0.805 ± 0.016 | 0.502 | 0.570 | 35.4 | 1.29 | 0.612 |
| `T2-5` (L6-global sin offset), none (fijo) | 2/2 | s13 0.522 · s17 0.470 | 0.496 ± 0.037 | s13 0.727 · s17 0.680 | 0.704 ± 0.033 | 0.293 | 0.216 | 0.0 | 6.29 | 0.597 |
| `T2-5` (L6-global sin offset), DBSCAN + mean, min_samples 1 (valid) | 2/2 | s13 0.524 · s17 0.496 | 0.510 ± 0.020 | s13 0.758 · s17 0.727 | 0.743 ± 0.022 | 0.444 | 0.496 | 39.1 | 1.55 | 0.607 |
| `PointNeXt-B` (cabeza global, RSD 0.1), none (valid) | 2/2 | s13 0.265 · s29 0.283 | 0.274 ± 0.013 | s13 0.538 · s29 0.539 | 0.538 ± 0.001 | 0.187 | 0.131 | 0.0 | 8.13 | 0.410 |
| `PointNeXt-B` (cabeza global, RSD 0.1), DBSCAN + mean, min_samples 1 | 2/2 | s13 0.260 · s29 0.269 | 0.265 ± 0.006 | s13 0.583 · s29 0.585 | 0.584 ± 0.001 | 0.250 | 0.299 | 14.4 | 1.90 | 0.403 |
| `L14-global` (14 blq, cabeza global, RSD 0.3), none (fijo) | 4/4 | s13 0.717 · s17 0.727 · s29 0.664 · s42 0.609 | 0.679 ± 0.054 | s13 0.790 · s17 0.778 · s29 0.768 · s42 0.750 | 0.772 ± 0.017 | 0.378 | 0.272 | 0.6 | 6.32 | 0.744 |
| `L14-global` (14 blq, cabeza global, RSD 0.3), DBSCAN + mean, min_samples 1 (valid) | 4/4 | s13 0.751 · s17 0.785 · s29 0.714 · s42 0.656 | 0.726 ± 0.055 | s13 0.836 · s17 0.837 · s29 0.828 · s42 0.811 | 0.828 ± 0.012 | 0.660 | 0.745 | 63.0 | 0.77 | 0.782 |
| `L14-query` (14 blq, cabeza query, RSD 0.3), none (fijo) | 1/1 | s13 0.513 | 0.513 | s13 0.710 | 0.710 | 0.276 | 0.175 | 0.0 | 11.71 | 0.610 |
| `L14-query` (14 blq, cabeza query, RSD 0.3), DBSCAN + mean, min_samples 1 (valid) | 1/1 | s13 0.599 | 0.599 | s13 0.883 | 0.883 | 0.620 | 0.700 | 38.8 | 0.90 | 0.680 |
| `PND` (PointNet, cabeza densa, RSD 0.3), DBSCAN + mean (fijo) | 3/3 | s13 0.113 · s17 0.108 · s29 0.119 | 0.113 ± 0.005 | s13 0.276 · s17 0.289 · s29 0.275 | 0.280 ± 0.008 | 0.107 | 0.094 | 0.3 | 4.54 | 0.285 |
| `PND` (PointNet, cabeza densa, RSD 0.3), slot_agg_nms (valid) | 3/3 | s13 0.119 · s17 0.118 · s29 0.122 | 0.120 ± 0.002 | s13 0.276 · s17 0.288 · s29 0.271 | 0.279 ± 0.009 | 0.105 | 0.086 | 0.1 | 5.35 | 0.294 |
| `PND` + pooling ponderado, DBSCAN + mean (fijo) | 1/1 | s13 0.077 | 0.077 | s13 0.194 | 0.194 | 0.080 | 0.068 | 0.1 | 5.08 | 0.252 |
| `PND` + pooling ponderado, slot_agg_nms (valid) | 1/1 | s13 0.083 | 0.083 | s13 0.192 | 0.192 | 0.080 | 0.065 | 0.1 | 5.74 | 0.261 |

n = 7978 figuras (sin `cylinder` ni `revolution`; `All` las incluye). El modo se eligió por mAP en valid. En `L6-global` se eligió con s13 y se aplicó igual a las demás (en valid de s29 y s42 gana `none` a 1°, igual que en test, aunque `DBSCAN+mean` gana 4/4 a 3°). En `L14-global` (4/4 semillas), valid elige `DBSCAN+mean` unánimemente (s13 `0.748` > `0.731` > `0.716`; s17 `0.778` > `0.761` > `0.725`; s29 `0.704` > `0.685` > `0.659`; s42 `0.650` > `0.629` > `0.608`). En `L14-query` s13, valid también elige `DBSCAN+mean` (`0.592` > `0.515` > `0.509`). En `T2-5`, valid elige `DBSCAN+mean ms=1` en s13/s17. En `PointNeXt-B`, valid elige `none` en s13/s29. Son 2 de 3 semillas por modelo. `PNG` y su variante ponderada eligen `none`, el mismo de la tabla principal. `E14`, `E16`, `E19` y `E20` no tienen barrido en valid.

## Robustez sin categoría square (I-11), Symmetria Hard-100k, test

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | F1@1° | Precisión@1° | Exacta@1° (%) | FP/fig@1° | mAP@1° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `PNG` (PointNet, cabeza global, RSD 0.3) | 3/3 | s13 0.107 · s17 0.113 · s29 0.118 | 0.112 ± 0.005 | s13 0.282 · s17 0.304 · s29 0.305 | 0.297 ± 0.013 | 0.084 | 0.058 | 0.1 | 9.06 | 0.286 |
| `PND` (PointNet, cabeza densa, RSD 0.3) | 3/3 | s13 0.116 · s17 0.112 · s29 0.123 | 0.117 ± 0.005 | s13 0.296 · s17 0.310 · s29 0.295 | 0.300 ± 0.009 | 0.105 | 0.089 | 0.3 | 4.85 | 0.285 |
| `E14` (6 blq, RSD 0.1) | 4/4 | s13 0.375 · s17 0.289 · s29 0.416 · s42 0.410 | 0.373 ± 0.059 | s13 0.659 · s17 0.644 · s29 0.704 · s42 0.665 | 0.668 ± 0.025 | 0.324 | 0.358 | 22.9 | 2.00 | 0.466 |
| `E19` (14 blq, sin RSD) | 4/4 | s13 0.473 · s17 0.375 · s29 0.359 · s42 0.418 | 0.406 ± 0.051 | s13 0.807 · s17 0.662 · s29 0.764 · s42 0.659 | 0.723 ± 0.074 | 0.368 | 0.413 | 25.0 | 1.78 | 0.499 |
| `E16` (14 blq, RSD 0.1) | 4/4 | s13 0.675 · s17 0.245 · s29 0.437 · s42 0.428 | 0.446 ± 0.176 | s13 0.813 · s17 0.612 · s29 0.726 · s42 0.658 | 0.702 ± 0.088 | 0.392 | 0.437 | 31.3 | 1.77 | 0.534 |
| `E20` (14 blq, RSD 0.3) | 4/4 | s13 0.692 · s17 0.236 · s29 0.752 · s42 0.428 | 0.527 ± 0.240 | s13 0.814 · s17 0.565 · s29 0.820 · s42 0.648 | 0.712 ± 0.126 | 0.469 | 0.540 | 41.9 | 1.28 | 0.609 |
| `L6-global` (6 blq, cabeza global, RSD 0.1) | 4/4 | s13 0.569 · s17 0.541 · s29 0.513 · s42 0.573 | 0.549 ± 0.028 | s13 0.744 · s17 0.737 · s29 0.760 · s42 0.771 | 0.753 ± 0.015 | 0.335 | 0.249 | 0.1 | 5.77 | 0.629 |
| `L14-global` (14 blq, cabeza global, RSD 0.3) | 4/4 | s13 0.705 · s17 0.711 · s29 0.662 · s42 0.625 | 0.676 ± 0.040 | s13 0.766 · s17 0.753 · s29 0.745 · s42 0.732 | 0.749 ± 0.014 | 0.347 | 0.247 | 0.4 | 6.70 | 0.744 |

n = 6992 figuras (sin `cylinder`, `revolution` ni `square`; `All` las incluye). Excluye `square` por defecto de anotación en Symmetria (`I-11`); recalculado de forma exacta desde `metrics.by_category` del `summary.json` verificado de cada corrida.

## Symmetria Intermediate-2-100k, test

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | F1@1° | Precisión@1° | Exacta@1° (%) | FP/fig@1° | mAP@1° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E20` (14 blq, RSD 0.3) | 4/4 | s13 0.684 · s17 0.214 · s29 0.737 · s42 0.382 | 0.504 ± 0.249 | s13 0.832 · s17 0.516 · s29 0.840 · s42 0.588 | 0.694 ± 0.167 | 0.463 | 0.526 | 38.1 | 1.37 | 0.557 |

n = 8877 figuras (sin `cylinder` ni `revolution`; `All` las incluye).

## ShapeNet-850, test de 3 folds

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | F1@1° | Precisión@1° | Exacta@1° (%) | FP/fig@1° | mAP@1° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E20` tesis, sin ajuste | 1/1 | s13 0.216 | 0.216 | s13 0.506 | 0.506 | 0.128 | 0.081 | 0.1 | 4.02 | 0.216 |
| `L14-global`, sin ajuste (`DBSCAN+mean ms=1`) | 4/4 | s13 0.215 · s17 0.183 · s29 0.184 · s42 0.151 | 0.183 ± 0.026 | s13 0.479 · s17 0.471 · s29 0.440 · s42 0.374 | 0.441 ± 0.048 | 0.117 | 0.076 | 0.1 | 3.56 | 0.183 |
| `E20` tesis + ajuste en ShapeNet | 3/3 | s13 0.312 · s17 0.289 · s29 0.305 | 0.302 ± 0.012 | s13 0.679 · s17 0.648 · s29 0.658 | 0.662 ± 0.016 | 0.174 | 0.113 | 0.3 | 3.64 | 0.302 |
| `L14-global` + ajuste en ShapeNet (`DBSCAN+mean ms=1`) | 3/3 | s13 0.379 · s17 0.365 · s29 0.388 | 0.377 ± 0.012 | s13 0.723 · s17 0.714 · s29 0.696 | 0.711 ± 0.014 | 0.253 | 0.175 | 1.0 | 2.58 | 0.377 |
| `L14-global` + ajuste en ShapeNet (`none`) | 3/3 | s13 0.427 · s17 0.416 · s29 0.394 | 0.412 ± 0.017 | s13 0.690 · s17 0.690 · s29 0.640 | 0.673 ± 0.029 | 0.116 | 0.063 | 0.0 | 12.66 | 0.412 |
| Desde cero en ShapeNet | 3/3 | s13 0.004 · s17 0.004 · s29 0.003 | 0.004 ± 0.000 | s13 0.024 · s17 0.037 · s29 0.027 | 0.029 ± 0.007 | 0.001 | 0.000 | 0.0 | 24.21 | 0.004 |

n = 850 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Cada semilla es la media de los 3 folds. El modelo `E20` sin ajuste es un solo checkpoint. En `L14-global` FT (inicialización pareada s13/17/29), `fold_k/valid.h5` da `none` 0.401 vs `DBSCAN+mean ms=1` 0.386 a 1° (5/9 vs 4/9) pero `DBSCAN+mean ms=1` gana 9/9 a 3° (0.726 vs 0.680), en F1 (0.263 vs 0.117) y en FP/fig (2.52 vs 12.62); se reportan ambos.

## ScanObject sin fondo

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | mAP@5° por semilla | mAP@5° | F1@3° | Precisión@3° | Exacta@3° (%) | FP/fig@3° | mAP@3° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E20` tesis, sin ajuste | 1/1 | s13 0.035 | 0.035 | s13 0.111 | 0.111 | s13 0.151 | 0.151 | 0.053 | 0.034 | 0.0 | 5.28 | 0.111 |
| `L14-global`, sin ajuste (`DBSCAN+mean ms=1`) | 4/4 | s13 0.026 · s17 0.022 · s29 0.015 · s42 0.015 | 0.020 ± 0.006 | s13 0.131 · s17 0.131 · s29 0.089 · s42 0.078 | 0.107 ± 0.028 | s13 0.159 · s17 0.175 · s29 0.123 · s42 0.147 | 0.151 ± 0.022 | 0.060 | 0.041 | 0.3 | 4.09 | 0.107 |
| `E20` tesis + ajuste en ShapeNet | 3/3 | s13 0.066 · s17 0.035 · s29 0.048 | 0.050 ± 0.015 | s13 0.179 · s17 0.164 · s29 0.178 | 0.174 ± 0.008 | s13 0.244 · s17 0.231 · s29 0.236 | 0.237 ± 0.006 | 0.074 | 0.047 | 0.2 | 5.43 | 0.174 |
| `L14-global` + ajuste en ShapeNet (`DBSCAN+mean ms=1`) | 3/3 | s13 0.045 · s17 0.052 · s29 0.057 | 0.051 ± 0.006 | s13 0.175 · s17 0.172 · s29 0.187 | 0.178 ± 0.008 | s13 0.256 · s17 0.254 · s29 0.253 | 0.254 ± 0.002 | 0.092 | 0.061 | 0.4 | 4.17 | 0.178 |
| `L14-global` + ajuste en ShapeNet (`none`) | 3/3 | s13 0.073 · s17 0.068 · s29 0.069 | 0.070 ± 0.003 | s13 0.195 · s17 0.226 · s29 0.209 | 0.210 ± 0.015 | s13 0.260 · s17 0.292 · s29 0.268 | 0.273 ± 0.017 | 0.057 | 0.032 | 0.0 | 13.29 | 0.210 |
| Desde cero en ShapeNet | 3/3 | s13 0.000 · s17 0.000 · s29 0.001 | 0.001 ± 0.001 | s13 0.006 · s17 0.008 · s29 0.009 | 0.008 ± 0.001 | s13 0.015 · s17 0.021 · s29 0.021 | 0.019 ± 0.003 | 0.002 | 0.001 | 0.0 | 25.85 | 0.008 |

n = 229 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Cada semilla es la media de los 3 folds. El modelo `E20` sin ajuste es un solo checkpoint. En `L14-global` FT (inicialización pareada s13/17/29), `fold_k/valid.h5` da `none` 0.401 vs `DBSCAN+mean ms=1` 0.386 a 1° (5/9 vs 4/9) pero `DBSCAN+mean ms=1` gana 9/9 a 3° (0.726 vs 0.680), en F1 (0.263 vs 0.117) y en FP/fig (2.52 vs 12.62); se reportan ambos.

## ScanObject con fondo

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | mAP@5° por semilla | mAP@5° | F1@3° | Precisión@3° | Exacta@3° (%) | FP/fig@3° | mAP@3° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E20` tesis, sin ajuste | 1/1 | s13 0.009 | 0.009 | s13 0.050 | 0.050 | s13 0.093 | 0.093 | 0.035 | 0.022 | 0.0 | 5.00 | 0.050 |
| `L14-global`, sin ajuste (`DBSCAN+mean ms=1`) | 4/4 | s13 0.023 · s17 0.023 · s29 0.015 · s42 0.005 | 0.016 ± 0.009 | s13 0.094 · s17 0.102 · s29 0.071 · s42 0.068 | 0.083 ± 0.017 | s13 0.143 · s17 0.134 · s29 0.093 · s42 0.122 | 0.123 ± 0.022 | 0.053 | 0.035 | 0.1 | 4.55 | 0.083 |
| `E20` tesis + ajuste en ShapeNet | 3/3 | s13 0.024 · s17 0.022 · s29 0.019 | 0.022 ± 0.002 | s13 0.110 · s17 0.103 · s29 0.099 | 0.104 ± 0.005 | s13 0.156 · s17 0.157 · s29 0.152 | 0.155 ± 0.002 | 0.055 | 0.035 | 0.0 | 5.02 | 0.104 |
| `L14-global` + ajuste en ShapeNet (`DBSCAN+mean ms=1`) | 3/3 | s13 0.039 · s17 0.028 · s29 0.028 | 0.031 ± 0.006 | s13 0.149 · s17 0.141 · s29 0.119 | 0.136 ± 0.016 | s13 0.205 · s17 0.221 · s29 0.172 | 0.200 ± 0.025 | 0.075 | 0.049 | 0.4 | 4.33 | 0.136 |
| `L14-global` + ajuste en ShapeNet (`none`) | 3/3 | s13 0.059 · s17 0.032 · s29 0.038 | 0.043 ± 0.014 | s13 0.169 · s17 0.156 · s29 0.128 | 0.151 ± 0.021 | s13 0.227 · s17 0.228 · s29 0.189 | 0.215 ± 0.022 | 0.046 | 0.025 | 0.0 | 14.31 | 0.151 |
| Desde cero en ShapeNet | 3/3 | s13 0.000 · s17 0.000 · s29 0.001 | 0.000 ± 0.000 | s13 0.001 · s17 0.007 · s29 0.004 | 0.004 ± 0.003 | s13 0.005 · s17 0.016 · s29 0.015 | 0.012 ± 0.006 | 0.002 | 0.001 | 0.0 | 25.98 | 0.004 |

n = 229 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Cada semilla es la media de los 3 folds. El modelo `E20` sin ajuste es un solo checkpoint. En `L14-global` FT (inicialización pareada s13/17/29), `fold_k/valid.h5` da `none` 0.401 vs `DBSCAN+mean ms=1` 0.386 a 1° (5/9 vs 4/9) pero `DBSCAN+mean ms=1` gana 9/9 a 3° (0.726 vs 0.680), en F1 (0.263 vs 0.117) y en FP/fig (2.52 vs 12.62); se reportan ambos.

## Baselines externos e híbrido (calibrados en valid.h5), Symmetria Hard-100k, test

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | F1@1° | Precisión@1° | Exacta@1° (%) | FP/fig@1° | mAP@1° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FAST` nativo (default) | 1/1 | 0.036 | 0.036 | 0.045 | 0.045 | 0.080 | 0.779 | 0.2 | 0.05 | 0.159 |
| `FAST` nativo (`valid-cal`, best F1) | 1/1 | 0.676 | 0.676 | 0.853 | 0.853 | 0.696 | 0.766 | 43.2 | 0.74 | 0.635 |
| `FAST` nativo (`valid-cal`, best mAP) | 1/1 | 0.698 | 0.698 | 0.931 | 0.931 | 0.659 | 0.646 | 37.5 | 1.40 | 0.588 |
| `FAST` adaptado esparsas (default) | 1/1 | 0.807 | 0.807 | 0.948 | 0.948 | 0.794 | 0.782 | 53.4 | 0.85 | 0.673 |
| `FAST` adaptado esparsas (`valid-cal`, best F1) | 1/1 | 0.804 | 0.804 | 0.938 | 0.938 | 0.796 | 0.794 | 56.2 | 0.78 | 0.702 |
| `FAST` adaptado esparsas (`valid-cal`, best mAP) | 1/1 | 0.807 | 0.807 | 0.948 | 0.948 | 0.778 | 0.752 | 50.9 | 1.01 | 0.673 |
| Baseline geométrico (`valid-cal`, best F1) | 1/1 | 0.816 | 0.816 | 0.909 | 0.909 | 0.873 | 0.897 | 63.2 | 0.37 | 0.678 |
| Baseline geométrico (`valid-cal`, best mAP) | 1/1 | 0.833 | 0.833 | 0.934 | 0.934 | 0.478 | 0.330 | 2.4 | 6.65 | 0.690 |
| `E20` (14 blq, RSD 0.3) + ICP reflexivo | 4/4 | s13 0.798 · s17 0.541 · s29 0.807 · s42 0.588 | 0.683 ± 0.139 | s13 0.841 · s17 0.611 · s29 0.843 · s42 0.623 | 0.730 ± 0.130 | 0.639 | 0.727 | 57.3 | 0.78 | 0.747 |
| `E20` (14 blq, RSD 0.3) + Híbrido (`valid-cal`, best F1) | 4/4 | s13 0.927 · s17 0.855 · s29 0.931 · s42 0.892 | 0.901 ± 0.035 | s13 0.955 · s17 0.931 · s29 0.955 · s42 0.934 | 0.944 ± 0.013 | 0.918 | 0.931 | 73.2 | 0.25 | 0.768 |
| `E20` (14 blq, RSD 0.3) + Híbrido (`valid-cal`, best mAP) | 4/4 | s13 0.937 · s17 0.863 · s29 0.941 · s42 0.900 | 0.910 ± 0.037 | s13 0.974 · s17 0.945 · s29 0.976 · s42 0.947 | 0.961 ± 0.017 | 0.579 | 0.423 | 11.4 | 4.76 | 0.770 |
| `L14-global` (14 blq, global, RSD 0.3) + ICP reflexivo | 4/4 | s13 0.798 · s17 0.800 · s29 0.792 · s42 0.785 | 0.794 ± 0.006 | s13 0.837 · s17 0.835 · s29 0.834 · s42 0.829 | 0.833 ± 0.003 | 0.755 | 0.852 | 69.8 | 0.45 | 0.836 |
| `L14-global` (14 blq, global, RSD 0.3) + Híbrido (`valid-cal`, best F1) | 4/4 | s13 0.930 · s17 0.932 · s29 0.927 · s42 0.927 | 0.929 ± 0.002 | s13 0.956 · s17 0.955 · s29 0.956 · s42 0.955 | 0.955 ± 0.000 | 0.934 | 0.944 | 76.4 | 0.21 | 0.793 |
| `L14-global` (14 blq, global, RSD 0.3) + Híbrido (`valid-cal`, best mAP) | 4/4 | s13 0.941 · s17 0.943 · s29 0.938 · s42 0.934 | 0.939 ± 0.004 | s13 0.977 · s17 0.977 · s29 0.975 · s42 0.973 | 0.975 ± 0.002 | 0.597 | 0.437 | 11.7 | 4.60 | 0.800 |
| `L14-query` (14 blq, query, RSD 0.3) + ICP reflexivo | 1/1 | s13 0.829 | 0.829 | s13 0.885 | 0.885 | 0.821 | 0.928 | 68.3 | 0.22 | 0.863 |
| `L14-query` (14 blq, query, RSD 0.3) + Híbrido (`L14G valid`, best F1) | 1/1 | s13 0.915 | 0.915 | s13 0.956 | 0.956 | 0.928 | 0.937 | 74.7 | 0.24 | 0.781 |
| `L14-query` (14 blq, query, RSD 0.3) + Híbrido (`L14G valid`, best mAP) | 1/1 | s13 0.921 | 0.921 | s13 0.973 | 0.973 | 0.598 | 0.441 | 12.2 | 4.46 | 0.785 |

n = 7978 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Todos los umbrales de `valid-cal` e híbrido fueron congelados estrictamente en `Symmetria-Hard-100k/valid.h5` (n = 19.998, cero fuga de test; ver `baselines_external/*/*_valid_frozen.json`). En `L14-query` s13 (1/1 semilla), el híbrido aplica los parámetros congelados de `L14-global` (`δ=0.05, τ=0.6` y `δ=0.15, τ=1.2`); calibrado en el `valid.h5` propio de `L14-query` (`δ=0.1, τ=0.55`) obtiene `best F1` 0.905@1° / 0.945@3° (F1 0.931, Ex 78.9 %, FP 0.12). `FAST` fijado en `yishailavi11/propose_and_verify@0b1dbaa7`.

## Baselines externos en ShapeNet-850 completo

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | F1@1° | Precisión@1° | Exacta@1° (%) | FP/fig@1° | mAP@1° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FAST` nativo (default) | 1/1 | 0.121 | 0.121 | 0.124 | 0.124 | 0.229 | 0.936 | 11.3 | 0.01 | 0.121 |
| `FAST` nativo (`valid-cal`, best F1) | 1/1 | 0.781 | 0.781 | 0.881 | 0.881 | 0.709 | 0.634 | 56.0 | 0.56 | 0.781 |
| `FAST` nativo (`valid-cal`, best mAP) | 1/1 | 0.794 | 0.794 | 0.908 | 0.908 | 0.629 | 0.510 | 47.5 | 0.94 | 0.794 |
| `FAST` adaptado esparsas (default) | 1/1 | 0.844 | 0.844 | 0.911 | 0.911 | 0.686 | 0.565 | 51.5 | 0.80 | 0.844 |
| `FAST` adaptado esparsas (`valid-cal`, best F1) | 1/1 | 0.839 | 0.839 | 0.904 | 0.904 | 0.721 | 0.616 | 56.8 | 0.64 | 0.839 |
| `FAST` adaptado esparsas (`valid-cal`, best mAP) | 1/1 | 0.845 | 0.845 | 0.912 | 0.912 | 0.668 | 0.540 | 49.6 | 0.89 | 0.845 |
| Baseline geométrico (`valid-cal`, best F1) | 1/1 | 0.852 | 0.852 | 0.885 | 0.885 | 0.627 | 0.484 | 41.1 | 1.14 | 0.852 |
| Baseline geométrico (`valid-cal`, best mAP) | 1/1 | 0.853 | 0.853 | 0.886 | 0.886 | 0.220 | 0.126 | 0.6 | 7.42 | 0.853 |

n = 850 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Umbrales `valid-cal` congelados en `Symmetria-Hard-100k/valid.h5` y transferidos sin reajuste.

## Baselines externos en ScanObject sin fondo

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | mAP@5° por semilla | mAP@5° | F1@3° | Precisión@3° | Exacta@3° (%) | FP/fig@3° | mAP@3° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FAST` nativo (default) | 1/1 | 0.000 | 0.000 | 0.001 | 0.001 | 0.001 | 0.001 | 0.006 | 1.000 | 0.0 | 0.00 | 0.001 |
| `FAST` nativo (`valid-cal`, best F1) | 1/1 | 0.052 | 0.052 | 0.069 | 0.069 | 0.069 | 0.069 | 0.123 | 0.957 | 4.8 | 0.00 | 0.069 |
| `FAST` nativo (`valid-cal`, best mAP) | 1/1 | 0.106 | 0.106 | 0.142 | 0.142 | 0.144 | 0.144 | 0.232 | 0.849 | 11.4 | 0.03 | 0.142 |
| `FAST` adaptado esparsas (default) | 1/1 | 0.088 | 0.088 | 0.097 | 0.097 | 0.097 | 0.097 | 0.167 | 0.861 | 7.4 | 0.02 | 0.097 |
| `FAST` adaptado esparsas (`valid-cal`, best F1) | 1/1 | 0.078 | 0.078 | 0.088 | 0.088 | 0.088 | 0.088 | 0.163 | 0.938 | 6.6 | 0.01 | 0.088 |
| `FAST` adaptado esparsas (`valid-cal`, best mAP) | 1/1 | 0.133 | 0.133 | 0.149 | 0.149 | 0.149 | 0.149 | 0.246 | 0.873 | 11.8 | 0.03 | 0.149 |
| Baseline geométrico (`valid-cal`, best F1) | 1/1 | 0.298 | 0.298 | 0.346 | 0.346 | 0.348 | 0.348 | 0.483 | 0.785 | 26.2 | 0.14 | 0.346 |
| Baseline geométrico (`valid-cal`, best mAP) | 1/1 | 0.398 | 0.398 | 0.584 | 0.584 | 0.618 | 0.618 | 0.340 | 0.235 | 4.8 | 2.93 | 0.584 |

n = 229 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Umbrales `valid-cal` congelados en `Symmetria-Hard-100k/valid.h5` y transferidos sin reajuste.

## Baselines externos en ScanObject con fondo

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | mAP@5° por semilla | mAP@5° | F1@3° | Precisión@3° | Exacta@3° (%) | FP/fig@3° | mAP@3° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FAST` nativo (default) | 1/1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0 | 0.00 | 0.000 |
| `FAST` nativo (`valid-cal`, best F1) | 1/1 | 0.002 | 0.002 | 0.004 | 0.004 | 0.004 | 0.004 | 0.012 | 1.000 | 0.0 | 0.00 | 0.004 |
| `FAST` nativo (`valid-cal`, best mAP) | 1/1 | 0.031 | 0.031 | 0.044 | 0.044 | 0.044 | 0.044 | 0.069 | 0.857 | 3.5 | 0.01 | 0.044 |
| `FAST` adaptado esparsas (default) | 1/1 | 0.033 | 0.033 | 0.046 | 0.046 | 0.046 | 0.046 | 0.074 | 0.722 | 3.5 | 0.02 | 0.046 |
| `FAST` adaptado esparsas (`valid-cal`, best F1) | 1/1 | 0.017 | 0.017 | 0.022 | 0.022 | 0.022 | 0.022 | 0.041 | 0.875 | 1.3 | 0.00 | 0.022 |
| `FAST` adaptado esparsas (`valid-cal`, best mAP) | 1/1 | 0.031 | 0.031 | 0.044 | 0.044 | 0.044 | 0.044 | 0.069 | 0.800 | 3.5 | 0.01 | 0.044 |
| Baseline geométrico (`valid-cal`, best F1) | 1/1 | 0.214 | 0.214 | 0.265 | 0.265 | 0.265 | 0.265 | 0.392 | 0.827 | 20.5 | 0.08 | 0.265 |
| Baseline geométrico (`valid-cal`, best mAP) | 1/1 | 0.436 | 0.436 | 0.640 | 0.640 | 0.673 | 0.673 | 0.225 | 0.138 | 2.2 | 5.72 | 0.640 |

n = 229 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Umbrales `valid-cal` congelados en `Symmetria-Hard-100k/valid.h5` y transferidos sin reajuste.
