# Tablas del paper

Generadas por `scripts/make_tables.py`. No editar a mano.
Fuente: `evaluations.csv`, SHA-256 (saltos LF) `d209da849e88f3c5`.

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
| `L6-noFFN` (6 blq sin FFN, RSD 0.1) | 1/1 | s13 0.294 | 0.294 | s13 0.598 | 0.598 | 0.261 | 0.282 | 15.7 | 2.35 | 0.428 |
| `L14-global` (14 blq, cabeza global, RSD 0.3) | 3/3 | s13 0.717 · s17 0.727 · s42 0.609 | 0.684 ± 0.065 | s13 0.790 · s17 0.778 · s42 0.750 | 0.773 ± 0.021 | 0.382 | 0.277 | 0.6 | 6.23 | 0.748 |
| `E16 + warmup5` (14 blq, RSD 0.1, 5 ép de warmup) | 2/2 | s13 0.594 · s17 0.549 | 0.571 ± 0.032 | s13 0.822 · s17 0.811 | 0.817 ± 0.007 | 0.536 | 0.587 | 41.9 | 1.31 | 0.656 |
| `E20 + warmup5` (14 blq, RSD 0.3, 5 ép de warmup) | 1/1 | s17 0.646 | 0.646 | s17 0.825 | 0.825 | 0.590 | 0.650 | 52.2 | 1.10 | 0.716 |
| `PND` 10,5 M (ancho ×4.9, RSD 0.3) | 1/1 | s13 0.115 | 0.115 | s13 0.308 | 0.308 | 0.110 | 0.093 | 0.2 | 4.98 | 0.284 |
| `PND` + pooling ponderado | 1/1 | s13 0.077 | 0.077 | s13 0.194 | 0.194 | 0.080 | 0.068 | 0.1 | 5.08 | 0.252 |
| `PNG` + pooling ponderado | 1/1 | s13 0.090 | 0.090 | s13 0.216 | 0.216 | 0.079 | 0.057 | 0.1 | 8.01 | 0.267 |

n = 7978 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Con 1 o 2 semillas no se puede afirmar una diferencia entre modelos.

## Robustez al post-proceso, Symmetria Hard-100k, test

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | F1@1° | Precisión@1° | Exacta@1° (%) | FP/fig@1° | mAP@1° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L6-global` (6 blq, cabeza global, RSD 0.1), none (fijo) | 4/4 | s13 0.565 · s17 0.519 · s29 0.496 · s42 0.566 | 0.537 ± 0.035 | s13 0.763 · s17 0.748 · s29 0.768 · s42 0.788 | 0.767 ± 0.017 | 0.348 | 0.261 | 0.1 | 5.66 | 0.629 |
| `L6-global` (6 blq, cabeza global, RSD 0.1), DBSCAN + mean, min_samples 1 (valid) | 4/4 | s13 0.578 · s17 0.527 · s29 0.451 · s42 0.529 | 0.521 ± 0.053 | s13 0.818 · s17 0.793 · s29 0.790 · s42 0.820 | 0.805 ± 0.016 | 0.502 | 0.570 | 35.4 | 1.29 | 0.612 |
| `L14-global` (14 blq, cabeza global, RSD 0.3), none (fijo) | 3/3 | s13 0.717 · s17 0.727 · s42 0.609 | 0.684 ± 0.065 | s13 0.790 · s17 0.778 · s42 0.750 | 0.773 ± 0.021 | 0.382 | 0.277 | 0.6 | 6.23 | 0.748 |
| `L14-global` (14 blq, cabeza global, RSD 0.3), DBSCAN + mean, min_samples 1 (valid) | 3/3 | s13 0.751 · s17 0.785 · s42 0.656 | 0.731 ± 0.067 | s13 0.836 · s17 0.837 · s42 0.811 | 0.828 ± 0.015 | 0.664 | 0.750 | 63.7 | 0.76 | 0.785 |
| `PND` (PointNet, cabeza densa, RSD 0.3), DBSCAN + mean (fijo) | 3/3 | s13 0.113 · s17 0.108 · s29 0.119 | 0.113 ± 0.005 | s13 0.276 · s17 0.289 · s29 0.275 | 0.280 ± 0.008 | 0.107 | 0.094 | 0.3 | 4.54 | 0.285 |
| `PND` (PointNet, cabeza densa, RSD 0.3), slot_agg_nms (valid) | 3/3 | s13 0.119 · s17 0.118 · s29 0.122 | 0.120 ± 0.002 | s13 0.276 · s17 0.288 · s29 0.271 | 0.279 ± 0.009 | 0.105 | 0.086 | 0.1 | 5.35 | 0.294 |
| `PND` + pooling ponderado, DBSCAN + mean (fijo) | 1/1 | s13 0.077 | 0.077 | s13 0.194 | 0.194 | 0.080 | 0.068 | 0.1 | 5.08 | 0.252 |
| `PND` + pooling ponderado, slot_agg_nms (valid) | 1/1 | s13 0.083 | 0.083 | s13 0.192 | 0.192 | 0.080 | 0.065 | 0.1 | 5.74 | 0.261 |

n = 7978 figuras (sin `cylinder` ni `revolution`; `All` las incluye). El modo se eligió por mAP en valid. En `L6-global` se eligió con s13 y se aplicó igual a las demás (en valid de s29 y s42 gana `none` a 1°, igual que en test, aunque `DBSCAN+mean` gana 4/4 a 3°). En `L14-global` (s13, s17 y s42), valid elige `DBSCAN+mean` en 3/3 semillas (s13 `0.748` > `0.731` > `0.716`; s17 `0.778` > `0.761` > `0.725`; s42 `0.650` > `0.629` > `0.608`). `PNG` y su variante ponderada eligen `none`, el mismo de la tabla principal. `E14`, `E16`, `E19` y `E20` no tienen barrido en valid.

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
| `L14-global` (14 blq, cabeza global, RSD 0.3) | 3/3 | s13 0.705 · s17 0.711 · s42 0.625 | 0.681 ± 0.048 | s13 0.766 · s17 0.753 · s42 0.732 | 0.750 ± 0.017 | 0.351 | 0.251 | 0.4 | 6.60 | 0.748 |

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
| `E20` tesis + ajuste en ShapeNet | 3/3 | s13 0.312 · s17 0.289 · s29 0.305 | 0.302 ± 0.012 | s13 0.679 · s17 0.648 · s29 0.658 | 0.662 ± 0.016 | 0.174 | 0.113 | 0.3 | 3.64 | 0.302 |
| Desde cero en ShapeNet | 3/3 | s13 0.004 · s17 0.004 · s29 0.003 | 0.004 ± 0.000 | s13 0.024 · s17 0.037 · s29 0.027 | 0.029 ± 0.007 | 0.001 | 0.000 | 0.0 | 24.21 | 0.004 |

n = 850 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Cada semilla es la media de los 3 folds. El modelo sin ajuste es un solo checkpoint.

## ScanObject sin fondo

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | mAP@5° por semilla | mAP@5° | F1@3° | Precisión@3° | Exacta@3° (%) | FP/fig@3° | mAP@3° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E20` tesis, sin ajuste | 1/1 | s13 0.035 | 0.035 | s13 0.111 | 0.111 | s13 0.151 | 0.151 | 0.053 | 0.034 | 0.0 | 5.28 | 0.111 |
| `E20` tesis + ajuste en ShapeNet | 3/3 | s13 0.066 · s17 0.035 · s29 0.048 | 0.050 ± 0.015 | s13 0.179 · s17 0.164 · s29 0.178 | 0.174 ± 0.008 | s13 0.244 · s17 0.231 · s29 0.236 | 0.237 ± 0.006 | 0.074 | 0.047 | 0.2 | 5.43 | 0.174 |
| Desde cero en ShapeNet | 3/3 | s13 0.000 · s17 0.000 · s29 0.001 | 0.001 ± 0.001 | s13 0.006 · s17 0.008 · s29 0.009 | 0.008 ± 0.001 | s13 0.015 · s17 0.021 · s29 0.021 | 0.019 ± 0.003 | 0.002 | 0.001 | 0.0 | 25.85 | 0.008 |

n = 229 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Cada semilla es la media de los 3 folds. El modelo sin ajuste es un solo checkpoint.

## ScanObject con fondo

| Modelo | Semillas | mAP@1° por semilla | mAP@1° | mAP@3° por semilla | mAP@3° | mAP@5° por semilla | mAP@5° | F1@3° | Precisión@3° | Exacta@3° (%) | FP/fig@3° | mAP@3° All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `E20` tesis, sin ajuste | 1/1 | s13 0.009 | 0.009 | s13 0.050 | 0.050 | s13 0.093 | 0.093 | 0.035 | 0.022 | 0.0 | 5.00 | 0.050 |
| `E20` tesis + ajuste en ShapeNet | 3/3 | s13 0.024 · s17 0.022 · s29 0.019 | 0.022 ± 0.002 | s13 0.110 · s17 0.103 · s29 0.099 | 0.104 ± 0.005 | s13 0.156 · s17 0.157 · s29 0.152 | 0.155 ± 0.002 | 0.055 | 0.035 | 0.0 | 5.02 | 0.104 |
| Desde cero en ShapeNet | 3/3 | s13 0.000 · s17 0.000 · s29 0.001 | 0.000 ± 0.000 | s13 0.001 · s17 0.007 · s29 0.004 | 0.004 ± 0.003 | s13 0.005 · s17 0.016 · s29 0.015 | 0.012 ± 0.006 | 0.002 | 0.001 | 0.0 | 25.98 | 0.004 |

n = 229 figuras (sin `cylinder` ni `revolution`; `All` las incluye). Cada semilla es la media de los 3 folds. El modelo sin ajuste es un solo checkpoint.
