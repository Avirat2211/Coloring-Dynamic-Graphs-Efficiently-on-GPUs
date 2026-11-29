
### E2 livejournal: LVCU against recoloring from scratch, 50% insertions (ms per batch, mean of runs)

| changes/batch | CSR update | LVCU kernels | static recolor | paper's view: static / LVCU | end to end on CSR: (update+static) / (update+LVCU) | best dynamic pipeline | best recompute pipeline | end to end, best of each |
|---|---|---|---|---|---|---|---|---|
| 1K | 4.91 | 0.07 | 67.73 | 910.9x | 14.6x | 0.20 (Meerkat) | 72.63 (CSR (merge)) | 371.2x |
| 10K | 5.06 | 0.14 | 67.47 | 470.9x | 13.9x | 0.35 (Meerkat) | 72.53 (CSR (merge)) | 208.7x |
| 100K | 6.26 | 0.81 | 67.34 | 83.5x | 10.4x | 2.31 (Meerkat) | 73.61 (CSR (merge)) | 31.8x |
| 1M | 17.81 | 7.24 | 72.82 | 10.1x | 3.6x | 21.03 (Meerkat) | 90.62 (CSR (merge)) | 4.3x |
| 3M | 40.02 | 21.84 | 84.74 | 3.9x | 2.0x | 61.86 (CSR (merge)) | 124.77 (CSR (merge)) | 2.0x |

All pipelines, ms per batch (update + LVCU | update + static recolor):

| changes/batch | Meerkat | CSR (merge) | CSR (rebuild) | Hornet | cuSTINGER |
|---|---|---|---|---|---|
| 1K | 0.20 / 83.11 | 4.98 / 72.63 | 62.46 / 130.32 | 0.73 / 73.08 | 0.54 / 76.30 |
| 10K | 0.35 / 82.62 | 5.21 / 72.53 | 62.64 / 130.19 | 1.23 / 72.80 | 7.69 / 82.71 |
| 100K | 2.31 / 82.93 | 7.07 / 73.61 | 63.97 / 130.67 | 4.49 / 75.42 | 62.38 / 137.30 |
| 1M | 21.03 / 97.67 | 25.04 / 90.62 | 76.92 / 142.70 | 30.60 / 100.62 | 120.41 / 193.42 |
| 3M | 62.28 / 133.34 | 61.86 / 124.77 | 105.96 / 168.96 | 76.14 / 140.77 | 266.87 / 330.26 |

figure: explore_experiment/figures/e2_hidden_cost_livejournal.png

### E2 youtube: LVCU against recoloring from scratch, 50% insertions (ms per batch, mean of runs)

| changes/batch | CSR update | LVCU kernels | static recolor | paper's view: static / LVCU | end to end on CSR: (update+static) / (update+LVCU) | best dynamic pipeline | best recompute pipeline | end to end, best of each |
|---|---|---|---|---|---|---|---|---|
| 1K | 1.07 | 0.09 | 7.30 | 83.7x | 7.2x | 0.22 (Meerkat) | 8.38 (CSR (merge)) | 37.7x |
| 10K | 1.15 | 0.15 | 7.37 | 50.8x | 6.6x | 0.43 (Meerkat) | 8.52 (CSR (merge)) | 19.6x |
| 100K | 1.92 | 0.65 | 7.71 | 11.8x | 3.7x | 2.27 (Meerkat) | 9.63 (CSR (merge)) | 4.2x |
| 1M | 10.17 | 5.40 | 10.12 | 1.9x | 1.3x | 15.58 (CSR (merge)) | 20.30 (CSR (merge)) | 1.3x |

All pipelines, ms per batch (update + LVCU | update + static recolor):

| changes/batch | Meerkat | CSR (merge) | CSR (rebuild) | Hornet | cuSTINGER |
|---|---|---|---|---|---|
| 1K | 0.22 / 11.59 | 1.16 / 8.38 | 6.42 / 13.66 | 0.75 / 8.88 | 1.03 / 10.40 |
| 10K | 0.43 / 11.61 | 1.29 / 8.52 | 6.51 / 13.74 | 1.36 / 9.45 | 7.25 / 16.60 |
| 100K | 2.27 / 13.00 | 2.57 / 9.63 | 7.47 / 14.57 | 5.05 / 13.16 | 17.32 / 26.62 |
| 1M | 18.99 / 24.80 | 15.58 / 20.30 | 17.37 / 22.08 | 34.31 / 39.39 | 57.82 / 62.53 |

figure: explore_experiment/figures/e2_hidden_cost_youtube.png

### E3 dense_mix: full neighbor scan, ms (one warp per vertex reads every neighbor's color), and relative to CSR on the same graph

| storage | graph MiB after build | GPU MiB at end (whole process) | scan ms before | scan ms at end | vs CSR before | vs CSR at end |
|---|---|---|---|---|---|---|
| Meerkat | 1064 | 1156 | 0.04 | 0.06 | 1.42x | 1.97x |
| CSR (merge) | 6 | 100 | 0.03 | 0.03 | 1.00x | 1.00x |
| Hornet | 34 | 162 | 0.03 | 0.03 | 0.94x | 1.06x |
| cuSTINGER | 14 | 106 | 0.04 | 0.04 | 1.19x | 1.45x |

figure: explore_experiment/figures/e3_read_path_dense_mix.png

### E3 lj_del: full neighbor scan, ms (one warp per vertex reads every neighbor's color), and relative to CSR on the same graph

| storage | graph MiB after build | GPU MiB at end (whole process) | scan ms before | scan ms at end | vs CSR before | vs CSR at end |
|---|---|---|---|---|---|---|
| Meerkat | 2146 | 2400 | 18.06 | 12.06 | 1.33x | 1.88x |
| CSR (merge) | 392 | 928 | 13.54 | 6.43 | 1.00x | 1.00x |
| Hornet | 784 | 1248 | 14.89 | 7.71 | 1.10x | 1.20x |
| cuSTINGER | 890 | 1190 | 16.84 | 8.73 | 1.24x | 1.36x |

figure: explore_experiment/figures/e3_read_path_lj_del.png

### E3 lj_mix: full neighbor scan, ms (one warp per vertex reads every neighbor's color), and relative to CSR on the same graph

| storage | graph MiB after build | GPU MiB at end (whole process) | scan ms before | scan ms at end | vs CSR before | vs CSR at end |
|---|---|---|---|---|---|---|
| Meerkat | 2146 | 2400 | 18.06 | 25.93 | 1.33x | 1.18x |
| CSR (merge) | 392 | 968 | 13.54 | 22.03 | 1.00x | 1.00x |
| Hornet | 784 | 1224 | 14.89 | 24.26 | 1.10x | 1.10x |
| cuSTINGER | 890 | 1302 | 16.14 | 24.74 | 1.19x | 1.12x |

figure: explore_experiment/figures/e3_read_path_lj_mix.png

### E4 lj_hub_del (mean of runs; ms per batch)

| storage | graph update ms | LVCU ms | total ms | max graph-update batch ms | GPU MiB start -> end | colors in use | fresh | neighbors/us at end |
|---|---|---|---|---|---|---|---|---|
| Meerkat | 10.39 | 12.35 | 22.74 | 10.88 | 2400 -> 2400 | 75.5 | 64.5 | 3020 |
| CSR (merge) | 19.51 | 7.39 | 26.90 | 20.74 | 928 -> 928 | 72.5 | 64.0 | 4192 |
| Hornet | 11.09 | 11.47 | 22.57 | 12.84 | 1248 -> 1280 | 75.0 | 64.0 | 3699 |
| cuSTINGER | 31.77 | 11.98 | 43.75 | 45.11 | 1190 -> 1190 | 75.5 | 64.0 | 3421 |

### E4 lj_hub_ins (mean of runs; ms per batch)

| storage | graph update ms | LVCU ms | total ms | max graph-update batch ms | GPU MiB start -> end | colors in use | fresh | neighbors/us at end |
|---|---|---|---|---|---|---|---|---|
| Meerkat | 14.24 | 3.12 | 17.36 | 14.29 | 2400 -> 2400 | 346.5 | 339.0 | 3348 |
| CSR (merge) | 15.02 | 2.93 | 17.94 | 16.22 | 1000 -> 1136 | 342.5 | 336.0 | 3903 |
| Hornet | 15.15 | 3.13 | 18.28 | 19.41 | 1232 -> 1328 | 345.0 | 338.0 | 3611 |
| cuSTINGER | 148.03 | 3.15 | 151.18 | 196.45 | 1188 -> 1256 | 345.0 | 337.5 | 3517 |

### E4 lj_hub_mix (mean of runs; ms per batch)

| storage | graph update ms | LVCU ms | total ms | max graph-update batch ms | GPU MiB start -> end | colors in use | fresh | neighbors/us at end |
|---|---|---|---|---|---|---|---|---|
| Meerkat | 12.22 | 7.72 | 19.94 | 12.31 | 2400 -> 2400 | 104.0 | 90.5 | 3269 |
| CSR (merge) | 17.41 | 4.84 | 22.26 | 17.72 | 968 -> 968 | 102.5 | 91.0 | 4067 |
| Hornet | 15.90 | 6.86 | 22.76 | 16.53 | 1160 -> 1192 | 102.5 | 91.0 | 3695 |
| cuSTINGER | 110.47 | 7.02 | 117.49 | 120.84 | 1190 -> 1202 | 105.0 | 90.5 | 3565 |

### E4 yt_hub_del (mean of runs; ms per batch)

| storage | graph update ms | LVCU ms | total ms | max graph-update batch ms | GPU MiB start -> end | colors in use | fresh | neighbors/us at end |
|---|---|---|---|---|---|---|---|---|
| Meerkat | 0.90 | 1.50 | 2.39 | 0.91 | 1464 -> 1464 | 38.5 | 25.5 | 1204 |
| CSR (merge) | 1.84 | 0.54 | 2.39 | 2.12 | 238 -> 238 | 39.5 | 27.0 | 2005 |
| Hornet | 2.66 | 0.65 | 3.32 | 3.52 | 712 -> 712 | 39.5 | 25.5 | 1708 |
| cuSTINGER | 5.18 | 0.72 | 5.90 | 7.10 | 348 -> 348 | 39.0 | 25.5 | 1463 |

### E4 yt_hub_ins (mean of runs; ms per batch)

| storage | graph update ms | LVCU ms | total ms | max graph-update batch ms | GPU MiB start -> end | colors in use | fresh | neighbors/us at end |
|---|---|---|---|---|---|---|---|---|
| Meerkat | 1.35 | 0.73 | 2.09 | 1.36 | 1464 -> 1464 | 48.0 | 48.5 | 2146 |
| CSR (merge) | 2.36 | 0.45 | 2.80 | 2.57 | 244 -> 258 | 48.5 | 50.0 | 3355 |
| Hornet | 3.43 | 0.48 | 3.92 | 4.22 | 710 -> 742 | 51.0 | 51.5 | 2752 |
| cuSTINGER | 18.91 | 0.49 | 19.40 | 23.09 | 348 -> 348 | 49.5 | 49.0 | 2465 |

### E4 yt_hub_mix (mean of runs; ms per batch)

| storage | graph update ms | LVCU ms | total ms | max graph-update batch ms | GPU MiB start -> end | colors in use | fresh | neighbors/us at end |
|---|---|---|---|---|---|---|---|---|
| Meerkat | 1.17 | 0.99 | 2.16 | 1.18 | 1464 -> 1464 | 44.0 | 34.5 | 1906 |
| CSR (merge) | 2.31 | 0.52 | 2.83 | 2.53 | 242 -> 242 | 46.5 | 38.0 | 2639 |
| Hornet | 3.40 | 0.60 | 4.00 | 4.01 | 700 -> 700 | 46.5 | 38.5 | 2065 |
| cuSTINGER | 18.25 | 0.61 | 18.86 | 25.09 | 348 -> 348 | 45.0 | 37.5 | 1998 |

### E4 color compaction on lj_hub_del (Part 2 binary, Meerkat)

| color trigger | compactions | colors in use | max+1 | fresh | max degree start -> end | edges start -> end | color ms/batch | total ms/batch |
|---|---|---|---|---|---|---|---|---|
| none | 0.0 | 75.0 | 82.0 | 64.0 | 13160 -> 1669 | 33681189 -> 24681189 | 0.00 | 22.73 |
| maxdeg | 3.0 | 64.0 | 64.0 | 64.5 | 13160 -> 1669 | 33681189 -> 24681189 | 7.80 | 30.55 |
| avgdeg | 0.0 | 74.0 | 85.0 | 65.5 | 13160 -> 1669 | 33681189 -> 24681189 | 0.00 | 22.73 |

### E4 color compaction on yt_hub_del (Part 2 binary, Meerkat)

| color trigger | compactions | colors in use | max+1 | fresh | max degree start -> end | edges start -> end | color ms/batch | total ms/batch |
|---|---|---|---|---|---|---|---|---|
| none | 0.0 | 38.5 | 42.0 | 25.0 | 27159 -> 13450 | 2887624 -> 1987624 | 0.00 | 2.26 |
| maxdeg | 1.0 | 35.0 | 35.0 | 24.5 | 27159 -> 13450 | 2887624 -> 1987624 | 1.06 | 3.68 |
| avgdeg | 0.0 | 37.5 | 41.5 | 25.0 | 27159 -> 13450 | 2887624 -> 1987624 | 0.00 | 2.30 |

figure: explore_experiment/figures/e4_skewed_update.png

### E5 livejournal_1000000_50 (CSR merge; ms per batch, mean of runs)

| variant | ProcessDel | ProcessIns | Resolve | LVCU total | vs ours | graph update | rounds | colors in use |
|---|---|---|---|---|---|---|---|---|
| warp per vertex, device memory (ours) | 4.84 | 1.56 | 0.83 | 7.23 | 1.00x | 17.82 | 2.0 | 171.7 |
| thread per vertex, device memory | 4.75 | 1.59 | 2.02 | 8.36 | 1.16x | 17.82 | 2.2 | 170.7 |
| warp per vertex, unified memory | 4.85 | 1.56 | 0.83 | 7.23 | 1.00x | 18.81 | 2.0 | 174.3 |
| warp, unified memory + prefetch | 4.85 | 1.56 | 0.84 | 7.24 | 1.00x | 19.40 | 2.0 | 173.0 |
| thread per vertex, unified memory (closest to the paper) | 4.72 | 1.60 | 1.98 | 8.30 | 1.15x | 18.79 | 2.2 | 167.0 |

### E5 livejournal_100000_50 (CSR merge; ms per batch, mean of runs)

| variant | ProcessDel | ProcessIns | Resolve | LVCU total | vs ours | graph update | rounds | colors in use |
|---|---|---|---|---|---|---|---|---|
| warp per vertex, device memory (ours) | 0.50 | 0.19 | 0.12 | 0.81 | 1.00x | 6.26 | 1.7 | 259.0 |
| thread per vertex, device memory | 0.83 | 0.22 | 0.66 | 1.70 | 2.10x | 6.26 | 2.0 | 262.3 |
| warp per vertex, unified memory | 0.50 | 0.19 | 0.12 | 0.81 | 1.01x | 7.25 | 1.8 | 258.7 |
| warp, unified memory + prefetch | 0.50 | 0.19 | 0.12 | 0.81 | 1.00x | 7.75 | 1.9 | 260.0 |
| thread per vertex, unified memory (closest to the paper) | 0.77 | 0.21 | 0.65 | 1.63 | 2.02x | 7.28 | 2.0 | 258.3 |

### E5 youtube_100000_50 (CSR merge; ms per batch, mean of runs)

| variant | ProcessDel | ProcessIns | Resolve | LVCU total | vs ours | graph update | rounds | colors in use |
|---|---|---|---|---|---|---|---|---|
| warp per vertex, device memory (ours) | 0.28 | 0.24 | 0.14 | 0.66 | 1.00x | 1.92 | 2.0 | 47.0 |
| thread per vertex, device memory | 0.83 | 0.21 | 1.11 | 2.15 | 3.28x | 1.92 | 2.1 | 57.0 |
| warp per vertex, unified memory | 0.27 | 0.24 | 0.13 | 0.65 | 0.99x | 2.11 | 2.0 | 46.7 |
| warp, unified memory + prefetch | 0.27 | 0.24 | 0.14 | 0.65 | 0.99x | 2.35 | 2.0 | 47.3 |
| thread per vertex, unified memory (closest to the paper) | 1.00 | 0.21 | 1.28 | 2.49 | 3.79x | 2.08 | 2.2 | 57.0 |

figure: explore_experiment/figures/e5_mapping_memory.png
