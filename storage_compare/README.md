# Same LVCU, different graph storage (E1)

Runs the same tests as Parts 1 and 2 on four graph storages:

| storage | driver | notes |
|---|---|---|
| Meerkat | `../lvcu/build/lvcu_meerkat` | the frozen Part 1 binary, unchanged |
| CSR | `../lvcu_csr/build/lvcu_csr` | `merge` (best-case linear update) and `rebuild` (full radix sort) |
| Hornet | `../lvcu_hornet/build/lvcu_hornet` | original library, ported; 5 bugs fixed (see its README) |
| cuSTINGER | `../lvcu_custinger/build/lvcu_custinger` | original library, ported; deletion sweep 2 replaced (see its README) |

Every driver:
- uses the unmodified Part 1 algorithm class and kernels;
- runs the same per-batch sequence and timer placement;
- writes the same CSV columns.

Every storage passes `--verify` (coloring, degrees and full neighbor sets against a host reference) on the small sets and YouTube, and compute-sanitizer is clean.

```bash
REPEATS=3 storage_compare/run_all.sh all      # matrix + Part 2 streams + Hornet --dedup; about 1 hour here
python3 storage_compare/summarize.py          # tables (stdout), figures/*.png, summary.json
```

- `results/<matrix|streams>/<config>/<storage>.<run>.csv` holds the raw runs; `tables.md` has every configuration.
- Hornet `--dedup` runs made before the dedup bug was fixed were discarded; they are not in this repository.

## Results (RTX 3050 Laptop 4 GB, CUDA 13.1, mean of 3 runs, ms per batch)

How to read the tables:
- **update** = graph storage update (delete + insert);
- **LVCU** = ProcessDel + ProcessIns + Resolve;
- **total** = update + LVCU, as in Parts 1 and 2;
- the batch upload is not timed for any storage.

### LiveJournal (4.0M vertices, 34.7M edges), 50% insertions

| changes/batch | Meerkat | CSR merge | CSR rebuild | Hornet | cuSTINGER |
|---|---|---|---|---|---|
| 10K: total | **0.34** | 5.22 | 62.6 | 1.34 | 7.97 |
| 10K: update / LVCU | 0.17 / 0.18 | 5.08 / 0.14 | 62.5 / 0.15 | 1.19 / 0.16 | 7.81 / 0.16 |
| 100K: total | **2.32** | 7.09 | 64.0 | 4.66 | 65.7 |
| 100K: update / LVCU | 1.37 / 0.95 | 6.28 / 0.81 | 63.2 / 0.82 | 3.74 / 0.91 | 64.7 / 1.01 |
| 1M: total | **21.0** | 25.0 | 76.9 | 30.3 | 119.9 |
| 1M: update / LVCU | 12.8 / 8.2 | 17.8 / 7.2 | 69.7 / 7.3 | 21.9 / 8.4 | 111.3 / 8.6 |

### Other graphs and streams (total ms per batch)

| configuration | Meerkat | CSR merge | CSR rebuild | Hornet | cuSTINGER |
|---|---|---|---|---|---|
| YouTube 100K, 50% | **2.32** | 2.62 | 7.64 | 5.08 | 17.5 |
| roadNet-CA 100K, 50% | **2.03** | 2.95 | 8.11 | 6.23 | 33.3 |
| lj_del (30 × 1M deletions) | **22.5** | 27.4 | 59.6 | 32.4 | 37.5 |
| lj_mix (30 × 1M, 50/50) | **21.0** | 25.1 | 76.8 | 28.9 | 136.0 |
| yt_del (25 × 100K deletions) | 2.67 | **2.38** | 5.75 | 4.61 | 4.64 |
| yt_mix (30 × 100K, 50/50) | **2.33** | 2.54 | 7.46 | 5.09 | 16.3 |

### GPU memory of the graph after the initial build (MiB)

| graph | Meerkat (pool + graph) | CSR merge | CSR rebuild | Hornet | cuSTINGER |
|---|---|---|---|---|---|
| YouTube | 1,318 | 66 | 170 | 540 | 196 |
| roadNet-CA | 1,470 | 76 | 172 | 200 | 296 |
| LiveJournal | 2,146 | 392 | 1,578 | 784 | 890 |

Notes on the memory table:
- Meerkat's figure includes its slab pool, which is reserved up front (about 1 GB here).
- CSR rebuild keeps its 64-bit sort buffers.
- E3 in `../explore_experiment` breaks this down per stored edge and tracks it over the update streams.

## What this shows

1. **The update decides the batch time, not the algorithm.**
   - LVCU's kernels take nearly the same time on every storage (LiveJournal 100K: 0.81–1.01 ms).
   - The graph update ranges from 1.4 ms (Meerkat) to 65 ms (cuSTINGER, CSR rebuild).
2. **Meerkat is fastest end to end** in every configuration but one.
   - Its advantage is largest for small batches: 15× over CSR merge and 4× over Hornet at 10K changes on LiveJournal.
   - Nothing moves on an update: a tombstone on delete, a free slot on insert.
3. **Contiguous storage reads faster.**
   - Meerkat's LVCU kernels take 17% (LiveJournal) to 60% (YouTube) longer than CSR's, at 100K changes per batch.
   - After long deletion streams Meerkat's kernels slow down further (yt_del: 1.65 vs 0.64 ms). That is the one configuration where CSR merge wins end to end.
4. **CSR pays a full-graph copy per batch.**
   - Even best case, that is 5 ms on LiveJournal for any batch size.
   - Rebuilding it the way a static library needs costs 62 ms.
5. **cuSTINGER's host-side reallocation dominates.**
   - Once any vertex outgrows its array, every batch copies the 4M-entry vertex table to the host and back: 60–130 ms per batch on LiveJournal.
6. **Memory runs the other way.** CSR is the smallest (392 MiB for LiveJournal), then Hornet (784) and cuSTINGER (890). Meerkat needs 2,146 MiB, about half of it the pre-reserved slab pool.
7. **Colors do not depend on the storage.** Colors in use at the end agree within run-to-run noise (LiveJournal 100K/50%: 259–263 on all five).
