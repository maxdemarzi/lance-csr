# Profiling the entity-resolution search with stax (WSL2)

stax (https://stax.bearcove.eu, macOS/Linux only) was built from source in WSL2 Ubuntu 20.04 (`cargo xtask install`)
and run without its root helper after `sysctl kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0` (as root, reset
when WSL restarts). The DBLP-Scholar data and these scripts were copied to `~/erprof` with a Python 3.13 venv.

- `prof_target.py`: the three hot paths of `er_search.py` on DBLP-Scholar, 300 queries each.
- `wsl_profile.sh`: starts `stax-server`, records `python -X perf_jit prof_target.py`, prints threads / top / flame,
  saves the run. Output: `stax_profile.out`.
- `wsl_annotate.sh`: annotates the hottest Lance loop from the saved run.
- `metric_test.py`, `numpy_scan.py`: brute-force latency of the same vectors stored four ways in Lance, and in numpy.

Findings (2026-12-05): raw-sum HDC brute force spends almost all its time in `lance.abi3.so` (stripped, so addresses
only). The hottest loop loads float16 values one 16-bit word at a time (`vpinsrw`), converts with `vcvtph2ps`, recomputes
each reference norm per query (`vfmadd231ps x, x`) and spills its accumulator to the stack every iteration; memcpy
(about 46 s) and `pread` (25 s) show the table being re-read per query. Median per query on 64k x 1024: Lance float16
cosine 165 ms, float16 dot (pre-normalised) 134 ms, float32 cosine 552 ms, float32 dot 362 ms; numpy float32 in memory
43 ms. Lance's brute-force scan runs at about 1 GB/s, about 3x slower than an in-memory scan.
