# `bench/` — Measurement harness

Performance/measurement harness for the Yelp ML Platform. Four scripts measure
three distinct layers of the stack, plus a shared provenance helper. Every
script embeds full hardware + software provenance (`sysinfo.py`) in its JSON
output so each measurement is reproducible and attributable to a machine + git
commit.

All commands below assume the project virtualenv at `.venv/bin/python` and that
you run them from the **project root** (`yelp-ml-platform/`).

| Script | Layer measured | HTTP? | Spark? |
|---|---|---|---|
| `load_test.py` | **Full request path** (HTTP + FastAPI + Spark inference) | yes | yes (per request, in the server) |
| `latency_inference_only.py` | **Inference only** (model `transform`, single thread) | no | yes (in-process) |
| `pipeline_throughput.py` | **Data pipeline** (batch ETL / aggregation rows/sec) | no | yes (in-process) |
| `sysinfo.py` | provenance + shared percentile helper | no | no |

Results are written to `bench/results/` (created automatically).

---

## Percentiles & timing — conventions

- **Latency** is reported as **p50 / p95 / p99** (and `max`, `mean`) in
  **milliseconds**.
- Percentiles use the **nearest-rank** method (no interpolation): for `n`
  sorted samples and percentile `p`, the value at 1-based rank
  `ceil(p/100 * n)` (clamped to `[1, n]`). Implemented once in
  `sysinfo.py::percentile` and shared by all scripts, so every number across
  the harness is computed identically. Nearest-rank is used in preference to
  `statistics.quantiles` to avoid its exclusive-interpolation behavior on small
  samples.
- All timing uses `time.perf_counter()` (monotonic, high-resolution).
- **Throughput** in `load_test.py` is **sustained _successful_ requests/sec**
  over the measurement window at a stated concurrency (warmup excluded).

---

## 1. `load_test.py` — full request path (HTTP + Spark inference)

Async concurrent HTTP load driver (`httpx.AsyncClient`). It runs a fixed pool
of `N` persistent worker coroutines, each looping `send → record latency →
repeat` for the duration — this sustains exactly `N` requests **in flight**
(true concurrency), not batches. A warmup window runs first and is **not**
counted. The httpx connection pool is sized to the concurrency level so the
client never serializes behind a too-small keepalive pool.

**Prerequisite:** the API server must already be running and reachable
(default `http://localhost:8000`). Start it with the repo's `./scripts/run_api.sh`.

```bash
# Default: concurrency 8, 30s measure, 5s warmup, POST /predict/sentiment
.venv/bin/python bench/load_test.py

# Latency-under-load curve: sweep several concurrency levels (comma list)
.venv/bin/python bench/load_test.py --concurrency 1,4,8,16,32 --duration-seconds 20 --warmup-seconds 5

# Hit a different endpoint (GET /health is auto-detected as a GET; no JSON body)
.venv/bin/python bench/load_test.py --endpoint /health --concurrency 16

# Point at a remote host
.venv/bin/python bench/load_test.py --host http://my-server:8000
```

**Arguments** (all also settable via env vars in parentheses):

| Arg | Default | Meaning |
|---|---|---|
| `--host` | `http://localhost:8000` (`BENCH_HOST`) | API base URL |
| `--concurrency` | `8` (`BENCH_CONCURRENCY`) | int **or** comma list (`1,4,8,16,32`) → one row per level |
| `--duration-seconds` | `30` (`BENCH_DURATION`) | measurement window per level |
| `--warmup-seconds` | `5` (`BENCH_WARMUP`) | un-counted warmup per level |
| `--endpoint` | `/predict/sentiment` (`BENCH_ENDPOINT`) | `/predict/sentiment` → POST `{"text": ...}`; everything else → GET. `/business/info` is **not** a supported target (it needs a `{"business_id": ...}` body this driver doesn't generate). |
| `--output` | `bench/results/load_test_<ts>.json` | JSON results path |

**Output fields** (per concurrency level, in `results[]`):

| Field | Meaning |
|---|---|
| `concurrency` | number of in-flight workers for this level |
| `measured_window_s` | actual wall time of the counted window |
| `total_requests` | successful + errored requests issued in the window |
| `successful_requests` | HTTP 2xx responses |
| `error_count` | non-2xx + transport exceptions (`errors_sample` shows up to 5) |
| `throughput_req_per_s` | `successful_requests / measured_window_s` (sustained) |
| `latency_ms.{p50,p95,p99,max,mean}` | per-request wall latency, successful requests only |

Labeled **FULL REQUEST PATH** in the printed summary and JSON `measures` field.
Handles **Ctrl-C** cleanly: workers stop, partial results are summarized and
written.

---

## 2. `latency_inference_only.py` — inference only (no HTTP)

Measures model inference latency **in-process**, bypassing HTTP/FastAPI. It
imports `ModelService`, builds a real `SparkSession` via `get_spark_session()`,
loads the sentiment model **the same way serving does** (`ModelService.
load_sentiment_model()` — so it uses the service's own path logic, not a
hardcoded path), warms up, then times `N` sequential `predict_sentiment(text)`
calls. Single-threaded: throughput is calls/sec on one thread — a clean lower
bound to compare against `load_test.py`'s concurrent full-path numbers.

If the sentiment model is not present yet, it prints a clear message and exits
(code 2) instead of crashing.

```bash
# Default: 500 timed calls, 20 warmup calls
.venv/bin/python bench/latency_inference_only.py

# Custom counts
.venv/bin/python bench/latency_inference_only.py --num-calls 1000 --warmup 50
```

| Arg | Default | Meaning |
|---|---|---|
| `--num-calls` | `500` (`BENCH_NUM_CALLS`) | timed sequential predict calls |
| `--warmup` | `20` (`BENCH_WARMUP_CALLS`) | un-counted warmup calls (JIT / Spark codegen) |
| `--output` | `bench/results/inference_only_<ts>.json` | JSON results path |

**Output fields:** `num_calls`, `warmup_calls`,
`single_thread_throughput_calls_per_s`, `total_wall_s`,
`latency_ms.{p50,p95,p99,max,mean}`, plus `model_path` and `sysinfo`.

Labeled **INFERENCE-ONLY (no HTTP)**.

---

## 3. `pipeline_throughput.py` — data pipeline (rows/sec)

Measures Spark **batch** data-pipeline throughput. Counts input rows in a
separate (untimed) pass, then times a representative transform and computes
`rows/sec = input_row_count / elapsed_seconds`. Spark is lazy, so the timed
region always ends with a **terminal action**: `--op etl` ends with
`.write.parquet()`; `--op filter` ends with `.collect()`. The script logs the
Spark config **actually in effect** (read from the live `SparkContext`, which
may differ from what was requested if a JVM preexists) plus machine info.

```bash
# Aggregation/filter op on the bundled sample reviews
.venv/bin/python bench/pipeline_throughput.py \
    --input data/processed/arizona_reviews_sample.parquet --op filter

# ETL op (read -> select/cast -> write parquet). Output defaults UNDER bench/.
.venv/bin/python bench/pipeline_throughput.py \
    --input data/processed/arizona_reviews_sample.parquet --op etl

# Read newline-delimited JSON instead (auto-detected by extension)
.venv/bin/python bench/pipeline_throughput.py \
    --input data/raw/yelp_academic_dataset_review.json --op etl
```

| Arg | Default | Meaning |
|---|---|---|
| `--input` | _(required)_ | reviews `.json`/`.ndjson`/`.jsonl` or parquet dir/file |
| `--op` | `etl` | `etl` = read→select/cast→write parquet; `filter` = read→filter(stars≥4)→groupBy→count→collect |
| `--output` | temp dir under `bench/results/` (auto-deleted) | ETL parquet output. **Never** defaults into `data/` |
| `--json-output` | `bench/results/pipeline_<op>_<ts>.json` | results JSON path |

**Output fields:** `input_format`, `input_row_count`, `elapsed_seconds`,
`rows_per_second`, `operation` (op-specific detail), and `spark_runtime_config`
(`master`, `default_parallelism`, `driver_memory`, `executor_memory`,
`sql_shuffle_partitions`, `adaptive_enabled`, `serializer`, `app_id`), plus
`machine` and `sysinfo`.

> Note: for `--op etl`, the default output parquet is written to a temp path
> under `bench/results/` and **deleted after** measuring (the write still
> happens, so the timing is real). Pass `--output <dir>` to keep it. The
> harness never writes into `data/processed/`.

---

## 4. `sysinfo.py` — provenance + shared percentile helper

Tiny, cheap-to-import helper. `collect_sysinfo()` returns hardware + software
provenance — `os.cpu_count()`, total RAM (sysctl on macOS / `sysconf` on
Linux), platform, Python version, PySpark version, Java version (parsed from
`java -version`, which prints to **stderr**), and the current git commit
(`git rev-parse HEAD`, run with cwd pinned to the project root). It does **not**
start a SparkSession. It also exports the shared `percentile()` /
`latency_stats_ms()` used by the other scripts.

```bash
# Print the provenance block for this machine
.venv/bin/python bench/sysinfo.py
```

Every other script embeds `collect_sysinfo()` output under a `sysinfo` key in
its JSON, so each measurement carries its full machine + version context.

---

## Typical full run

```bash
# 1. provenance sanity check
.venv/bin/python bench/sysinfo.py

# 2. inference-only baseline (no server needed)
.venv/bin/python bench/latency_inference_only.py

# 3. pipeline throughput (no server needed)
.venv/bin/python bench/pipeline_throughput.py \
    --input data/processed/arizona_reviews_sample.parquet --op filter

# 4. start the API server in another shell, then load-test the full path
#    (in shell A)   ./scripts/run_api.sh
#    (in shell B)
.venv/bin/python bench/load_test.py --concurrency 1,4,8,16,32 --duration-seconds 20
```
