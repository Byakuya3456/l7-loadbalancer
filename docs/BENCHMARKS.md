# Benchmark Report

All performance figures below were directly measured on Windows (`amd64`, `AMD Ryzen 5 7235HS`, `Go 1.27.1`, `CGO_ENABLED=0` for Go HTTP proxy runs) and Python `3.13` (`onnxruntime 1.26.0` CPUExecutionProvider for real `laya-typed-decisions` ONNX runs).

---

## 1. Real Laya ONNX Model Benchmarks (CPU, `onnxruntime 1.26.0`)

Measured by `model_pipeline/export_laya_real.py` on `laya-typed-decisions` (ModernBERT-large 421M + 2-layer decision head, `seq_len=64`, 3 candidate schemas):

| Model Artifact | Precision | Max Prob Diff vs PyTorch | Mean Latency (CPU) | p50 Latency (CPU) |
|---|---|---|---|---|
| `models/laya_typed_decisions.onnx` | FP32 | `4.53e-06` (batch 1–3) | `552.5 ms` | `525.2 ms` |
| `models/laya_typed_decisions.int8.onnx` | INT8 (`MatMul` dynamic) | `5.13e-02` (batch 1–3) | `202.5 ms` | `201.8 ms` |

> **Operational Note:** Because uncached 421M-parameter ModernBERT-large CPU inference takes ~202 ms (exceeding the default `10ms` `InferenceTimeout`), repeated identical request signatures hit the bounded LRU `inferenceCache` (~1 µs), while uncached requests exceeding `InferenceTimeout` fall back deterministically to the configured algorithm (`round_robin`, `weighted`, `least_connections`, or `capacity`). Deployments requiring low-latency uncached real ONNX inference should run on GPU/CGO or increase `ai.timeout`.

---

## 2. Grafana k6 Simulated Load Tests (Full v2 Platform)

Measured with `k6 run benchmark/k6_test.js` (`30 VUs`, `10s` per mode, `CGO_ENABLED=0` mock inference mode, 2 live `dummy_backend` HTTP servers + `quarantine` WAF bucket, Registry + HealthMonitor + Security Engine + Prometheus + Management API active):

| Mode | Throughput (RPS) | Total Reqs (10s) | p50 Latency | p95 Latency | p99 Latency | Goroutines | Heap Alloc | Notes |
|---|---|---|---|---|---|---|---|---|
| Pure Round-Robin (`-ai=false`) | `4,582.90 req/s` | `45,863` | `4.26 ms` | `14.10 ms` | `25.52 ms` | `94` | `8.07 MB` | `30,576` 2xx + `15,287` 403 (`quarantine` selected by RR every 3rd request) |
| Complete Platform + AI (`-ai=true`, 10s) | `8,723.44 req/s` | `87,290` | `2.36 ms` | `7.94 ms` | `12.51 ms` | `76` | `5.28 MB` | `100.00%` check pass (`36,138` 2xx proxied + `51,152` AI WAF 403 drops; `0` timeouts/errors) |
| Complete Platform + AI (`-ai=true`, 20s Dashboard) | `7,332.86 req/s` | `146,703` | `2.93 ms` | `9.72 ms` | `14.98 ms` | `—` | `—` | `100.00%` check pass (`60,642` 2xx proxied + `86,061` AI WAF 403 drops; `0` timeouts/errors) |

### Grafana k6 Web Dashboard Visuals (20s AI + WAF Run)

![k6 v2 Overview](../assets/k6_v2_overview.png)
![k6 v2 VUs and Transfer Rate](../assets/k6_v2_vus_transfer.png)
![k6 v2 Timings](../assets/k6_v2_timings.png)
![k6 v2 Summary](../assets/k6_v2_summary.png)

---

## 3. Go Microbenchmarks Across Milestones (`benchmark/baseline_bench_test.go`)

Command: `go test -bench=".*" -benchmem -benchtime=500ms ./benchmark`

| Milestone | `BenchmarkRouter_RoundRobin` | `BenchmarkRouter_AIMock` | `BenchmarkEncodeRequest` | `BenchmarkBuildLayaSequence` | `BenchmarkRouter_Registry20Backends` |
|---|---|---|---|---|---|
| M0 (Baseline + Tokenizer) | `52,579 ns/op` (`32.5 KB`, `65 allocs`) | `76,771 ns/op` (`45.8 KB`, `93 allocs`) | `1,155 ns/op` (`592 B`, `6 allocs`) | `15,916 ns/op` (`9.2 KB`, `100 allocs`) | — |
| M1 (+ Unified Registry) | `80,601 ns/op` (`32.5 KB`, `65 allocs`) | `77,359 ns/op` (`46.1 KB`, `97 allocs`) | `1,321 ns/op` (`592 B`, `6 allocs`) | `14,633 ns/op` (`9.2 KB`, `100 allocs`) | — |
| M2 (+ Health & Breakers) | `62,418 ns/op` (`37.3 KB`, `66 allocs`) | `99,323 ns/op` (`53.8 KB`, `99 allocs`) | `1,050 ns/op` (`592 B`, `6 allocs`) | `14,982 ns/op` (`9.2 KB`, `100 allocs`) | — |
| M3 (+ Lifecycle & Routing) | `101,006 ns/op` (`37.1 KB`, `69 allocs`) | `105,551 ns/op` (`54.0 KB`, `102 allocs`) | `1,065 ns/op` (`592 B`, `6 allocs`) | `15,587 ns/op` (`9.2 KB`, `100 allocs`) | — |
| M4 (+ Discovery Support) | `174,451 ns/op` (`36.3 KB`, `69 allocs`) | `110,642 ns/op` (`54.0 KB`, `102 allocs`) | `979 ns/op` (`592 B`, `6 allocs`) | `15,522 ns/op` (`9.2 KB`, `100 allocs`) | — |
| M5 (+ Security & Prometheus) | `73,665 ns/op` (`38.0 KB`, `81 allocs`) | `109,035 ns/op` (`54.8 KB`, `117 allocs`) | `987 ns/op` (`592 B`, `6 allocs`) | `15,056 ns/op` (`9.2 KB`, `100 allocs`) | — |
| M6 (+ Operational Intel) | `73,299 ns/op` (`38.0 KB`, `81 allocs`) | `106,827 ns/op` (`54.7 KB`, `117 allocs`) | `1,154 ns/op` (`592 B`, `6 allocs`) | `15,052 ns/op` (`9.2 KB`, `100 allocs`) | — |
| M7 (Final Complete System) | `74,853 ns/op` (`37.9 KB`, `81 allocs`) | `109,302 ns/op` (`54.7 KB`, `117 allocs`) | `981.1 ns/op` (`592 B`, `6 allocs`) | `17,512 ns/op` (`9.2 KB`, `100 allocs`) | `103,473 ns/op` (`51.3 KB`, `124 allocs`) |
