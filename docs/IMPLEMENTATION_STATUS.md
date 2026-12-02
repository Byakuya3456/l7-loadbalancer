# Implementation Status

**Current Branch:** `feature/baseline-and-model`  
**Current Milestone Completed:** M0 — Baseline, Cleanup & Real ONNX Model Integration  
**Next Milestone:** M1 — Unified Backend Registry  
**Last Updated:** 2026-12-02

| Milestone | Name | Status | Tests | Benchmarks | Notes |
|---|---|---|---|---|---|
| M0 | Baseline, Cleanup & Real ONNX Model | ✅ Done | `config`, `inference`, `proxy` PASS (`CGO_ENABLED=0`) | `RR: 52.6µs`, `AI-Mock: 76.8µs`, `Tokenize: 15.9µs`; ORT INT8 CPU: `202.5ms` | Exported `laya-typed-decisions` (`FP32` + `INT8`), removed dummy MLP, added Go BPE tokenizer + bounded LRU cache + YAML config loader |
| M1 | Unified Backend Registry | ⏳ Pending | — | — | |
| M2 | Health Monitoring & Circuit Breakers | ⏳ Pending | — | — | |
| M3 | Backend Lifecycle & Advanced Routing | ⏳ Pending | — | — | |
| M4 | Static, Docker, DNS & Kubernetes Discovery | ⏳ Pending | — | — | |
| M5 | Security, Admin API & Prometheus | ⏳ Pending | — | — | |
| M6 | AI Operational Intelligence | ⏳ Pending | — | — | |
| M7 | Production Deployment, Docs & Benchmarks | ⏳ Pending | — | — | Will include Grafana k6 simulated load test suite |

## M0 Verification Log (2026-12-02)
- `go vet ./...`: PASS
- `go test ./... -v` (`CGO_ENABLED=0` host): PASS (`config`, `inference`, `proxy`)
- `go test ./... -race`: Skipped on Windows host (`CGO_ENABLED=0`; requires CGO/MinGW or Linux container)
- Python ONNX Verification (`model_pipeline/export_laya_real.py`):
  - `models/laya_typed_decisions.onnx` (FP32): max probability diff `4.53e-06` vs PyTorch across batches 1, 2, 3 (`tol=1e-03`); CPU latency `mean=552.5ms`, `p50=525.2ms`
  - `models/laya_typed_decisions.int8.onnx` (INT8): max probability diff `5.13e-02` vs PyTorch across batches 1, 2, 3 (`tol=1e-01`); CPU latency `mean=202.5ms`, `p50=201.8ms`
- Go Microbenchmarks (`go test -bench=".*" -benchmem -benchtime=500ms ./benchmark`):
  - `BenchmarkRouter_RoundRobin-8`: `52,579 ns/op`, `32,492 B/op`, `65 allocs/op`
  - `BenchmarkRouter_AIMock-8`: `76,771 ns/op`, `45,808 B/op`, `93 allocs/op`
  - `BenchmarkEncodeRequest-8`: `1,155 ns/op`, `592 B/op`, `6 allocs/op`
  - `BenchmarkBuildLayaSequence-8`: `15,916 ns/op`, `9,235 B/op`, `100 allocs/op`
