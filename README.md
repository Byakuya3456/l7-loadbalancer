# L7 Load Balancer — Hybrid Intelligent L7 Traffic Management Platform

A standalone, discovery-driven Layer 7 reverse proxy and intelligent traffic management platform written in Go, preserving embedded **ONNX Runtime** inference for **Laya Typed Decisions** routing and AI WAF interception alongside deterministic routing, health monitoring, circuit breakers, service discovery, security policies, Prometheus observability, and operational intelligence.

---

## Architecture

![Hybrid L7 Platform Architecture](assets/architecture_v2.png)

---

## Core Capabilities

- **Standalone Reverse Proxy:** Runs as a single Go binary with zero external control-plane dependencies; Kubernetes, Docker, and DNS discovery are optional.
- **Real ONNX Laya Decision Engine (`inference/`):**
  - Supports the exported `laya-typed-decisions` (`ModernBERT-large` + 2-layer head) ONNX schema (`models/laya_typed_decisions.int8.onnx`) with a pure-Go Byte-Level BPE tokenizer (`inference/tokenizer.go`), plus legacy 64-float ONNX schemas and deterministic mock fallback (`!cgo`).
  - Bounded worker pool (`reqCh`), bounded LRU TTL cache, temperature-calibrated softmax, confidence gating (`0.85`), and `quarantine` `403 Forbidden` AI WAF interception.
- **Unified Backend Registry (`backend/`):**
  - Lock-free request-path reads via `atomic.Pointer[BackendSnapshot]`.
  - Separates provider configuration, observed health, administrative state (`ENABLED` / `DISABLED` / `DRAINING`), and effective eligibility.
  - Supports >15 backends while enforcing the <=15 candidate cap for Laya ONNX via `backend.SelectCandidates`.
- **Health & Lifecycle (`backend/`):**
  - Bounded active HTTP probing + rolling-window passive error/latency tracking.
  - Per-backend `CLOSED` / `OPEN` / `HALF_OPEN` circuit breakers.
  - Graceful connection draining with separate tracking for hijacked/WebSocket connections.
- **Routing Engine (`routing/`):**
  - 9-step routing pipeline supporting `ai`, `round_robin`, `weighted` (smooth WRR), `least_connections`, `capacity`, bounded `client_ip`/`cookie` session affinity, and region/zone topology awareness.
  - AI never overrides backend health, circuit breakers, admin disablement, connection limits, or security policies.
- **Service Discovery (`discovery/`):**
  - `static` (YAML file watcher + manual reload)
  - `docker` (official Docker Go SDK with opt-in `l7lb.enable=true` labels and daemon reconnect resilience)
  - `dns` (`A`, `AAAA`, `SRV` with stale-record retention on transient DNS failures)
  - `kubernetes` (`discovery.k8s.io/v1` `EndpointSlice` list/watch with `resourceVersion` and watch-expiration resync, in-cluster or kubeconfig)
- **Deterministic Security (`security/`):**
  - IPv4/IPv6 CIDR allowlist/denylist, explicit trusted-proxy `X-Forwarded-For` parsing, bounded per-client token-bucket rate limiting, per-route access policies, and header sanitization.
- **Management API & Observability (`api/`, `observability/`):**
  - Dedicated management listener (`127.0.0.1:9090` by default) with Bearer/Basic auth, structured JSON audit logging, `/healthz`, `/readyz`, Prometheus `/metrics`, `/admin/backends/*`, `/admin/discovery*`, and `/admin/routing/explain`.
- **AI Operational Intelligence (`intelligence/`):**
  - Sanitized routing explanation ring buffer, EWMA/z-score traffic anomaly detection, backend saturation forecasting, and `recommend_only` (default) / `bounded_auto` weight optimization with cooldowns and rollback.

---

## Exporting the Real Laya ONNX Model

Large model weights (`laya-typed-decisions/` and `models/*.onnx*`) are excluded from git via `.gitignore`. Place the `laya-typed-decisions` HuggingFace checkpoint in the repository root and export the ONNX artifacts locally:

```bash
python model_pipeline/export_laya_real.py \
  --checkpoint laya-typed-decisions \
  --output models/laya_typed_decisions.onnx
```

This writes `models/laya_typed_decisions.onnx` (FP32) and `models/laya_typed_decisions.int8.onnx` (INT8 weight-only dynamic quantization) and verifies probability parity against PyTorch.

---

## Build, Run & Configuration

```bash
# Build (mock inference when CGO_ENABLED=0; real ONNX Runtime when CGO_ENABLED=1)
go build -o l7-lb .

# Run with unified YAML config
./l7-lb -config deployments/docker/config.example.yaml -admin-token "replace-with-secret"

# Run with CLI flags / LB_BACKENDS (v1 compatible)
LB_BACKENDS="gpu_cluster=http://127.0.0.1:9001,standard_nodes=http://127.0.0.1:9002,quarantine=http://127.0.0.1:9003" \
  ./l7-lb -listen ":8080" -ai=true
```

---

## Testing & Benchmarking

```bash
# Static analysis and all unit/integration tests
go vet ./...
go test ./... -count=1

# Go microbenchmarks
go test -bench=".*" -benchmem -benchtime=500ms ./benchmark

# Grafana k6 simulated load test
k6 run benchmark/k6_test.js
```

### Latest k6 Benchmark Snapshot (`30 VUs`, Mock Inference Mode, `CGO_ENABLED=0`)

| Run | Throughput | Requests | p50 Latency | p95 Latency | p99 Latency | Check Pass |
|---|---|---|---|---|---|---|
| Pure Round-Robin (`-ai=false`, 10s) | `4,582.90 req/s` | `45,863` | `4.26 ms` | `14.10 ms` | `25.52 ms` | `100.00%` |
| Complete Platform + AI (`-ai=true`, 10s) | `8,723.44 req/s` | `87,290` | `2.36 ms` | `7.94 ms` | `12.51 ms` | `100.00%` |
| Complete Platform + AI (`-ai=true`, 20s) | `7,332.86 req/s` | `146,703` | `2.93 ms` | `9.72 ms` | `14.98 ms` | `100.00%` |

![k6 v2 Overview](assets/k6_v2_overview.png)
![k6 v2 Timings](assets/k6_v2_timings.png)

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for all 4 k6 dashboard captures (`assets/k6_v2_*.png`), CPU ONNX latency (`202.5 ms` INT8 / `552.5 ms` FP32), and Go microbenchmark regressions across M0–M7, and [docs/MIGRATION.md](docs/MIGRATION.md) for v1 → v2 migration details.

---

## Documentation & Deployments

- [Architecture](docs/ARCHITECTURE.md)
- [Existing Architecture Assessment](docs/EXISTING_ARCHITECTURE.md)
- [Implementation Plan](docs/IMPLEMENTATION_PLAN.md)
- [Implementation Status](docs/IMPLEMENTATION_STATUS.md)
- [Docker Deployment](deployments/docker/docker-compose.yml)
- [Kubernetes Manifests](deployments/kubernetes/deployment.yaml)
