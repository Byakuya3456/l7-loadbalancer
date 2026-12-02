# Existing Architecture Assessment

**Inspection Date:** 2026-12-02  
**Branch:** `master` (with uncommitted P0 security hardening changes in `config/config.go`, `main.go`, `proxy/router.go` and untracked `SECURITY_HARDENING_CHECKLIST.md`, `laya-typed-decisions/`)

---

## 1. Repository & Dependency Inventory

| Item | Observed Value |
|---|---|
| Go Module | `github.com/l7-loadbalancer` (`go 1.23.0` in `go.mod`; `go1.27.1 windows/amd64` installed) |
| Direct Dependencies | `github.com/yalue/onnxruntime_go v1.13.0` |
| Build Mode (Host) | `CGO_ENABLED=0` (falls back to `inference/laya_ort_stub.go` mock inference) |
| Container Build | `Dockerfile` uses `golang:1.23-bookworm` with `CGO_ENABLED=1` and ONNX Runtime `v1.20.0` |

### Existing Packages & Files
- `main.go` — CLI flag parsing, `LB_BACKENDS` env parsing, 15-backend truncation, SSRF validation, `LayaEngine` & `Router` initialization, `http.Server` lifecycle, `SIGINT`/`SIGTERM` graceful shutdown.
- `config/config.go` — `Backend` and `Config` structs, `DefaultConfig()`, `ValidateBackends()` (scheme allowlist + private IP/localhost SSRF check).
- `inference/laya_core.go` — `EncodeRequest` (64-float feature vector with `sync.Pool`), `CalibratedSoftmax`, `LayaEngine` bounded worker pool (`reqCh`), `sync.Map` `inferenceCache`, `mockInfer`.
- `inference/laya_ort.go` (`//go:build cgo`) — `ortContext` channel pool, `ort.NewAdvancedSession` with `"input"` `(1, 64)` and `"output"` `(1, numBackends)`.
- `inference/laya_ort_stub.go` (`//go:build !cgo`) — Stub returning CGO-disabled error.
- `inference/laya_test.go` — 16 unit tests for feature encoding, softmax calibration, mock inference, concurrency, and idempotent shutdown.
- `proxy/router.go` — `Router`, `BackendProxy` (one `httputil.ReverseProxy` + `http.Transport` per backend), `ServeHTTP`, `selectBackend`, `aiRoute`, `roundRobin`, `/healthz`, `/metrics` (JSON), Basic Auth, `shadowQueue` low-confidence logger.
- `proxy/router_test.go` — 7 integration tests (Round-Robin, AI routing mock, WAF 403 block, low-confidence fallback, timeout fallback, `/healthz`, `/metrics`, concurrent proxying).
- `testutil/dummy_backend.go` — Standalone HTTP echo server for local testing.
- `model_pipeline/export_model.py` — PyTorch script defining a dummy 3-layer MLP (`64 -> 128 -> 64 -> 3`) with random weights and exporting `models/laya_l7_fp32.onnx`.
- `models/` — `laya_l7_fp32.onnx` (1,652 bytes) and `laya_l7_fp32.onnx.data` (66,816 bytes).
- `laya-typed-decisions/` — Real HuggingFace `convaiinnovations/laya-typed-decisions` checkpoint (`model.safetensors` ~842.6 MB, `ModernBERT-large` 28-layer encoder + 2-layer head, `tokenizer.json`, `rl_agent_config.json`).

---

## 2. Current Component Dependency Map

```
main.go
 ├── config.Config (CLI flags + LB_BACKENDS env + DefaultConfig)
 ├── inference.LayaEngine
 │    ├── config.Config
 │    ├── ort.AdvancedSession (cgo) / stub (!cgo) / mockInfer
 │    └── sync.Pool (64-float vectors) + sync.Map (3-logit cache)
 └── proxy.Router
      ├── config.Config
      ├── inference.LayaEngine
      ├── []*proxy.BackendProxy (fixed slice from startup)
      ├── proxy.RouterMetrics (atomic.Uint64 counters)
      └── shadowQueue (background file writer)
```

---

## 3. Existing Request Lifecycle

1. `Router.ServeHTTP` increments `TotalRequests` and wraps `req.Body` with `http.MaxBytesReader` (default 10 MB).
2. If `AdminAuthEnabled` and path is `/healthz` or `/metrics`, verifies HTTP Basic Auth.
3. `/healthz` returns `200 OK` `"ok"`; `/metrics` returns `200 OK` JSON of `RouterMetrics`.
4. `selectBackend(req)` runs `aiRoute(req)` if `EnableAIRouting && engine != nil`:
   - `EncodeRequest(req)` extracts 64 `float32` features (method, log2 content-length, auth header presence, path length, IP hash, UA hash, query count, hashed path/query segments).
   - `engine.Infer(req.Context(), features)` checks `inferenceCache` (10s TTL), else submits non-blocking to `reqCh` (worker pool of size `InferenceWorkers`), waiting up to `InferenceTimeout` (default 10ms).
   - `CalibratedSoftmax(logits, cfg.Temperature)` computes probabilities and `topIdx`/`topProb`.
   - If `topProb < cfg.ConfidenceThreshold` (default 0.85), logs sanitized features to `shadowQueue` (if enabled) and returns `nil` -> Round-Robin fallback.
   - Otherwise returns `r.backends[topIdx]`.
5. If selected backend `Name == "quarantine"`, increments `SecurityBlocks` and returns `403 Forbidden` (AI WAF).
6. Otherwise `backend.Proxy.ServeHTTP(w, req)` forwards to upstream.

---

## 4. Baseline Verification (Stage 1)

- `go vet ./...`: **PASS** (exit code 0).
- `go test ./... -v`: **PASS** (`inference` 2.090s, `proxy` 4.072s; `CGO_ENABLED=0` mock mode).
- `go test ./... -race`: **Not runnable** on current Windows host (`CGO_ENABLED=0`; `-race` requires CGO).

---

## 5. Identified Technical Limitations

1. **Fake ONNX Model in `models/` vs Real Checkpoint in `laya-typed-decisions/`:**
   - `models/laya_l7_fp32.onnx` (~68 KB total) is an untrained dummy 3-layer MLP (`64 -> 128 -> 64 -> 3`) from `model_pipeline/export_model.py`.
   - `DefaultConfig().ModelPath` references `models/laya_l7_quantized.onnx`, which does not exist on disk.
   - `laya-typed-decisions/` contains the real 421M-parameter `ModernBERT-large` checkpoint (`model.safetensors`, ~842.6 MB) which expects tokenized text/schema inputs (`input_ids`, `attention_mask`, etc.), not a 64-float vector.
2. **Static Backend Slice:** `Router.backends` is built once at startup and capped at 15; no runtime add/remove, draining, health checks, or circuit breakers.
3. **Hardcoded 3-Backend Cache:** `inferenceCache` in `inference/laya_core.go` stores `[3]float32` and skips caching when `numBackends > 3`.
4. **Noisy Debug Logging:** `CalibratedSoftmax` has `if true { fmt.Printf("[debug] ...") }` on every inference call, hurting throughput and leaking logits.
5. **No Health Monitoring or Circuit Breakers:** Failed backends remain in `RoundRobin` and AI candidate pool indefinitely.
6. **Limited Routing & Security:** Only AI + Round-Robin; no weighted, least-connections, session affinity, topology awareness, rate limiting, CIDR filtering, or trusted-proxy `X-Forwarded-For` handling.
7. **Observability & Admin:** `/metrics` returns custom JSON rather than Prometheus exposition format; admin endpoints share the public proxy listener; `GracefulShutdownTimeout` is not enforced on `engine.Shutdown()`.
