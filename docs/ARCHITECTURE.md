# Target Architecture — Hybrid Intelligent L7 Traffic Management Platform

## 1. Design Principles

- **Standalone First:** Operates as a single Go binary with zero external control-plane dependencies; Kubernetes, Docker, and DNS discovery are optional pluggable providers.
- **Lock-Free Request Path:** Request handlers read immutable `BackendSnapshot`s published via `atomic.Pointer`, never holding registry locks during network I/O or ONNX inference.
- **Deterministic Safety Over AI:** AI routing and AI WAF supplement—never override—backend health, circuit breakers, administrative disablement, connection limits, or deterministic security policies.
- **Preserve Existing Foundation:** Keep `LayaEngine` worker pool, `InferenceTimeout`, `CalibratedSoftmax`, AI WAF `quarantine` interception, and `sync.Pool` allocations, while upgrading `models/` to a real ONNX export from `laya-typed-decisions` and supporting >15 backends via candidate selection.

---

## 2. Proposed Package & Directory Structure

```text
l7-loadbalancer/
├── main.go                     # Entrypoint, wiring, graceful shutdown
├── config/
│   ├── config.go               # Unified YAML + env + flag configuration structs
│   ├── loader.go               # YAML loader, env/flag overrides, migration defaults
│   └── validation.go           # Strict config & SSRF validation
├── backend/
│   ├── types.go                # Backend, LifecycleState, HealthStatus, AdminState
│   ├── registry.go             # Concurrent-safe registry + atomic snapshot publication
│   ├── snapshot.go             # Immutable BackendSnapshot & O(1) lookup helpers
│   ├── eligibility.go          # Filtering, ranking, <=15 ONNX candidate selection
│   ├── health.go               # Active HTTP probes + passive rolling-window tracking
│   ├── circuit_breaker.go      # Per-backend CLOSED / OPEN / HALF_OPEN state machine
│   ├── draining.go             # In-flight request tracking, drain timeout, WS/hijack handling
│   └── capacity.go             # Active conns, latency EWMA/p95, CPU/mem metadata
├── routing/
│   ├── interface.go            # Strategy interface, RouteRequest, RouteDecision
│   ├── pipeline.go             # Unified 9-step routing pipeline
│   ├── ai.go                   # Laya ONNX routing + <=15 candidate mapping + fallback
│   ├── round_robin.go          # Deterministic atomic Round-Robin
│   ├── weighted.go             # Smooth weighted Round-Robin
│   ├── least_connections.go    # Least active connections (with capacity weighting)
│   ├── affinity.go             # Bounded consistent-hash Client IP / Cookie affinity
│   └── topology.go             # Region / Zone / Latency preference scoring
├── discovery/
│   ├── interface.go            # DiscoveryProvider interface & Event types
│   ├── manager.go              # Event loop, deduplication, ownership reconciliation
│   ├── static/                 # YAML static file provider + hot-reload watcher
│   ├── docker/                 # Docker Engine API opt-in label discovery
│   ├── kubernetes/             # discovery.k8s.io/v1 EndpointSlice list/watch
│   └── dns/                    # A / AAAA / SRV TTL-aware DNS discovery
├── security/
│   ├── ip_filter.go            # IPv4/IPv6 CIDR allowlist & denylist, trusted proxies
│   ├── rate_limiter.go         # Bounded per-client token-bucket rate & burst limiter
│   └── policies.go             # Request-size limits, per-route policies, header sanitization
├── intelligence/
│   ├── explanation.go          # Structured routing decision explanation ring buffer
│   ├── anomaly.go              # Statistical traffic & error-rate anomaly detection
│   ├── capacity_prediction.go  # Saturation detection & short-horizon load forecasting
│   └── routing_optimizer.go    # Recommendation-only -> bounded adaptive weight/threshold tuning
├── inference/
│   ├── laya_core.go            # Worker pool, bounded LRU cache, feature/token encoding
│   ├── laya_ort.go             # CGO ONNX Runtime session pool (real + legacy schema)
│   └── laya_ort_stub.go        # Non-CGO deterministic fallback
├── proxy/
│   ├── router.go               # HTTP handler, transport pool, WebSocket/hijack support
│   └── middleware.go           # Security, rate-limit, tracing, metrics middleware
├── observability/
│   ├── metrics.go              # Prometheus registry + low-cardinality metrics
│   ├── events.go               # Structured JSON audit & lifecycle event logger
│   └── tracing.go              # Optional OpenTelemetry tracer setup
├── api/
│   ├── server.go               # Dedicated management listener
│   ├── handlers.go             # /healthz, /readyz, /metrics, /admin/discovery, /admin/routing/explain
│   ├── backend_handlers.go     # /admin/backends CRUD, drain, enable, disable
│   └── admin_auth.go           # AuthN/AuthZ + audit logging
├── benchmark/                  # k6 & Go microbenchmarks
├── testutil/                   # Mock backends & discovery fixtures
├── deployments/
│   ├── docker/                 # Dockerfile, docker-compose.yml
│   └── kubernetes/             # RBAC, Deployment, Service, ConfigMap manifests
└── docs/                       # Architecture, plan, status, migration guides
```

---

## 3. Core Data Flows

### 3.1 Registry & Discovery Separation of Concerns
Each `Backend` separates four planes so discovery churn never clobbers operator intent or live health:
1. **Provider Spec:** `ID`, `Name`, `URL`, `Source` (`static|docker|k8s|dns|admin`), `SourceID`, `Weight`, `Tags`, `Capabilities`, `Region`, `Zone`, `MaxConnections`.
2. **Observed Health & Telemetry:** `HealthStatus`, `CircuitState`, `ActiveConnections`, `LatencyP50/P95`, `ErrorRate`, `CPUUsage`, `MemoryUsage`.
3. **Administrative Policy:** `AdminState` (`ENABLED | DISABLED | DRAINING`).
4. **Effective Eligibility:** Computed into immutable `BackendSnapshot`s; a backend is eligible iff `AdminState == ENABLED`, `LifecycleState ∈ {HEALTHY, DEGRADED}`, `CircuitState != OPEN`, and `ActiveConnections < MaxConnections`.

### 3.2 Routing Pipeline (Supports >15 Backends with Existing 15-Candidate Laya Cap)
1. Load immutable `BackendSnapshot` (`atomic.Pointer.Load()`).
2. Run deterministic security checks (IP filter, rate limiter, size limits, route policies).
3. Filter ineligible backends (health, admin, circuit breaker, hard capacity).
4. Apply session affinity (if configured and target is still eligible).
5. Rank eligible backends by topology preference & capacity score.
6. If AI routing is enabled:
   - Select top `min(len(eligible), 15)` candidates, preserving stable `Backend.ID -> slot` mapping.
   - Run bounded `LayaEngine.Infer` within `InferenceTimeout`.
   - Validate output index & confidence threshold; intercept `quarantine` (`403 Forbidden`).
7. On AI disablement, timeout, error, or low confidence, dispatch via configured deterministic fallback (`round_robin`, `weighted`, `least_connections`).
8. Track in-flight connection / drain guard, proxy request, and record passive health & latency telemetry.
