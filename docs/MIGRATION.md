# Configuration & Model Migration Guide (v1 -> v2)

## 1. Preserved CLI Flags & Environment Variables
All v1 CLI flags and environment variables continue to work and override YAML values:
- `-listen`, `-model`, `-ort-lib`, `-workers`, `-timeout`, `-confidence`, `-temperature`, `-ai`, `-max-body-size`, `-admin-user`, `-admin-pass`, `-tls-cert`, `-tls-key`
- `LB_BACKENDS="name=url,..."`

New CLI flags in v2:
- `-config`: Path to unified YAML configuration file (see [config.example.yaml](file:///c:/Users/SRIJITH/Downloads/L7-loadbalancer/deployments/docker/config.example.yaml))
- `-tokenizer`: Path to HuggingFace `tokenizer.json` (default `laya-typed-decisions/tokenizer/tokenizer.json`)
- `-debug-ai`: Enable verbose per-request AI logit debug logs (disabled by default)
- `-admin-listen`: Dedicated management API bind address (default `127.0.0.1:9090`)
- `-admin-token`: Bearer token for `/admin/*` endpoints

## 2. ONNX Model Upgrade (`models/` vs `laya-typed-decisions/`)
- v1 shipped an untrained dummy 3-layer MLP (`models/laya_l7_fp32.onnx`, ~68 KB) and referenced `models/laya_l7_quantized.onnx` (missing).
- v2 replaces it with real ONNX exports from `laya-typed-decisions/` (`models/laya_typed_decisions.onnx` and `models/laya_typed_decisions.int8.onnx`), generated via:
  ```bash
  python model_pipeline/export_laya_real.py --checkpoint laya-typed-decisions --output models/laya_typed_decisions.onnx
  ```
- `inference/laya_ort.go` auto-detects the ONNX graph's input names (`input_ids` for the real Laya transformer vs `input` for legacy 64-float ONNX models).

## 3. >15 Backend Support
- v1 truncated `cfg.Backends` at 15 on startup.
- v2 stores all backends in `backend.Registry` and uses `backend.SelectCandidates(snap, 15)` to select at most 15 eligible candidates for Laya ONNX inference while supporting hundreds of backends for deterministic routing and discovery.

## 4. Management & Prometheus Endpoints
- Legacy proxy listener (`/healthz`, JSON `/metrics`) remains preserved on `:8080`.
- New management listener (`127.0.0.1:9090` by default) exposes `/healthz`, `/readyz`, Prometheus `/metrics`, and authenticated `/admin/*` endpoints.
