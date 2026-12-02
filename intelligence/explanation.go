package intelligence

import (
	"fmt"
	"net/http"
	"sync"
	"sync/atomic"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/routing"
)

// BackendSignals summarizes health & capacity signals for the selected backend.
type BackendSignals struct {
	HealthStatus      backend.HealthStatus `json:"health_status"`
	CircuitState      backend.CircuitState `json:"circuit_state"`
	ActiveConnections int64                `json:"active_connections"`
	MaxConnections    int64                `json:"max_connections"`
	AvgLatencyMs      float64              `json:"avg_latency_ms"`
	P95LatencyMs      float64              `json:"p95_latency_ms"`
	ErrorRate         float64              `json:"error_rate"`
}

// RouteExplanation provides a sanitized, explainable trace of a routing decision.
// Raw query strings, headers, and credentials are intentionally omitted.
type RouteExplanation struct {
	RequestID         string                    `json:"request_id"`
	Timestamp         time.Time                 `json:"timestamp"`
	Method            string                    `json:"method"`
	Path              string                    `json:"path"`
	SelectedBackendID string                    `json:"selected_backend_id,omitempty"`
	SelectedBackend   string                    `json:"selected_backend,omitempty"`
	RoutingStrategy   string                    `json:"routing_strategy"`
	AIConfidence      float64                   `json:"ai_confidence,omitempty"`
	Fallback          bool                      `json:"fallback"`
	CandidateBackends []string                  `json:"candidate_backends,omitempty"`
	ExcludedBackends  []backend.ExcludedBackend `json:"excluded_backends,omitempty"`
	Signals           *BackendSignals           `json:"signals,omitempty"`
	DecisionLatencyMs float64                   `json:"decision_latency_ms"`
}

// Explainer maintains a bounded ring buffer of recent sanitized RouteExplanations
// plus snapshots of detected anomalies, capacity forecasts, and recommendations.
type Explainer struct {
	capacity int
	seq      atomic.Uint64

	mu      sync.RWMutex
	ring    []RouteExplanation
	head    int
	count   int
	anomaly *AnomalyDetector
	capPred *CapacityPredictor
	opt     *RoutingOptimizer
}

// NewExplainer creates an Explainer with a bounded ring buffer.
func NewExplainer(capacity int, anomaly *AnomalyDetector, capPred *CapacityPredictor, opt *RoutingOptimizer) *Explainer {
	if capacity <= 0 {
		capacity = 256
	}
	return &Explainer{
		capacity: capacity,
		ring:     make([]RouteExplanation, capacity),
		anomaly:  anomaly,
		capPred:  capPred,
		opt:      opt,
	}
}

// Record converts a routing decision into a sanitized RouteExplanation and appends it.
func (e *Explainer) Record(req *http.Request, dec routing.RouteDecision, _ *backend.BackendSnapshot) {
	if e == nil || req == nil {
		return
	}
	id := fmt.Sprintf("req-%d", e.seq.Add(1))
	exp := RouteExplanation{
		RequestID:         id,
		Timestamp:         time.Now().UTC(),
		Method:            req.Method,
		Path:              req.URL.Path, // Path only, never raw query string or headers
		RoutingStrategy:   dec.Strategy,
		AIConfidence:      dec.Confidence,
		Fallback:          dec.Fallback,
		CandidateBackends: append([]string(nil), dec.CandidateIDs...),
		ExcludedBackends:  append([]backend.ExcludedBackend(nil), dec.Excluded...),
		DecisionLatencyMs: float64(dec.DecisionLatency.Microseconds()) / 1000.0,
	}
	if dec.Backend != nil {
		exp.SelectedBackendID = dec.Backend.ID
		exp.SelectedBackend = dec.Backend.Name
		exp.Signals = &BackendSignals{
			HealthStatus:      dec.Backend.HealthStatus,
			CircuitState:      dec.Backend.CircuitState,
			ActiveConnections: dec.Backend.ActiveConnections(),
			MaxConnections:    dec.Backend.Spec.MaxConns,
			AvgLatencyMs:      dec.Backend.Telemetry.AvgLatencyMs,
			P95LatencyMs:      dec.Backend.Telemetry.P95LatencyMs,
			ErrorRate:         dec.Backend.Telemetry.ErrorRate,
		}
	}

	e.mu.Lock()
	e.ring[e.head] = exp
	e.head = (e.head + 1) % e.capacity
	if e.count < e.capacity {
		e.count++
	}
	e.mu.Unlock()
}

// RecentExplanations implements api.ExplainProvider, returning recent explanations
// (most recent first) alongside active operational intelligence insights.
func (e *Explainer) RecentExplanations(limit int) any {
	if limit <= 0 || limit > e.capacity {
		limit = e.capacity
	}

	e.mu.RLock()
	n := e.count
	if limit < n {
		n = limit
	}
	items := make([]RouteExplanation, 0, n)
	for i := 0; i < n; i++ {
		idx := (e.head - 1 - i + e.capacity) % e.capacity
		items = append(items, e.ring[idx])
	}
	e.mu.RUnlock()

	resp := map[string]any{
		"decisions": items,
	}
	if e.anomaly != nil {
		resp["anomalies"] = e.anomaly.ActiveAnomalies()
	}
	if e.capPred != nil {
		resp["capacity_forecasts"] = e.capPred.LatestForecasts()
	}
	if e.opt != nil {
		resp["recommendations"] = e.opt.Recommendations()
		resp["mode"] = e.opt.Mode()
	}
	return resp
}
