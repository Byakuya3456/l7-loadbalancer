package observability

import (
	"net/http"
	"strconv"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/discovery"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// Metrics holds low-cardinality Prometheus metrics for the L7 load balancer.
type Metrics struct {
	Registry *prometheus.Registry

	RequestsTotal         *prometheus.CounterVec
	RequestDuration       *prometheus.HistogramVec
	BackendRequestsTotal  *prometheus.CounterVec
	BackendHealthState    *prometheus.GaugeVec
	BackendActiveConns    *prometheus.GaugeVec
	CircuitBreakerState   *prometheus.GaugeVec
	DiscoveryEventsTotal  *prometheus.CounterVec
	DiscoveryErrorsTotal  *prometheus.CounterVec
	AIInferenceDuration   prometheus.Histogram
	AIInferenceTimeouts   prometheus.Counter
	AIInferenceErrors     prometheus.Counter
	AIRoutingConfidence   prometheus.Histogram
	RoutingFallbacksTotal *prometheus.CounterVec
	RoutingAlgorithmTotal *prometheus.CounterVec
	SecurityBlocksTotal   *prometheus.CounterVec
}

// NewMetrics creates and registers all Prometheus collectors on an isolated registry.
func NewMetrics() *Metrics {
	reg := prometheus.NewRegistry()
	reg.MustRegister(
		collectors.NewGoCollector(),
		collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}),
	)

	m := &Metrics{
		Registry: reg,
		RequestsTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "l7lb_requests_total",
			Help: "Total HTTP requests processed by status class and routing strategy.",
		}, []string{"status_class", "strategy"}),
		RequestDuration: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Name:    "l7lb_request_duration_seconds",
			Help:    "End-to-end request duration in seconds.",
			Buckets: []float64{0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5},
		}, []string{"strategy"}),
		BackendRequestsTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "l7lb_backend_requests_total",
			Help: "Total requests dispatched per backend name and HTTP status class.",
		}, []string{"backend", "status_class"}),
		BackendHealthState: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Name: "l7lb_backend_health_state",
			Help: "Backend health state (1 when backend is in given state, 0 otherwise).",
		}, []string{"backend", "state"}),
		BackendActiveConns: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Name: "l7lb_backend_active_connections",
			Help: "Current active connections per backend name.",
		}, []string{"backend"}),
		CircuitBreakerState: prometheus.NewGaugeVec(prometheus.GaugeOpts{
			Name: "l7lb_circuit_breaker_state",
			Help: "Circuit breaker state (1 when backend is in given state, 0 otherwise).",
		}, []string{"backend", "state"}),
		DiscoveryEventsTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "l7lb_discovery_events_total",
			Help: "Total discovery sync/update events by provider.",
		}, []string{"provider"}),
		DiscoveryErrorsTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "l7lb_discovery_errors_total",
			Help: "Total discovery errors by provider.",
		}, []string{"provider"}),
		AIInferenceDuration: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name:    "l7lb_ai_inference_duration_seconds",
			Help:    "AI routing decision latency in seconds.",
			Buckets: []float64{0.0001, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1},
		}),
		AIInferenceTimeouts: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "l7lb_ai_inference_timeouts_total",
			Help: "Total AI inference timeouts triggering deterministic fallback.",
		}),
		AIInferenceErrors: prometheus.NewCounter(prometheus.CounterOpts{
			Name: "l7lb_ai_inference_errors_total",
			Help: "Total AI inference errors triggering deterministic fallback.",
		}),
		AIRoutingConfidence: prometheus.NewHistogram(prometheus.HistogramOpts{
			Name:    "l7lb_ai_routing_confidence",
			Help:    "Distribution of top-class AI routing probabilities.",
			Buckets: []float64{0.2, 0.4, 0.6, 0.75, 0.85, 0.9, 0.95, 0.99, 1.0},
		}),
		RoutingFallbacksTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "l7lb_routing_fallbacks_total",
			Help: "Total fallbacks from AI routing by reason.",
		}, []string{"reason"}),
		RoutingAlgorithmTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "l7lb_routing_algorithm_total",
			Help: "Total routing decisions by selected algorithm.",
		}, []string{"algorithm"}),
		SecurityBlocksTotal: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "l7lb_security_blocks_total",
			Help: "Total requests blocked by deterministic security or AI WAF.",
		}, []string{"reason"}),
	}

	reg.MustRegister(
		m.RequestsTotal,
		m.RequestDuration,
		m.BackendRequestsTotal,
		m.BackendHealthState,
		m.BackendActiveConns,
		m.CircuitBreakerState,
		m.DiscoveryEventsTotal,
		m.DiscoveryErrorsTotal,
		m.AIInferenceDuration,
		m.AIInferenceTimeouts,
		m.AIInferenceErrors,
		m.AIRoutingConfidence,
		m.RoutingFallbacksTotal,
		m.RoutingAlgorithmTotal,
		m.SecurityBlocksTotal,
	)

	return m
}

// Handler returns the Prometheus HTTP handler.
func (m *Metrics) Handler() http.Handler {
	return promhttp.HandlerFor(m.Registry, promhttp.HandlerOpts{
		EnableOpenMetrics: true,
	})
}

// ObserveRequest records low-cardinality request and backend metrics.
func (m *Metrics) ObserveRequest(strategy, backendName string, statusCode int, dur time.Duration) {
	if m == nil {
		return
	}
	sc := statusClass(statusCode)
	if strategy == "" {
		strategy = "none"
	}
	m.RequestsTotal.WithLabelValues(sc, strategy).Inc()
	m.RequestDuration.WithLabelValues(strategy).Observe(dur.Seconds())
	m.RoutingAlgorithmTotal.WithLabelValues(strategy).Inc()
	if backendName != "" {
		m.BackendRequestsTotal.WithLabelValues(backendName, sc).Inc()
	}
}

// SyncSnapshot refreshes backend health, active connection, and circuit breaker gauges.
func (m *Metrics) SyncSnapshot(snap *backend.BackendSnapshot) {
	if m == nil || snap == nil {
		return
	}
	m.BackendHealthState.Reset()
	m.BackendActiveConns.Reset()
	m.CircuitBreakerState.Reset()

	// Aggregate per backend logical name to keep label cardinality bounded.
	connsByName := make(map[string]float64)
	for _, b := range snap.All {
		connsByName[b.Name] += float64(b.ActiveConnections())
		for _, hs := range []backend.HealthStatus{backend.HealthHealthy, backend.HealthDegraded, backend.HealthUnhealthy, backend.HealthUnknown} {
			val := 0.0
			if b.HealthStatus == hs {
				val = 1.0
			}
			m.BackendHealthState.WithLabelValues(b.Name, string(hs)).Set(val)
		}
		for _, cs := range []backend.CircuitState{backend.CircuitClosed, backend.CircuitOpen, backend.CircuitHalfOpen} {
			val := 0.0
			if b.CircuitState == cs {
				val = 1.0
			}
			m.CircuitBreakerState.WithLabelValues(b.Name, string(cs)).Set(val)
		}
	}
	for name, total := range connsByName {
		m.BackendActiveConns.WithLabelValues(name).Set(total)
	}
}

// SyncDiscoveryStatuses updates discovery counters delta-safely via Set-like tracking or gauges.
func (m *Metrics) RecordDiscoveryStatus(statuses []discovery.ProviderStatus) {
	if m == nil {
		return
	}
	for _, st := range statuses {
		// Touch label series so providers appear in /metrics even at 0.
		m.DiscoveryEventsTotal.WithLabelValues(st.Name).Add(0)
		m.DiscoveryErrorsTotal.WithLabelValues(st.Name).Add(0)
	}
}

func statusClass(code int) string {
	if code < 100 {
		return "unknown"
	}
	return strconv.Itoa(code/100) + "xx"
}
