package routing

import (
	"net/http"
	"time"

	"github.com/l7-loadbalancer/backend"
)

// Algorithm names supported by the routing engine.
const (
	AlgoAI               = "ai"
	AlgoRoundRobin       = "round_robin"
	AlgoWeighted         = "weighted"
	AlgoLeastConnections = "least_connections"
	AlgoCapacityAware    = "capacity"
)

// RouteContext carries per-request metadata and constraints into the routing pipeline.
type RouteContext struct {
	Request              *http.Request
	ClientIP             string
	AlgorithmOverride    string
	LocalRegion          string
	LocalZone            string
	RequiredCapabilities []string
	RequiredTags         map[string]string
}

// RouteDecision captures the selected backend and decision metadata for metrics and explanation.
type RouteDecision struct {
	Backend         *backend.Backend
	Strategy        string
	Confidence      float64
	LowConfidence   bool
	InferenceError  bool
	InferenceTimeo  bool
	Fallback        bool
	CandidateIDs    []string
	Excluded        []backend.ExcludedBackend
	DecisionLatency time.Duration
	AffinityHit     bool
	SetCookie       *http.Cookie
}

// Strategy selects one backend from a non-empty slice of eligible backends.
type Strategy interface {
	Name() string
	Select(rctx RouteContext, eligible []*backend.Backend) *backend.Backend
}
