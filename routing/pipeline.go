package routing

import (
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
	"github.com/l7-loadbalancer/inference"
)

// Pipeline executes the complete 9-step traffic routing pipeline:
// 1. Read immutable registry snapshot
// 2. Filter ineligible backends (health, admin, circuit breaker, max connections)
// 3. Apply mandatory capability/tag constraints
// 4. Apply topology preference (local region -> zone -> global fallback)
// 5. Check session affinity (with automatic invalidation)
// 6. Run AI routing over <= 15 candidates if enabled
// 7. Fall back deterministically to configured strategy (Round-Robin / WRR / LeastConns / Capacity)
// 8. Validate final selection & circuit-breaker allowance
// 9. Return RouteDecision with explanation telemetry
type Pipeline struct {
	cfg        *config.Config
	breakers   *backend.CircuitBreakerManager
	ai         *AIRouter
	rr         *RoundRobin
	weighted   *WeightedRoundRobin
	leastConns *LeastConnections
	capacity   *CapacityAware
	affinity   *SessionAffinity
}

// NewPipeline initializes the unified routing pipeline.
func NewPipeline(cfg *config.Config, engine *inference.LayaEngine, breakers *backend.CircuitBreakerManager) *Pipeline {
	return &Pipeline{
		cfg:        cfg,
		breakers:   breakers,
		ai:         NewAIRouter(engine, cfg),
		rr:         &RoundRobin{},
		weighted:   NewWeightedRoundRobin(),
		leastConns: &LeastConnections{MetricStaleAfter: cfg.Capacity.MetricStaleAfter},
		capacity:   &CapacityAware{MetricStaleAfter: cfg.Capacity.MetricStaleAfter},
		affinity:   NewSessionAffinity(cfg.Sessions),
	}
}

// Route selects a backend from snap according to the configured strategy and constraints.
func (p *Pipeline) Route(rctx RouteContext, snap *backend.BackendSnapshot) RouteDecision {
	start := time.Now()
	dec := RouteDecision{}

	eligible, excluded := backend.FilterEligible(snap)
	// Filter out backends whose circuit breaker is OPEN or saturated in HALF_OPEN
	// without consuming a probe slot before final backend selection.
	if p.breakers != nil {
		allowed := make([]*backend.Backend, 0, len(eligible))
		for _, b := range eligible {
			if p.breakers.CanRoute(b.ID) {
				allowed = append(allowed, b)
			} else {
				excluded = append(excluded, backend.ExcludedBackend{
					ID:     b.ID,
					Name:   b.Name,
					Reason: "circuit_breaker_rejected",
				})
			}
		}
		eligible = allowed
	}

	eligible, constraintExcluded := FilterConstraints(eligible, rctx.RequiredCapabilities, rctx.RequiredTags)
	excluded = append(excluded, constraintExcluded...)
	dec.Excluded = excluded

	if len(eligible) == 0 {
		dec.DecisionLatency = time.Since(start)
		return dec
	}

	localRegion := rctx.LocalRegion
	if localRegion == "" {
		localRegion = p.cfg.Routing.LocalRegion
	}
	localZone := rctx.LocalZone
	if localZone == "" {
		localZone = p.cfg.Routing.LocalZone
	}

	pool := eligible
	if p.cfg.Routing.TopologyAware && (localRegion != "" || localZone != "") {
		pool = FilterTopology(eligible, localRegion, localZone)
	}

	// Determine effective algorithm (preserve EnableAIRouting compatibility).
	algo := rctx.AlgorithmOverride
	if algo == "" {
		algo = p.cfg.Routing.Algorithm
		if algo == "" {
			algo = AlgoAI
		}
		if !p.cfg.EnableAIRouting && algo == AlgoAI {
			algo = p.cfg.Routing.FallbackAlgorithm
			if algo == "" {
				algo = AlgoRoundRobin
			}
		}
	}

	// AI routing runs first when active so AI WAF ("quarantine") and semantic routing work.
	if algo == AlgoAI && p.cfg.EnableAIRouting && p.ai != nil && p.ai.engine != nil {
		chosen, conf, candIDs, lowConf, infErr, infTimeo := p.ai.Select(rctx, pool)
		dec.Confidence = conf
		dec.CandidateIDs = candIDs
		dec.LowConfidence = lowConf
		dec.InferenceError = infErr
		dec.InferenceTimeo = infTimeo

		if chosen != nil {
			dec.Backend = chosen
			dec.Strategy = AlgoAI
			if chosen.Name != "quarantine" {
				if c := p.affinity.Bind(rctx, "", chosen); c != nil {
					dec.SetCookie = c
				}
			}
			dec.DecisionLatency = time.Since(start)
			return dec
		}
		dec.Fallback = true
	}

	// Session affinity lookup (for non-AI or fallback traffic).
	if p.affinity.Enabled() {
		if pinned, key := p.affinity.Lookup(rctx, snap); pinned != nil {
			// Verify pinned backend satisfies constraints and circuit breaker.
			if containsBackend(pool, pinned.ID) {
				dec.Backend = pinned
				dec.Strategy = "affinity"
				dec.AffinityHit = true
				dec.DecisionLatency = time.Since(start)
				return dec
			}
		} else if key != "" {
			// Consistent hash across current pool when key exists but isn't cached yet.
			if chosen := SelectConsistent(key, pool); chosen != nil {
				dec.Backend = chosen
				dec.Strategy = "affinity"
				dec.SetCookie = p.affinity.Bind(rctx, key, chosen)
				dec.DecisionLatency = time.Since(start)
				return dec
			}
		}
	}

	// Deterministic algorithm selection / fallback.
	stratAlgo := algo
	if stratAlgo == AlgoAI {
		stratAlgo = p.cfg.Routing.FallbackAlgorithm
		if stratAlgo == "" {
			stratAlgo = AlgoRoundRobin
		}
	}

	strat := p.strategyByName(stratAlgo)
	chosen := strat.Select(rctx, pool)
	dec.Backend = chosen
	dec.Strategy = strat.Name()
	if chosen != nil && chosen.Name != "quarantine" {
		dec.SetCookie = p.affinity.Bind(rctx, "", chosen)
	}
	dec.DecisionLatency = time.Since(start)
	return dec
}

func (p *Pipeline) strategyByName(name string) Strategy {
	switch name {
	case AlgoWeighted:
		return p.weighted
	case AlgoLeastConnections:
		return p.leastConns
	case AlgoCapacityAware:
		return p.capacity
	default:
		return p.rr
	}
}

func containsBackend(list []*backend.Backend, id string) bool {
	for _, b := range list {
		if b.ID == id {
			return true
		}
	}
	return false
}
