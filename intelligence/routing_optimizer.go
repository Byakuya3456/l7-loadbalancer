package intelligence

import (
	"fmt"
	"sync"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
	"github.com/l7-loadbalancer/observability"
)

// Recommendation proposes a safe, bounded adjustment to backend weights or AI thresholds.
type Recommendation struct {
	BackendID     string    `json:"backend_id"`
	BackendName   string    `json:"backend_name"`
	CurrentWeight int       `json:"current_weight"`
	TargetWeight  int       `json:"target_weight"`
	Reason        string    `json:"reason"`
	Applied       bool      `json:"applied"`
	Timestamp     time.Time `json:"timestamp"`
}

type weightSnapshot struct {
	backendID  string
	prevWeight int
	newWeight  int
	appliedAt  time.Time
}

// RoutingOptimizer produces routing optimization recommendations (recommend_only by default)
// and supports bounded_auto weight tuning with min/max clamps, cooldowns, audit logging, and rollback.
type RoutingOptimizer struct {
	cfg      config.IntelligenceConfig
	registry *backend.Registry
	audit    *observability.EventLogger
	nowFn    func() time.Time

	mu              sync.Mutex
	lastApplied     map[string]time.Time
	history         []weightSnapshot
	recommendations []Recommendation
}

// NewRoutingOptimizer creates a RoutingOptimizer.
func NewRoutingOptimizer(cfg config.IntelligenceConfig, reg *backend.Registry, audit *observability.EventLogger) *RoutingOptimizer {
	if cfg.Mode == "" {
		cfg.Mode = "recommend_only"
	}
	if cfg.MinWeight <= 0 {
		cfg.MinWeight = 1
	}
	if cfg.MaxWeight < cfg.MinWeight {
		cfg.MaxWeight = 20
	}
	if cfg.Cooldown <= 0 {
		cfg.Cooldown = 30 * time.Second
	}
	return &RoutingOptimizer{
		cfg:         cfg,
		registry:    reg,
		audit:       audit,
		nowFn:       time.Now,
		lastApplied: make(map[string]time.Time),
	}
}

func (o *RoutingOptimizer) Mode() string { return o.cfg.Mode }

// Recommendations returns a copy of the latest optimization recommendations.
func (o *RoutingOptimizer) Recommendations() []Recommendation {
	o.mu.Lock()
	defer o.mu.Unlock()
	out := make([]Recommendation, len(o.recommendations))
	copy(out, o.recommendations)
	return out
}

// Evaluate inspects forecasts and backend health, generating recommendations and—only
// when Mode == "bounded_auto"—applying bounded adjustments respecting cooldowns and safety invariants.
func (o *RoutingOptimizer) Evaluate(snap *backend.BackendSnapshot, forecasts []CapacityForecast) []Recommendation {
	if snap == nil {
		return nil
	}
	now := o.nowFn()
	fcMap := make(map[string]CapacityForecast, len(forecasts))
	for _, f := range forecasts {
		fcMap[f.BackendID] = f
	}

	var recs []Recommendation
	for _, b := range snap.All {
		if b.Name == "quarantine" || !b.IsEligible() {
			continue // Deterministic safety invariant: never optimize/promote ineligible backends
		}
		curW := b.Spec.Weight
		if curW <= 0 {
			curW = 1
		}
		targetW := curW
		reason := ""

		fc, hasFC := fcMap[b.ID]
		if hasFC && (fc.Saturated || b.HealthStatus == backend.HealthDegraded) {
			targetW = curW - 1
			reason = "backend_saturated_or_degraded"
		} else if hasFC && fc.Utilization < 0.35 && b.HealthStatus == backend.HealthHealthy && b.Telemetry.ErrorRate < 0.02 {
			targetW = curW + 1
			reason = "healthy_low_utilization_headroom"
		}

		// Clamp strictly to configured [MinWeight, MaxWeight]
		if targetW < o.cfg.MinWeight {
			targetW = o.cfg.MinWeight
		}
		if targetW > o.cfg.MaxWeight {
			targetW = o.cfg.MaxWeight
		}
		if targetW == curW {
			continue
		}

		rec := Recommendation{
			BackendID:     b.ID,
			BackendName:   b.Name,
			CurrentWeight: curW,
			TargetWeight:  targetW,
			Reason:        reason,
			Timestamp:     now,
		}

		if o.cfg.Mode == "bounded_auto" && o.registry != nil {
			o.mu.Lock()
			last := o.lastApplied[b.ID]
			cooldownElapsed := last.IsZero() || now.Sub(last) >= o.cfg.Cooldown
			o.mu.Unlock()

			if cooldownElapsed {
				spec := b.Spec
				spec.Weight = targetW
				if _, err := o.registry.Register(spec); err == nil {
					rec.Applied = true
					o.mu.Lock()
					o.lastApplied[b.ID] = now
					o.history = append(o.history, weightSnapshot{
						backendID:  b.ID,
						prevWeight: curW,
						newWeight:  targetW,
						appliedAt:  now,
					})
					o.mu.Unlock()

					if o.audit != nil {
						o.audit.Log(observability.AuditEvent{
							Category: "intelligence",
							Action:   "optimizer.weight_adjust",
							Target:   b.ID,
							Outcome:  "applied",
							Detail:   fmt.Sprintf("%d -> %d (%s)", curW, targetW, reason),
						})
					}
				}
			}
		}

		recs = append(recs, rec)
	}

	o.mu.Lock()
	o.recommendations = recs
	o.mu.Unlock()
	return recs
}

// Rollback reverts the most recent bounded automatic weight adjustments.
func (o *RoutingOptimizer) Rollback() int {
	o.mu.Lock()
	hist := append([]weightSnapshot(nil), o.history...)
	o.history = nil
	o.mu.Unlock()

	reverted := 0
	for i := len(hist) - 1; i >= 0; i-- {
		h := hist[i]
		b, ok := o.registry.Get(h.backendID)
		if !ok {
			continue
		}
		spec := b.Spec
		spec.Weight = h.prevWeight
		if _, err := o.registry.Register(spec); err == nil {
			reverted++
			if o.audit != nil {
				o.audit.Log(observability.AuditEvent{
					Category: "intelligence",
					Action:   "optimizer.rollback",
					Target:   h.backendID,
					Outcome:  "reverted",
					Detail:   fmt.Sprintf("%d -> %d", h.newWeight, h.prevWeight),
				})
			}
		}
	}
	return reverted
}
