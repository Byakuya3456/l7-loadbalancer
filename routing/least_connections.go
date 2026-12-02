package routing

import (
	"time"

	"github.com/l7-loadbalancer/backend"
)

// LeastConnections picks the eligible backend with the lowest weighted active
// connection count, breaking ties with capacity score.
type LeastConnections struct {
	MetricStaleAfter time.Duration
}

func (l *LeastConnections) Name() string { return AlgoLeastConnections }

func (l *LeastConnections) Select(_ RouteContext, eligible []*backend.Backend) *backend.Backend {
	if len(eligible) == 0 {
		return nil
	}

	now := time.Now()
	var best *backend.Backend
	bestRatio := 1e18
	bestCap := -1e18

	for _, b := range eligible {
		w := b.Spec.Weight
		if w <= 0 {
			w = 1
		}
		ratio := float64(b.ActiveConnections()) / float64(w)
		capScore := backend.CapacityScore(b, l.MetricStaleAfter, now)

		if best == nil || ratio < bestRatio || (ratio == bestRatio && capScore > bestCap) {
			best = b
			bestRatio = ratio
			bestCap = capScore
		}
	}
	return best
}

// CapacityAware selects the eligible backend with the highest CapacityScore.
type CapacityAware struct {
	MetricStaleAfter time.Duration
}

func (c *CapacityAware) Name() string { return AlgoCapacityAware }

func (c *CapacityAware) Select(_ RouteContext, eligible []*backend.Backend) *backend.Backend {
	if len(eligible) == 0 {
		return nil
	}
	now := time.Now()
	best := eligible[0]
	bestScore := backend.CapacityScore(best, c.MetricStaleAfter, now)
	for _, b := range eligible[1:] {
		if s := backend.CapacityScore(b, c.MetricStaleAfter, now); s > bestScore {
			best = b
			bestScore = s
		}
	}
	return best
}
