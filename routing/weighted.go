package routing

import (
	"sync"

	"github.com/l7-loadbalancer/backend"
)

// WeightedRoundRobin implements Nginx-style smooth weighted Round-Robin.
type WeightedRoundRobin struct {
	mu      sync.Mutex
	current map[string]int
}

// NewWeightedRoundRobin constructs a smooth WRR strategy.
func NewWeightedRoundRobin() *WeightedRoundRobin {
	return &WeightedRoundRobin{
		current: make(map[string]int),
	}
}

func (w *WeightedRoundRobin) Name() string { return AlgoWeighted }

func (w *WeightedRoundRobin) Select(_ RouteContext, eligible []*backend.Backend) *backend.Backend {
	if len(eligible) == 0 {
		return nil
	}
	if len(eligible) == 1 {
		return eligible[0]
	}

	w.mu.Lock()
	defer w.mu.Unlock()

	totalWeight := 0
	var best *backend.Backend
	bestCW := 0

	for _, b := range eligible {
		effWeight := b.Spec.Weight
		if effWeight <= 0 {
			effWeight = 1
		}
		cw := w.current[b.ID] + effWeight
		w.current[b.ID] = cw
		totalWeight += effWeight

		if best == nil || cw > bestCW {
			best = b
			bestCW = cw
		}
	}

	if best != nil {
		w.current[best.ID] -= totalWeight
	}
	return best
}
