package routing

import (
	"sync/atomic"

	"github.com/l7-loadbalancer/backend"
)

// RoundRobin implements lock-free atomic Round-Robin selection.
type RoundRobin struct {
	counter atomic.Uint64
}

func (r *RoundRobin) Name() string { return AlgoRoundRobin }

func (r *RoundRobin) Select(_ RouteContext, eligible []*backend.Backend) *backend.Backend {
	if len(eligible) == 0 {
		return nil
	}
	idx := r.counter.Add(1) - 1
	return eligible[idx%uint64(len(eligible))]
}
