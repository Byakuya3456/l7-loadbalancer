package backend

import (
	"context"
	"fmt"
	"log"
	"time"
)

// DrainResult summarizes the outcome of a graceful backend drain.
type DrainResult struct {
	BackendID       string        `json:"backend_id"`
	TimedOut        bool          `json:"timed_out"`
	RemainingHTTP   int64         `json:"remaining_http"`
	RemainingHijack int64         `json:"remaining_hijacked"`
	Removed         bool          `json:"removed"`
	Elapsed         time.Duration `json:"elapsed"`
}

// Drainer orchestrates graceful backend draining:
// 1. Marks backend as DRAINING (stops new assignments)
// 2. Waits for in-flight HTTP requests to finish within timeout
// 3. Reports any remaining hijacked/WebSocket connections separately
// 4. Optionally removes the backend from the Registry
type Drainer struct {
	registry       *Registry
	defaultTimeout time.Duration
	pollInterval   time.Duration
}

// NewDrainer creates a Drainer backed by reg.
func NewDrainer(reg *Registry, defaultTimeout time.Duration) *Drainer {
	if defaultTimeout <= 0 {
		defaultTimeout = 15 * time.Second
	}
	return &Drainer{
		registry:       reg,
		defaultTimeout: defaultTimeout,
		pollInterval:   10 * time.Millisecond,
	}
}

// Drain gracefully drains a backend by ID.
func (d *Drainer) Drain(ctx context.Context, id string, timeout time.Duration, removeAfter bool) (DrainResult, error) {
	start := time.Now()
	snap := d.registry.Snapshot()
	b := snap.GetByID(id)
	if b == nil {
		return DrainResult{BackendID: id}, fmt.Errorf("backend %q not found", id)
	}

	if err := d.registry.SetAdminState(id, AdminDraining); err != nil {
		return DrainResult{BackendID: id}, err
	}

	if timeout <= 0 {
		timeout = d.defaultTimeout
	}

	counters := b.Counters
	deadline := time.NewTimer(timeout)
	defer deadline.Stop()
	ticker := time.NewTicker(d.pollInterval)
	defer ticker.Stop()

	res := DrainResult{BackendID: id}
	for {
		var inFlight, hijacked int64
		if counters != nil {
			inFlight = counters.ActiveConnections.Load()
			hijacked = counters.HijackedConns.Load()
		}
		if inFlight <= 0 {
			res.RemainingHTTP = 0
			res.RemainingHijack = hijacked
			break
		}

		select {
		case <-ctx.Done():
			res.TimedOut = true
			res.RemainingHTTP = inFlight
			res.RemainingHijack = hijacked
			res.Elapsed = time.Since(start)
			if removeAfter {
				res.Removed = d.registry.Remove(id)
			}
			return res, ctx.Err()
		case <-deadline.C:
			res.TimedOut = true
			res.RemainingHTTP = inFlight
			res.RemainingHijack = hijacked
			log.Printf("[drain] WARN: backend %s drain timed out after %s (http=%d, hijacked=%d)",
				id, timeout, inFlight, hijacked)
			goto done
		case <-ticker.C:
		}
	}

done:
	res.Elapsed = time.Since(start)
	if removeAfter {
		res.Removed = d.registry.Remove(id)
	}
	return res, nil
}
