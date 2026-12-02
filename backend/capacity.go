package backend

import "time"

// CapacityScore computes a normalized suitability score (higher is better) from
// observed capacity signals while discounting stale or unavailable telemetry.
func CapacityScore(b *Backend, staleAfter time.Duration, now time.Time) float64 {
	if b == nil || !b.IsEligible() {
		return -1e9
	}

	score := 100.0
	w := b.Spec.Weight
	if w <= 0 {
		w = 1
	}
	score += float64(w) * 4.0

	switch b.HealthStatus {
	case HealthHealthy:
		score += 20.0
	case HealthDegraded:
		score -= 25.0
	}
	if b.CircuitState == CircuitHalfOpen {
		score -= 30.0
	}

	active := float64(b.ActiveConnections())
	if b.Spec.MaxConns > 0 {
		util := active / float64(b.Spec.MaxConns)
		score -= util * 50.0
	} else {
		score -= active * 0.5
	}

	// Only trust CPU/Memory/Latency telemetry if it is fresh within staleAfter.
	if staleAfter <= 0 {
		staleAfter = 30 * time.Second
	}
	if !b.Telemetry.LastMetricsUpdate.IsZero() && now.Sub(b.Telemetry.LastMetricsUpdate) <= staleAfter {
		if b.Telemetry.CPUUsage > 0 {
			score -= b.Telemetry.CPUUsage * 25.0
		}
		if b.Telemetry.MemoryUsage > 0 {
			score -= b.Telemetry.MemoryUsage * 15.0
		}
		if b.Telemetry.SampleCount >= 20 && b.Telemetry.P95LatencyMs > 0 {
			score -= b.Telemetry.P95LatencyMs * 0.05
		} else if b.Telemetry.SampleCount > 0 && b.Telemetry.AvgLatencyMs > 0 {
			score -= b.Telemetry.AvgLatencyMs * 0.05
		}
		score -= b.Telemetry.ErrorRate * 40.0
	}

	return score
}

// HasSufficientCapacity reports whether a backend has headroom below 90% of MaxConns
// (or has no MaxConns limit configured).
func HasSufficientCapacity(b *Backend) bool {
	if b == nil || !b.IsEligible() {
		return false
	}
	if b.Spec.MaxConns <= 0 {
		return true
	}
	return float64(b.ActiveConnections()) < float64(b.Spec.MaxConns)*0.9
}
