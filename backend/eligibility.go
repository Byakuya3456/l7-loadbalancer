package backend

import (
	"sort"

	"github.com/l7-loadbalancer/inference"
)

// DefaultMaxONNXCandidates enforces the Laya decision model's strict 15-option ceiling.
const DefaultMaxONNXCandidates = 15

// CandidateEntry pairs a selected Backend with its Laya schema descriptor.
type CandidateEntry struct {
	Slot    int
	Backend *Backend
	Schema  inference.CandidateSchema
}

// ExcludedBackend records why a registered backend was omitted from routing candidates.
type ExcludedBackend struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Reason string `json:"reason"`
}

// FilterEligible returns all backends in snap that pass deterministic eligibility checks,
// along with exclusion reasons for ineligible backends.
func FilterEligible(snap *BackendSnapshot) (eligible []*Backend, excluded []ExcludedBackend) {
	if snap == nil || len(snap.All) == 0 {
		return nil, nil
	}
	eligible = make([]*Backend, 0, len(snap.All))
	for _, b := range snap.All {
		if reason := b.IneligibilityReason(); reason != "" {
			excluded = append(excluded, ExcludedBackend{
				ID:     b.ID,
				Name:   b.Name,
				Reason: reason,
			})
			continue
		}
		eligible = append(eligible, b)
	}
	return eligible, excluded
}

// SelectCandidates filters ineligible backends, ranks eligible backends by health,
// weight, and available capacity, and selects at most maxCandidates (<= 15) for
// the Laya ONNX model while preserving stable Backend.ID mappings.
func SelectCandidates(snap *BackendSnapshot, maxCandidates int) ([]CandidateEntry, []ExcludedBackend) {
	if maxCandidates <= 0 || maxCandidates > DefaultMaxONNXCandidates {
		maxCandidates = DefaultMaxONNXCandidates
	}

	eligible, excluded := FilterEligible(snap)
	if len(eligible) == 0 {
		return nil, excluded
	}

	ranked := make([]*Backend, len(eligible))
	copy(ranked, eligible)

	if len(ranked) > maxCandidates {
		sort.SliceStable(ranked, func(i, j int) bool {
			si, sj := candidateScore(ranked[i]), candidateScore(ranked[j])
			if si != sj {
				return si > sj
			}
			return ranked[i].ID < ranked[j].ID
		})
		for _, dropped := range ranked[maxCandidates:] {
			excluded = append(excluded, ExcludedBackend{
				ID:     dropped.ID,
				Name:   dropped.Name,
				Reason: "onnx_candidate_cap_15",
			})
		}
		ranked = ranked[:maxCandidates]
	}

	out := make([]CandidateEntry, len(ranked))
	for i, b := range ranked {
		out[i] = CandidateEntry{
			Slot:    i,
			Backend: b,
			Schema: inference.CandidateSchema{
				Name:        b.Name,
				Description: b.Spec.Description,
			},
		}
	}
	return out, excluded
}

func candidateScore(b *Backend) float64 {
	score := 100.0
	// Ensure quarantine/security bucket stays available in AI candidate pool when present.
	if b.Name == "quarantine" {
		score += 1000.0
	}
	switch b.HealthStatus {
	case HealthHealthy:
		score += 50.0
	case HealthUnknown:
		score += 25.0
	case HealthDegraded:
		score -= 20.0
	}
	if b.CircuitState == CircuitHalfOpen {
		score -= 30.0
	}
	w := b.Spec.Weight
	if w <= 0 {
		w = 1
	}
	score += float64(w) * 2.0
	active := float64(b.ActiveConnections())
	score -= active * 0.5
	if b.Telemetry.AvgLatencyMs > 0 {
		score -= b.Telemetry.AvgLatencyMs * 0.1
	}
	return score
}
