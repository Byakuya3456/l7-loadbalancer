package routing

import (
	"context"
	"strings"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
	"github.com/l7-loadbalancer/inference"
)

// AIRouter wraps LayaEngine inference over <= 15 eligible candidates with
// calibrated softmax confidence gating and deterministic fallback reporting.
type AIRouter struct {
	engine *inference.LayaEngine
	cfg    *config.Config
}

// NewAIRouter constructs an AIRouter.
func NewAIRouter(engine *inference.LayaEngine, cfg *config.Config) *AIRouter {
	return &AIRouter{engine: engine, cfg: cfg}
}

// Select runs bounded Laya inference over at most 15 ranked eligible candidates.
func (a *AIRouter) Select(rctx RouteContext, eligible []*backend.Backend) (chosen *backend.Backend, conf float64, candIDs []string, lowConf, infErr, infTimeout bool) {
	if a.engine == nil || rctx.Request == nil || len(eligible) == 0 {
		return nil, 0, nil, false, false, false
	}

	subSnap := &backend.BackendSnapshot{All: eligible}
	candidates, _ := backend.SelectCandidates(subSnap, backend.DefaultMaxONNXCandidates)
	if len(candidates) == 0 {
		return nil, 0, nil, false, false, false
	}

	schemas := make([]inference.CandidateSchema, len(candidates))
	candIDs = make([]string, len(candidates))
	for i, c := range candidates {
		schemas[i] = c.Schema
		candIDs[i] = c.Backend.ID
	}

	logits, err := a.engine.InferCandidates(rctx.Request.Context(), rctx.Request, schemas)
	if err != nil {
		if isTimeoutErr(err) {
			return nil, 0, candIDs, false, false, true
		}
		return nil, 0, candIDs, false, true, false
	}

	_, topIdx, topProb := inference.CalibratedSoftmax(logits, a.cfg.Temperature)
	if topProb < a.cfg.ConfidenceThreshold {
		return nil, topProb, candIDs, true, false, false
	}

	if topIdx < 0 || topIdx >= len(candidates) {
		return nil, topProb, candIDs, false, true, false
	}

	b := candidates[topIdx].Backend
	if !b.IsEligible() {
		return nil, topProb, candIDs, false, false, false
	}
	return b, topProb, candIDs, false, false, false
}

func isTimeoutErr(err error) bool {
	if err == nil {
		return false
	}
	if err == context.DeadlineExceeded {
		return true
	}
	s := strings.ToLower(err.Error())
	return strings.Contains(s, "timeout") || strings.Contains(s, "deadline")
}
