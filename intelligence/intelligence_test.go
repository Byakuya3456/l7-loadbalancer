package intelligence

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
	"github.com/l7-loadbalancer/observability"
	"github.com/l7-loadbalancer/routing"
)

func TestExplainer_SanitizesSensitiveQueryAndHeaders(t *testing.T) {
	reg := backend.NewRegistry()
	b, _ := reg.Register(backend.BackendSpec{Name: "gpu", URL: "http://10.0.0.1:80"})

	exp := NewExplainer(4, nil, nil, nil)
	req := httptest.NewRequest(http.MethodPost, "/api/infer?secret_token=abc123", nil)
	req.Header.Set("Authorization", "Bearer super-secret")

	exp.Record(req, routing.RouteDecision{
		Backend:         b,
		Strategy:        routing.AlgoAI,
		Confidence:      0.93,
		CandidateIDs:    []string{b.ID},
		DecisionLatency: 1200 * time.Microsecond,
	}, reg.Snapshot())

	out := exp.RecentExplanations(10).(map[string]any)
	decs := out["decisions"].([]RouteExplanation)
	if len(decs) != 1 {
		t.Fatalf("expected 1 explanation, got %d", len(decs))
	}
	if decs[0].Path != "/api/infer" {
		t.Fatalf("expected sanitized path /api/infer without query string, got %q", decs[0].Path)
	}
	if decs[0].AIConfidence != 0.93 || decs[0].SelectedBackend != "gpu" {
		t.Fatalf("unexpected explanation fields: %+v", decs[0])
	}
}

func TestAnomalyDetector_FlagsSpikeAndErrorSurge(t *testing.T) {
	det := NewAnomalyDetector(2.5)
	for i := 0; i < 8; i++ {
		anomalies := det.Observe(TrafficObservation{
			RequestsPerSec: 100 + float64(i%2),
			ErrorRate:      0.01,
			AvgLatencyMs:   5.0,
			FallbackRate:   0.02,
		})
		if len(anomalies) != 0 {
			t.Fatalf("unexpected baseline anomaly: %+v", anomalies)
		}
	}

	anomalies := det.Observe(TrafficObservation{
		RequestsPerSec: 800,
		ErrorRate:      0.45,
		AvgLatencyMs:   150,
		FallbackRate:   0.80,
	})
	if len(anomalies) < 3 {
		t.Fatalf("expected multiple anomalies on surge, got %+v", anomalies)
	}
}

func TestCapacityPredictor_DetectsSaturation(t *testing.T) {
	reg := backend.NewRegistry()
	b, _ := reg.Register(backend.BackendSpec{Name: "api", URL: "http://10.0.0.1:80", MaxConns: 100})
	pred := NewCapacityPredictor(0.85)

	snap := reg.Snapshot()
	snap.GetByID(b.ID).Counters.ActiveConnections.Store(50)
	_ = pred.Evaluate(reg.Snapshot())

	snap.GetByID(b.ID).Counters.ActiveConnections.Store(70)
	_ = pred.Evaluate(reg.Snapshot())

	snap.GetByID(b.ID).Counters.ActiveConnections.Store(90)
	fcs := pred.Evaluate(reg.Snapshot())
	if len(fcs) != 1 || !fcs[0].Saturated || !fcs[0].PredictedSaturation {
		t.Fatalf("expected saturation detection, got %+v", fcs)
	}
}

func TestRoutingOptimizer_RecommendOnlyVsBoundedAutoAndRollback(t *testing.T) {
	reg := backend.NewRegistry()
	b, _ := reg.Register(backend.BackendSpec{Name: "api", URL: "http://10.0.0.1:80", Weight: 5, MaxConns: 100})
	_ = reg.SetHealth(b.ID, backend.HealthHealthy, backend.StateHealthy)

	// 1. Default recommend_only must NOT mutate weights
	optRec := NewRoutingOptimizer(config.IntelligenceConfig{
		Mode:      "recommend_only",
		MinWeight: 1,
		MaxWeight: 10,
		Cooldown:  time.Second,
	}, reg, nil)
	snap := reg.Snapshot()
	fcs := []CapacityForecast{{BackendID: b.ID, BackendName: b.Name, Utilization: 0.90, Saturated: true}}
	recs := optRec.Evaluate(snap, fcs)
	if len(recs) != 1 || recs[0].Applied || recs[0].TargetWeight != 4 {
		t.Fatalf("expected unapplied recommendation to weight 4, got %+v", recs)
	}
	if got, _ := reg.Get(b.ID); got.Spec.Weight != 5 {
		t.Fatalf("recommend_only mutated weight to %d", got.Spec.Weight)
	}

	// 2. bounded_auto applies bounded weight change, honors cooldown, and supports rollback
	var auditBuf bytes.Buffer
	now := time.Now()
	optAuto := NewRoutingOptimizer(config.IntelligenceConfig{
		Mode:      "bounded_auto",
		MinWeight: 1,
		MaxWeight: 10,
		Cooldown:  30 * time.Second,
	}, reg, observability.NewEventLogger(&auditBuf))
	optAuto.nowFn = func() time.Time { return now }

	recs = optAuto.Evaluate(reg.Snapshot(), fcs)
	if len(recs) != 1 || !recs[0].Applied {
		t.Fatalf("expected bounded_auto to apply adjustment, got %+v", recs)
	}
	if got, _ := reg.Get(b.ID); got.Spec.Weight != 4 {
		t.Fatalf("expected weight 4 after bounded_auto, got %d", got.Spec.Weight)
	}

	// Immediate second evaluation must be blocked by cooldown
	recs2 := optAuto.Evaluate(reg.Snapshot(), fcs)
	if len(recs2) != 1 || recs2[0].Applied {
		t.Fatalf("expected cooldown to block immediate second adjustment, got %+v", recs2)
	}

	// Rollback restores original weight 5
	if reverted := optAuto.Rollback(); reverted != 1 {
		t.Fatalf("expected 1 reverted change, got %d", reverted)
	}
	if got, _ := reg.Get(b.ID); got.Spec.Weight != 5 {
		t.Fatalf("expected weight 5 after rollback, got %d", got.Spec.Weight)
	}
}
