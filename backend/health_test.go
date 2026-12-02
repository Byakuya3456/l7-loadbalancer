package backend

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/l7-loadbalancer/config"
)

func TestCircuitBreaker_OpenHalfOpenCloseAndProbeFailure(t *testing.T) {
	reg := NewRegistry()
	b, err := reg.Register(BackendSpec{
		Name:   "svc",
		URL:    "http://10.0.0.1:8080",
		Source: SourceConfig,
	})
	if err != nil {
		t.Fatal(err)
	}

	now := time.Now()
	cb := NewCircuitBreakerManager(config.CircuitBreakerConfig{
		Enabled:             true,
		ConsecutiveFailures: 3,
		OpenDuration:        10 * time.Second,
		HalfOpenMaxProbes:   2,
	}, reg)
	cb.nowFn = func() time.Time { return now }

	// 2 failures stay CLOSED
	cb.RecordFailure(b.ID)
	cb.RecordFailure(b.ID)
	if cb.State(b.ID) != CircuitClosed {
		t.Fatalf("state = %s, want CLOSED", cb.State(b.ID))
	}

	// 3rd failure opens the circuit and updates Registry eligibility
	cb.RecordFailure(b.ID)
	if cb.State(b.ID) != CircuitOpen {
		t.Fatalf("state = %s, want OPEN", cb.State(b.ID))
	}
	if got, _ := reg.Get(b.ID); got.IsEligible() {
		t.Fatal("OPEN circuit backend must be ineligible")
	}
	if cb.AllowRequest(b.ID) {
		t.Fatal("OPEN circuit should reject requests before OpenDuration")
	}

	// Advance past OpenDuration -> HALF_OPEN allows limited probes
	now = now.Add(11 * time.Second)
	if !cb.AllowRequest(b.ID) {
		t.Fatal("expected first HALF_OPEN probe to be allowed")
	}
	if cb.State(b.ID) != CircuitHalfOpen {
		t.Fatalf("state = %s, want HALF_OPEN", cb.State(b.ID))
	}
	if !cb.AllowRequest(b.ID) {
		t.Fatal("expected second HALF_OPEN probe to be allowed")
	}
	if cb.AllowRequest(b.ID) {
		t.Fatal("expected third concurrent HALF_OPEN probe to be rejected")
	}

	// One probe failure immediately re-opens
	cb.RecordFailure(b.ID)
	if cb.State(b.ID) != CircuitOpen {
		t.Fatalf("state = %s, want OPEN after failed probe", cb.State(b.ID))
	}

	// Advance again -> HALF_OPEN -> 2 consecutive probe successes -> CLOSED
	now = now.Add(11 * time.Second)
	if !cb.AllowRequest(b.ID) || !cb.AllowRequest(b.ID) {
		t.Fatal("expected probes to be allowed after second open duration")
	}
	cb.RecordSuccess(b.ID)
	cb.RecordSuccess(b.ID)
	if cb.State(b.ID) != CircuitClosed {
		t.Fatalf("state = %s, want CLOSED after successful probes", cb.State(b.ID))
	}
	if got, _ := reg.Get(b.ID); !got.IsEligible() {
		t.Fatal("CLOSED circuit backend should be eligible again")
	}
}

func TestHealthMonitor_ActiveProbeFailureAndRecovery(t *testing.T) {
	var healthy atomic.Bool
	healthy.Store(false)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if healthy.Load() {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer srv.Close()

	reg := NewRegistry()
	b, err := reg.Register(BackendSpec{
		Name:       "worker",
		URL:        srv.URL,
		Source:     SourceConfig,
		HealthPath: "/healthz",
	})
	if err != nil {
		t.Fatal(err)
	}

	cb := NewCircuitBreakerManager(config.CircuitBreakerConfig{
		Enabled:             true,
		ConsecutiveFailures: 5,
		OpenDuration:        1 * time.Second,
		HalfOpenMaxProbes:   2,
	}, reg)
	hm := NewHealthMonitor(config.HealthConfig{
		ActiveEnabled:     true,
		Timeout:           500 * time.Millisecond,
		Path:              "/healthz",
		FailureThreshold:  2,
		RecoveryThreshold: 2,
		ProbeConcurrency:  2,
	}, reg, cb)

	ctx := context.Background()
	hm.ProbeOnce(ctx)
	if got, _ := reg.Get(b.ID); got.HealthStatus != HealthDegraded {
		t.Fatalf("after 1 failure: HealthStatus=%s, want DEGRADED", got.HealthStatus)
	}
	hm.ProbeOnce(ctx)
	if got, _ := reg.Get(b.ID); got.HealthStatus != HealthUnhealthy || got.IsEligible() {
		t.Fatalf("after 2 failures: HealthStatus=%s eligible=%v, want UNHEALTHY/false", got.HealthStatus, got.IsEligible())
	}

	// Recover upstream
	healthy.Store(true)
	hm.ProbeOnce(ctx)
	if got, _ := reg.Get(b.ID); got.LifecycleState != StateRecovering {
		t.Fatalf("after 1 success: LifecycleState=%s, want RECOVERING", got.LifecycleState)
	}
	hm.ProbeOnce(ctx)
	if got, _ := reg.Get(b.ID); got.HealthStatus != HealthHealthy || !got.IsEligible() {
		t.Fatalf("after 2 successes: HealthStatus=%s eligible=%v, want HEALTHY/true", got.HealthStatus, got.IsEligible())
	}
}

func TestHealthMonitor_PassiveHTTP500StormAndSlowLatency(t *testing.T) {
	reg := NewRegistry()
	b1, _ := reg.Register(BackendSpec{Name: "err-node", URL: "http://10.0.0.1:8080", Source: SourceConfig})
	b2, _ := reg.Register(BackendSpec{Name: "slow-node", URL: "http://10.0.0.2:8080", Source: SourceConfig})

	hm := NewHealthMonitor(config.HealthConfig{
		PassiveEnabled:         true,
		PassiveWindow:          10 * time.Second,
		PassiveErrorThreshold:  0.5,
		PassiveMinSamples:      5,
		PassiveLatencyDegraded: 100 * time.Millisecond,
	}, reg, nil)

	for i := 0; i < 6; i++ {
		hm.RecordOutcome(b1.ID, http.StatusInternalServerError, 5*time.Millisecond, nil)
	}
	if got, _ := reg.Get(b1.ID); got.HealthStatus != HealthUnhealthy || got.IsEligible() {
		t.Fatalf("err-node HealthStatus=%s eligible=%v, want UNHEALTHY/false", got.HealthStatus, got.IsEligible())
	}

	for i := 0; i < 6; i++ {
		hm.RecordOutcome(b2.ID, http.StatusOK, 250*time.Millisecond, nil)
	}
	if got, _ := reg.Get(b2.ID); got.HealthStatus != HealthDegraded {
		t.Fatalf("slow-node HealthStatus=%s, want DEGRADED", got.HealthStatus)
	}
}
