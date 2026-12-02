package backend

import (
	"context"
	"testing"
	"time"
)

func TestDrainer_GracefulDrainWaitsForInFlightAndRemoves(t *testing.T) {
	reg := NewRegistry()
	b, err := reg.Register(BackendSpec{
		Name:   "svc",
		URL:    "http://10.0.0.10:8080",
		Source: SourceConfig,
	})
	if err != nil {
		t.Fatal(err)
	}

	snap := reg.Snapshot()
	live := snap.GetByID(b.ID)
	live.Counters.ActiveConnections.Store(2)

	drainer := NewDrainer(reg, 2*time.Second)

	// Simulate in-flight requests finishing after 60ms
	go func() {
		time.Sleep(60 * time.Millisecond)
		live.Counters.ActiveConnections.Store(0)
	}()

	res, err := drainer.Drain(context.Background(), b.ID, 500*time.Millisecond, true)
	if err != nil {
		t.Fatalf("Drain: %v", err)
	}
	if res.TimedOut || res.RemainingHTTP != 0 || !res.Removed {
		t.Fatalf("unexpected DrainResult: %+v", res)
	}
	if _, ok := reg.Get(b.ID); ok {
		t.Fatal("expected backend to be removed after drain")
	}
}

func TestDrainer_TimeoutReportsHijackedSeparately(t *testing.T) {
	reg := NewRegistry()
	b, _ := reg.Register(BackendSpec{
		Name:   "ws-svc",
		URL:    "http://10.0.0.11:8080",
		Source: SourceConfig,
	})

	live := reg.Snapshot().GetByID(b.ID)
	live.Counters.ActiveConnections.Store(1)
	live.Counters.HijackedConns.Store(3)

	drainer := NewDrainer(reg, 40*time.Millisecond)
	res, err := drainer.Drain(context.Background(), b.ID, 40*time.Millisecond, false)
	if err != nil {
		t.Fatalf("Drain: %v", err)
	}
	if !res.TimedOut || res.RemainingHTTP != 1 || res.RemainingHijack != 3 || res.Removed {
		t.Fatalf("unexpected timeout DrainResult: %+v", res)
	}
	if got, _ := reg.Get(b.ID); got.AdminState != AdminDraining || got.IsEligible() {
		t.Fatalf("expected AdminDraining and ineligible, got %s/%v", got.AdminState, got.IsEligible())
	}
}

func TestCapacityScore_DiscountsStaleMetrics(t *testing.T) {
	now := time.Now()
	fresh := &Backend{
		ID:           "fresh",
		AdminState:   AdminEnabled,
		HealthStatus: HealthHealthy,
		CircuitState: CircuitClosed,
		Spec:         BackendSpec{Weight: 1, MaxConns: 100},
		Telemetry: Telemetry{
			CPUUsage:          0.95,
			LastMetricsUpdate: now.Add(-5 * time.Second),
		},
	}
	stale := &Backend{
		ID:           "stale",
		AdminState:   AdminEnabled,
		HealthStatus: HealthHealthy,
		CircuitState: CircuitClosed,
		Spec:         BackendSpec{Weight: 1, MaxConns: 100},
		Telemetry: Telemetry{
			CPUUsage:          0.95,
			LastMetricsUpdate: now.Add(-5 * time.Minute),
		},
	}

	sFresh := CapacityScore(fresh, 30*time.Second, now)
	sStale := CapacityScore(stale, 30*time.Second, now)
	if sStale <= sFresh {
		t.Fatalf("expected stale high-CPU metric to be discounted: stale=%v fresh=%v", sStale, sFresh)
	}
}
