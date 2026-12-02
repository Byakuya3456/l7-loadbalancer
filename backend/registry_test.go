package backend

import (
	"fmt"
	"sync"
	"testing"
)

func TestRegistry_RegisterAndPreservesAdminAcrossDiscoveryUpdate(t *testing.T) {
	reg := NewRegistry()
	b, err := reg.Register(BackendSpec{
		Name:     "api",
		URL:      "http://10.0.1.1:8080",
		Source:   SourceDocker,
		SourceID: "container-1",
		Weight:   2,
	})
	if err != nil {
		t.Fatalf("Register: %v", err)
	}
	if err := reg.SetAdminState(b.ID, AdminDisabled); err != nil {
		t.Fatalf("SetAdminState: %v", err)
	}

	// Simulate discovery update on the same source/identity.
	added, updated, removed, err := reg.ReconcileSource(SourceDocker, []BackendSpec{
		{
			Name:     "api",
			URL:      "http://10.0.1.1:8080",
			SourceID: "container-1",
			Weight:   5,
			Region:   "us-east",
		},
	})
	if err != nil {
		t.Fatalf("ReconcileSource: %v", err)
	}
	if added != 0 || updated != 1 || removed != 0 {
		t.Fatalf("reconcile counts = (%d,%d,%d), want (0,1,0)", added, updated, removed)
	}

	got, ok := reg.Get(b.ID)
	if !ok {
		t.Fatal("expected backend to still exist")
	}
	if got.AdminState != AdminDisabled {
		t.Fatalf("discovery overwritten AdminState: got %s, want DISABLED", got.AdminState)
	}
	if got.Spec.Weight != 5 || got.Spec.Region != "us-east" {
		t.Fatalf("spec was not updated: %+v", got.Spec)
	}
	if got.IsEligible() {
		t.Fatal("disabled backend must not be eligible")
	}
}

func TestRegistry_SupportsOver15BackendsAndSelects15ForONNX(t *testing.T) {
	reg := NewRegistry()
	const total = 60
	for i := 0; i < total; i++ {
		_, err := reg.Register(BackendSpec{
			Name:   fmt.Sprintf("svc-%02d", i),
			URL:    fmt.Sprintf("http://10.0.2.%d:8080", i+1),
			Source: SourceConfig,
			Weight: (i % 5) + 1,
		})
		if err != nil {
			t.Fatalf("Register %d: %v", i, err)
		}
	}

	snap := reg.Snapshot()
	if snap.Len() != total {
		t.Fatalf("Snapshot.Len() = %d, want %d", snap.Len(), total)
	}

	// Mark 5 backends unhealthy or circuit-open; they must be excluded before the 15-cap.
	for i := 0; i < 3; i++ {
		if err := reg.SetHealth(snap.All[i].ID, HealthUnhealthy, StateUnhealthy); err != nil {
			t.Fatal(err)
		}
	}
	for i := 3; i < 5; i++ {
		if err := reg.SetCircuitState(snap.All[i].ID, CircuitOpen); err != nil {
			t.Fatal(err)
		}
	}

	snap = reg.Snapshot()
	if snap.EligibleLen() != total-5 {
		t.Fatalf("EligibleLen = %d, want %d", snap.EligibleLen(), total-5)
	}

	cands, excluded := SelectCandidates(snap, DefaultMaxONNXCandidates)
	if len(cands) != 15 {
		t.Fatalf("SelectCandidates returned %d, want 15", len(cands))
	}
	for _, c := range cands {
		if !c.Backend.IsEligible() {
			t.Errorf("selected ineligible backend %s", c.Backend.ID)
		}
	}
	// 5 ineligible + (55 - 15) capped = 45 excluded
	if len(excluded) != 45 {
		t.Fatalf("excluded count = %d, want 45", len(excluded))
	}
}

func TestRegistry_ConcurrentReadsAndWrites(t *testing.T) {
	reg := NewRegistry()
	for i := 0; i < 20; i++ {
		_, err := reg.Register(BackendSpec{
			Name:   fmt.Sprintf("init-%d", i),
			URL:    fmt.Sprintf("http://10.0.3.%d:8080", i+1),
			Source: SourceConfig,
		})
		if err != nil {
			t.Fatal(err)
		}
	}

	var wg sync.WaitGroup
	// Concurrent readers
	for r := 0; r < 16; r++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				snap := reg.Snapshot()
				_, _ = SelectCandidates(snap, DefaultMaxONNXCandidates)
			}
		}()
	}

	// Concurrent writers
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				b, err := reg.Register(BackendSpec{
					Name:     fmt.Sprintf("dyn-%d-%d", worker, i),
					URL:      fmt.Sprintf("http://10.1.%d.%d:8080", worker, i+1),
					Source:   SourceDNS,
					SourceID: fmt.Sprintf("%d-%d", worker, i),
				})
				if err == nil && i%2 == 0 {
					_ = reg.SetHealth(b.ID, HealthDegraded, StateDegraded)
					reg.Remove(b.ID)
				}
			}
		}(w)
	}

	wg.Wait()
}
