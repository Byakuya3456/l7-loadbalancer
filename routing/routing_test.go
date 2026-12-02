package routing

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
)

func TestWeightedRoundRobin_Distribution(t *testing.T) {
	reg := backend.NewRegistry()
	_, _ = reg.Register(backend.BackendSpec{Name: "w1", URL: "http://10.0.0.1:80", Weight: 1})
	_, _ = reg.Register(backend.BackendSpec{Name: "w2", URL: "http://10.0.0.2:80", Weight: 2})
	_, _ = reg.Register(backend.BackendSpec{Name: "w3", URL: "http://10.0.0.3:80", Weight: 3})

	snap := reg.Snapshot()
	wrr := NewWeightedRoundRobin()
	counts := map[string]int{}
	for i := 0; i < 60; i++ {
		b := wrr.Select(RouteContext{}, snap.Eligible)
		counts[b.Name]++
	}
	if counts["w1"] != 10 || counts["w2"] != 20 || counts["w3"] != 30 {
		t.Fatalf("unexpected WRR counts: %+v", counts)
	}
}

func TestLeastConnections_PicksLeastLoaded(t *testing.T) {
	reg := backend.NewRegistry()
	b1, _ := reg.Register(backend.BackendSpec{Name: "busy", URL: "http://10.0.0.1:80", Weight: 1})
	b2, _ := reg.Register(backend.BackendSpec{Name: "idle", URL: "http://10.0.0.2:80", Weight: 1})

	snap := reg.Snapshot()
	snap.GetByID(b1.ID).Counters.ActiveConnections.Store(25)
	snap.GetByID(b2.ID).Counters.ActiveConnections.Store(2)

	lc := &LeastConnections{MetricStaleAfter: 30 * time.Second}
	chosen := lc.Select(RouteContext{}, snap.Eligible)
	if chosen == nil || chosen.ID != b2.ID {
		t.Fatalf("expected idle backend %s, got %v", b2.ID, chosen)
	}
}

func TestSessionAffinity_ClientIPAndAutomaticInvalidation(t *testing.T) {
	reg := backend.NewRegistry()
	b1, _ := reg.Register(backend.BackendSpec{Name: "n1", URL: "http://10.0.0.1:80"})
	b2, _ := reg.Register(backend.BackendSpec{Name: "n2", URL: "http://10.0.0.2:80"})

	cfg := config.DefaultConfig()
	cfg.EnableAIRouting = false
	cfg.Routing.Algorithm = AlgoRoundRobin
	cfg.Sessions = config.SessionConfig{
		Strategy:   "client_ip",
		TTL:        5 * time.Minute,
		MaxEntries: 100,
	}

	pipe := NewPipeline(cfg, nil, nil)
	req := httptest.NewRequest(http.MethodGet, "/chat", nil)
	req.RemoteAddr = "203.0.113.42:54321"

	d1 := pipe.Route(RouteContext{Request: req, ClientIP: "203.0.113.42"}, reg.Snapshot())
	if d1.Backend == nil {
		t.Fatal("expected backend")
	}
	pinnedID := d1.Backend.ID

	// Subsequent requests with same IP must stick to the same backend.
	for i := 0; i < 5; i++ {
		d := pipe.Route(RouteContext{Request: req, ClientIP: "203.0.113.42"}, reg.Snapshot())
		if !d.AffinityHit || d.Backend.ID != pinnedID {
			t.Fatalf("expected affinity hit to %s, got %v (hit=%v)", pinnedID, d.Backend, d.AffinityHit)
		}
	}

	// Disable the pinned backend -> affinity must automatically invalidate and route to the other.
	_ = reg.SetAdminState(pinnedID, backend.AdminDisabled)
	otherID := b1.ID
	if pinnedID == b1.ID {
		otherID = b2.ID
	}
	dFailover := pipe.Route(RouteContext{Request: req, ClientIP: "203.0.113.42"}, reg.Snapshot())
	if dFailover.Backend == nil || dFailover.Backend.ID != otherID {
		t.Fatalf("expected failover to %s, got %v", otherID, dFailover.Backend)
	}
}

func TestSessionAffinity_CookieBoundedMemory(t *testing.T) {
	aff := NewSessionAffinity(config.SessionConfig{
		Strategy:   "cookie",
		CookieName: "sid",
		TTL:        time.Minute,
		MaxEntries: 3,
	})
	for i := 0; i < 10; i++ {
		aff.put(fmt.Sprintf("k%d", i), fmt.Sprintf("b%d", i))
	}
	aff.mu.Lock()
	n := len(aff.entries)
	aff.mu.Unlock()
	if n != 3 {
		t.Fatalf("expected bounded affinity cache size 3, got %d", n)
	}
}

func TestTopologyAware_LocalZoneThenRegionThenGlobalFallback(t *testing.T) {
	reg := backend.NewRegistry()
	zLocal, _ := reg.Register(backend.BackendSpec{Name: "local-z", URL: "http://10.0.1.1:80", Region: "us-east", Zone: "us-east-1a", MaxConns: 10})
	zPeer, _ := reg.Register(backend.BackendSpec{Name: "peer-z", URL: "http://10.0.1.2:80", Region: "us-east", Zone: "us-east-1b", MaxConns: 10})
	zRemote, _ := reg.Register(backend.BackendSpec{Name: "remote", URL: "http://10.0.2.1:80", Region: "eu-west", Zone: "eu-west-1a", MaxConns: 10})

	snap := reg.Snapshot()
	// 1. Local zone healthy & has capacity -> pick local-z only
	pool := FilterTopology(snap.Eligible, "us-east", "us-east-1a")
	if len(pool) != 1 || pool[0].ID != zLocal.ID {
		t.Fatalf("expected local zone backend, got %+v", pool)
	}

	// 2. Local zone near capacity (9/10 >= 90%) -> fall back to local region peer zone
	snap.GetByID(zLocal.ID).Counters.ActiveConnections.Store(9)
	pool = FilterTopology(snap.Eligible, "us-east", "us-east-1a")
	if len(pool) != 1 || pool[0].ID != zPeer.ID {
		t.Fatalf("expected peer zone in local region, got %+v", pool)
	}

	// 3. Peer zone also saturated -> global fallback
	snap.GetByID(zPeer.ID).Counters.ActiveConnections.Store(9)
	pool = FilterTopology(snap.Eligible, "us-east", "us-east-1a")
	foundRemote := false
	for _, b := range pool {
		if b.ID == zRemote.ID {
			foundRemote = true
		}
	}
	if !foundRemote {
		t.Fatalf("expected remote backend in global fallback pool, got %+v", pool)
	}
}
