package benchmark

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"
	"time"

	"github.com/l7-loadbalancer/config"
	"github.com/l7-loadbalancer/inference"
	"github.com/l7-loadbalancer/proxy"
)

func newBenchRouter(b *testing.B, enableAI bool) (*proxy.Router, func()) {
	b.Helper()
	names := []string{"gpu_cluster", "standard_nodes", "quarantine"}
	servers := make([]*httptest.Server, 0, len(names))
	backends := make([]config.Backend, 0, len(names))
	for _, name := range names {
		n := name
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("X-Backend", n)
			w.WriteHeader(http.StatusOK)
		}))
		servers = append(servers, srv)
		backends = append(backends, config.Backend{Name: n, URL: srv.URL})
	}

	cfg := config.DefaultConfig()
	cfg.Backends = backends
	cfg.EnableAIRouting = enableAI
	cfg.InferenceWorkers = 4
	cfg.InferenceTimeout = 10 * time.Millisecond
	cfg.AllowPrivateBackends = true

	engine, err := inference.NewLayaEngine(cfg, len(backends))
	if err != nil {
		b.Fatalf("NewLayaEngine: %v", err)
	}
	router, err := proxy.NewRouter(cfg, engine)
	if err != nil {
		b.Fatalf("NewRouter: %v", err)
	}

	cleanup := func() {
		engine.Shutdown()
		for _, s := range servers {
			s.Close()
		}
	}
	return router, cleanup
}

func BenchmarkRouter_RoundRobin(b *testing.B) {
	router, cleanup := newBenchRouter(b, false)
	defer cleanup()

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		i := 0
		for pb.Next() {
			req := httptest.NewRequest(http.MethodGet, fmt.Sprintf("/api/items/%d", i%100), nil)
			w := httptest.NewRecorder()
			router.ServeHTTP(w, req)
			i++
		}
	})
}

func BenchmarkRouter_AIMock(b *testing.B) {
	router, cleanup := newBenchRouter(b, true)
	defer cleanup()

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		i := 0
		for pb.Next() {
			req := httptest.NewRequest(http.MethodGet, fmt.Sprintf("/api/items/%d", i%100), nil)
			w := httptest.NewRecorder()
			router.ServeHTTP(w, req)
			i++
		}
	})
}

func BenchmarkEncodeRequest(b *testing.B) {
	req := httptest.NewRequest(http.MethodPost, "/api/v1/inference?model=laya", nil)
	req.Header.Set("Authorization", "Bearer tok")
	req.Header.Set("User-Agent", "bench-client/1.0")
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		v := inference.EncodeRequest(req)
		inference.PutFeatureVector(v)
	}
}

func BenchmarkBuildLayaSequence(b *testing.B) {
	tokPath := "../laya-typed-decisions/tokenizer/tokenizer.json"
	if _, err := os.Stat(tokPath); err != nil {
		b.Skip("tokenizer.json not present")
	}
	tok, err := inference.LoadTokenizer(tokPath)
	if err != nil {
		b.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/api/v1/upload", nil)
	cands := []inference.CandidateSchema{
		{Name: "gpu_cluster", Description: "High-compute nodes"},
		{Name: "standard_nodes", Description: "Standard CRUD nodes"},
		{Name: "quarantine", Description: "Block malicious traffic"},
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = inference.BuildLayaSequence(tok, req, cands, 512, 256)
	}
}

func BenchmarkRouter_Registry20Backends(b *testing.B) {
	const total = 20
	servers := make([]*httptest.Server, 0, total)
	backends := make([]config.Backend, 0, total)
	for i := 0; i < total; i++ {
		n := fmt.Sprintf("svc-%02d", i)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("X-Backend", n)
			w.WriteHeader(http.StatusOK)
		}))
		servers = append(servers, srv)
		backends = append(backends, config.Backend{Name: n, URL: srv.URL})
	}
	defer func() {
		for _, s := range servers {
			s.Close()
		}
	}()

	cfg := config.DefaultConfig()
	cfg.Backends = backends
	cfg.EnableAIRouting = true
	cfg.InferenceWorkers = 4
	cfg.InferenceTimeout = 10 * time.Millisecond
	cfg.AllowPrivateBackends = true

	engine, err := inference.NewLayaEngine(cfg, 15)
	if err != nil {
		b.Fatal(err)
	}
	defer engine.Shutdown()

	router, err := proxy.NewRouter(cfg, engine)
	if err != nil {
		b.Fatal(err)
	}

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		i := 0
		for pb.Next() {
			req := httptest.NewRequest(http.MethodGet, fmt.Sprintf("/api/v2/items/%d", i%100), nil)
			w := httptest.NewRecorder()
			router.ServeHTTP(w, req)
			i++
		}
	})
}
