package api

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
	"github.com/l7-loadbalancer/observability"
)

func newTestAdminServer(t *testing.T) (*Server, *backend.Registry) {
	t.Helper()
	reg := backend.NewRegistry()
	_, _ = reg.Register(backend.BackendSpec{
		Name:   "api",
		URL:    "http://127.0.0.1:9001",
		Source: backend.SourceConfig,
	})

	cfg := config.DefaultConfig()
	cfg.AllowPrivateBackends = true
	cfg.Admin.BearerToken = "secret-admin-token"

	var auditBuf bytes.Buffer
	srv := NewServer(Options{
		Config:   cfg,
		Registry: reg,
		Drainer:  backend.NewDrainer(reg, cfg.Capacity.DrainTimeout),
		Metrics:  observability.NewMetrics(),
		Audit:    observability.NewEventLogger(&auditBuf),
	})
	return srv, reg
}

func TestAdminAPI_RequiresAuth(t *testing.T) {
	srv, _ := newTestAdminServer(t)

	req := httptest.NewRequest(http.MethodGet, "/admin/backends", nil)
	w := httptest.NewRecorder()
	srv.Handler().ServeHTTP(w, req)

	if w.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated GET /admin/backends: got %d, want 401", w.Code)
	}
}

func TestAdminAPI_BackendLifecycleCRUDAndPrometheus(t *testing.T) {
	srv, reg := newTestAdminServer(t)

	// 1. Create backend via POST /admin/backends
	body := `{"name":"gpu","url":"http://127.0.0.1:9009","weight":4,"region":"us-east"}`
	req := httptest.NewRequest(http.MethodPost, "/admin/backends", strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer secret-admin-token")
	w := httptest.NewRecorder()
	srv.Handler().ServeHTTP(w, req)
	if w.Code != http.StatusCreated {
		t.Fatalf("POST /admin/backends: got %d (%s), want 201", w.Code, w.Body.String())
	}

	var created backend.Backend
	if err := json.Unmarshal(w.Body.Bytes(), &created); err != nil {
		t.Fatal(err)
	}

	// 2. Disable -> Enable -> Drain -> Delete
	for _, tc := range []struct {
		method string
		path   string
		want   int
	}{
		{http.MethodPost, "/admin/backends/" + created.ID + "/disable", http.StatusOK},
		{http.MethodPost, "/admin/backends/" + created.ID + "/enable", http.StatusOK},
		{http.MethodPatch, "/admin/backends/" + created.ID, http.StatusOK},
		{http.MethodPost, "/admin/backends/" + created.ID + "/drain", http.StatusOK},
		{http.MethodDelete, "/admin/backends/" + created.ID, http.StatusOK},
	} {
		var rBody io.Reader
		if tc.method == http.MethodPatch {
			rBody = strings.NewReader(`{"weight":8}`)
		}
		r := httptest.NewRequest(tc.method, tc.path, rBody)
		r.Header.Set("Authorization", "Bearer secret-admin-token")
		rw := httptest.NewRecorder()
		srv.Handler().ServeHTTP(rw, r)
		if rw.Code != tc.want {
			t.Fatalf("%s %s: got %d (%s), want %d", tc.method, tc.path, rw.Code, rw.Body.String(), tc.want)
		}
	}

	if _, ok := reg.Get(created.ID); ok {
		t.Fatal("expected backend to be deleted")
	}

	// 3. Readyz & Prometheus /metrics
	rReady := httptest.NewRequest(http.MethodGet, "/readyz", nil)
	wReady := httptest.NewRecorder()
	srv.Handler().ServeHTTP(wReady, rReady)
	if wReady.Code != http.StatusOK {
		t.Fatalf("GET /readyz: got %d", wReady.Code)
	}

	rMetrics := httptest.NewRequest(http.MethodGet, "/metrics", nil)
	wMetrics := httptest.NewRecorder()
	srv.Handler().ServeHTTP(wMetrics, rMetrics)
	if wMetrics.Code != http.StatusOK {
		t.Fatalf("GET /metrics: got %d", wMetrics.Code)
	}
	if !strings.Contains(wMetrics.Body.String(), "l7lb_backend_health_state") {
		t.Fatalf("Prometheus output missing l7lb_backend_health_state")
	}
}
