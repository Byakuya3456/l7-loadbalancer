package api

import (
	"context"
	"net/http"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
	"github.com/l7-loadbalancer/discovery"
	"github.com/l7-loadbalancer/observability"
)

// Server exposes the separate management & observability HTTP listener.
type Server struct {
	cfg       *config.Config
	registry  *backend.Registry
	drainer   *backend.Drainer
	discovery *discovery.Manager
	metrics   *observability.Metrics
	audit     *observability.EventLogger
	explainer ExplainProvider

	mux        *http.ServeMux
	httpServer *http.Server
}

// Options configures dependencies for the management Server.
type Options struct {
	Config    *config.Config
	Registry  *backend.Registry
	Drainer   *backend.Drainer
	Discovery *discovery.Manager
	Metrics   *observability.Metrics
	Audit     *observability.EventLogger
	Explainer ExplainProvider
}

// NewServer creates a management API Server bound to cfg.Admin.ListenAddr.
func NewServer(opts Options) *Server {
	s := &Server{
		cfg:       opts.Config,
		registry:  opts.Registry,
		drainer:   opts.Drainer,
		discovery: opts.Discovery,
		metrics:   opts.Metrics,
		audit:     opts.Audit,
		explainer: opts.Explainer,
		mux:       http.NewServeMux(),
	}

	s.registerRoutes()
	s.httpServer = &http.Server{
		Addr:              opts.Config.Admin.ListenAddr,
		Handler:           s.mux,
		ReadHeaderTimeout: 5 * time.Second,
		WriteTimeout:      30 * time.Second,
		IdleTimeout:       60 * time.Second,
	}
	return s
}

func (s *Server) registerRoutes() {
	s.mux.HandleFunc("GET /healthz", s.handleHealthz)
	s.mux.HandleFunc("GET /readyz", s.handleReadyz)
	s.mux.HandleFunc("GET /metrics", s.handleMetrics)

	s.mux.HandleFunc("GET /admin/backends", s.withAdminAuth("backend.list", s.handleListBackends))
	s.mux.HandleFunc("POST /admin/backends", s.withAdminAuth("backend.create", s.handleCreateBackend))
	s.mux.HandleFunc("GET /admin/backends/{id}", s.withAdminAuth("backend.get", s.handleGetBackend))
	s.mux.HandleFunc("PATCH /admin/backends/{id}", s.withAdminAuth("backend.patch", s.handlePatchBackend))
	s.mux.HandleFunc("DELETE /admin/backends/{id}", s.withAdminAuth("backend.delete", s.handleDeleteBackend))
	s.mux.HandleFunc("POST /admin/backends/{id}/drain", s.withAdminAuth("backend.drain", s.handleDrainBackend))
	s.mux.HandleFunc("POST /admin/backends/{id}/enable", s.withAdminAuth("backend.enable", s.handleEnableBackend))
	s.mux.HandleFunc("POST /admin/backends/{id}/disable", s.withAdminAuth("backend.disable", s.handleDisableBackend))

	s.mux.HandleFunc("GET /admin/discovery", s.withAdminAuth("discovery.status", s.handleDiscoveryStatus))
	s.mux.HandleFunc("POST /admin/discovery/reload", s.withAdminAuth("discovery.reload", s.handleDiscoveryReload))
	s.mux.HandleFunc("GET /admin/routing/explain", s.withAdminAuth("routing.explain", s.handleRoutingExplain))
}

// Handler returns the underlying HTTP handler (useful for httptest).
func (s *Server) Handler() http.Handler {
	return s.mux
}

// SetExplainer attaches the M6 routing explainer after construction.
func (s *Server) SetExplainer(exp ExplainProvider) {
	s.explainer = exp
}

// ListenAndServe starts the management listener.
func (s *Server) ListenAndServe() error {
	return s.httpServer.ListenAndServe()
}

// Shutdown gracefully stops the management listener.
func (s *Server) Shutdown(ctx context.Context) error {
	if s.httpServer == nil {
		return nil
	}
	return s.httpServer.Shutdown(ctx)
}
