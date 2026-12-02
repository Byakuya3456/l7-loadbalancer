package api

import (
	"encoding/json"
	"net/http"

	"github.com/l7-loadbalancer/discovery"
)

// ExplainProvider supplies sanitized routing explanations and intelligence insights.
type ExplainProvider interface {
	RecentExplanations(limit int) any
}

func (s *Server) handleHealthz(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ok"))
}

func (s *Server) handleReadyz(w http.ResponseWriter, _ *http.Request) {
	snap := s.registry.Snapshot()
	ready := false
	for _, b := range snap.Eligible {
		if b.Name != "quarantine" {
			ready = true
			break
		}
	}
	if !ready {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{
			"ready":            false,
			"eligible_count":   0,
			"registered_count": snap.Len(),
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"ready":            true,
		"eligible_count":   snap.EligibleLen(),
		"registered_count": snap.Len(),
	})
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	if s.metrics == nil {
		writeError(w, http.StatusServiceUnavailable, "metrics not initialized")
		return
	}
	s.metrics.SyncSnapshot(s.registry.Snapshot())
	if s.discovery != nil {
		s.metrics.RecordDiscoveryStatus(s.discovery.Statuses())
	}
	s.metrics.Handler().ServeHTTP(w, r)
}

func (s *Server) handleDiscoveryStatus(w http.ResponseWriter, _ *http.Request, _ string) {
	var statuses []discovery.ProviderStatus
	if s.discovery != nil {
		statuses = s.discovery.Statuses()
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"providers": statuses,
	})
}

func (s *Server) handleDiscoveryReload(w http.ResponseWriter, r *http.Request, actor string) {
	if s.discovery == nil {
		writeJSON(w, http.StatusOK, map[string]any{"reloaded": false, "reason": "no discovery manager"})
		return
	}
	if err := s.discovery.Reload(r.Context()); err != nil {
		s.logAdmin(actor, "discovery.reload", "all", "error", err.Error())
		writeError(w, http.StatusInternalServerError, "discovery reload failed")
		return
	}
	s.logAdmin(actor, "discovery.reload", "all", "ok", "")
	writeJSON(w, http.StatusOK, map[string]any{
		"reloaded":  true,
		"providers": s.discovery.Statuses(),
	})
}

func (s *Server) handleRoutingExplain(w http.ResponseWriter, _ *http.Request, _ string) {
	if s.explainer != nil {
		writeJSON(w, http.StatusOK, map[string]any{
			"explanations": s.explainer.RecentExplanations(50),
		})
		return
	}
	snap := s.registry.Snapshot()
	writeJSON(w, http.StatusOK, map[string]any{
		"algorithm":    s.cfg.Routing.Algorithm,
		"ai_enabled":   s.cfg.EnableAIRouting,
		"eligible":     snap.EligibleLen(),
		"total":        snap.Len(),
		"explanations": []any{},
	})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
