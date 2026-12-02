package api

import (
	"context"
	"encoding/json"
	"net/http"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
	"github.com/l7-loadbalancer/observability"
)

type registerBackendRequest struct {
	ID           string            `json:"id"`
	Name         string            `json:"name"`
	URL          string            `json:"url"`
	Description  string            `json:"description"`
	Weight       int               `json:"weight"`
	Region       string            `json:"region"`
	Zone         string            `json:"zone"`
	HealthPath   string            `json:"health_path"`
	MaxConns     int64             `json:"max_connections"`
	Tags         map[string]string `json:"tags"`
	Capabilities []string          `json:"capabilities"`
}

type patchBackendRequest struct {
	Description  *string           `json:"description"`
	Weight       *int              `json:"weight"`
	Region       *string           `json:"region"`
	Zone         *string           `json:"zone"`
	HealthPath   *string           `json:"health_path"`
	MaxConns     *int64            `json:"max_connections"`
	Tags         map[string]string `json:"tags"`
	Capabilities []string          `json:"capabilities"`
}

type drainRequest struct {
	Timeout     string `json:"timeout"`
	RemoveAfter bool   `json:"remove_after"`
}

func (s *Server) handleListBackends(w http.ResponseWriter, r *http.Request, _ string) {
	snap := s.registry.Snapshot()
	writeJSON(w, http.StatusOK, map[string]any{
		"version":  snap.Version,
		"total":    snap.Len(),
		"backends": snap.All,
	})
}

func (s *Server) handleCreateBackend(w http.ResponseWriter, r *http.Request, actor string) {
	var req registerBackendRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON payload")
		return
	}
	if req.Name == "" || req.URL == "" {
		writeError(w, http.StatusBadRequest, "name and url are required")
		return
	}

	// Enforce SSRF & scheme validation using active security config.
	checkCfg := &config.Config{
		AllowPrivateBackends:  s.cfg.AllowPrivateBackends,
		AllowedBackendSchemes: s.cfg.AllowedBackendSchemes,
		Backends:              []config.Backend{{Name: req.Name, URL: req.URL}},
	}
	if err := checkCfg.ValidateBackends(); err != nil {
		s.logAdmin(actor, "backend.create", req.Name, "rejected", err.Error())
		writeError(w, http.StatusBadRequest, "backend URL failed security validation")
		return
	}

	b, err := s.registry.Register(backend.BackendSpec{
		ID:           req.ID,
		Name:         req.Name,
		URL:          req.URL,
		Description:  req.Description,
		Source:       backend.SourceAdmin,
		Weight:       req.Weight,
		Region:       req.Region,
		Zone:         req.Zone,
		HealthPath:   req.HealthPath,
		MaxConns:     req.MaxConns,
		Tags:         req.Tags,
		Capabilities: req.Capabilities,
	})
	if err != nil {
		writeError(w, http.StatusBadRequest, "failed to register backend")
		return
	}

	s.logAdmin(actor, "backend.create", b.ID, "ok", b.URL)
	writeJSON(w, http.StatusCreated, b)
}

func (s *Server) handleGetBackend(w http.ResponseWriter, r *http.Request, _ string) {
	id := r.PathValue("id")
	b, ok := s.registry.Get(id)
	if !ok {
		writeError(w, http.StatusNotFound, "backend not found")
		return
	}
	writeJSON(w, http.StatusOK, b)
}

func (s *Server) handlePatchBackend(w http.ResponseWriter, r *http.Request, actor string) {
	id := r.PathValue("id")
	existing, ok := s.registry.Get(id)
	if !ok {
		writeError(w, http.StatusNotFound, "backend not found")
		return
	}

	var req patchBackendRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON payload")
		return
	}

	spec := existing.Spec
	if req.Description != nil {
		spec.Description = *req.Description
	}
	if req.Weight != nil {
		if *req.Weight <= 0 {
			writeError(w, http.StatusBadRequest, "weight must be > 0")
			return
		}
		spec.Weight = *req.Weight
	}
	if req.Region != nil {
		spec.Region = *req.Region
	}
	if req.Zone != nil {
		spec.Zone = *req.Zone
	}
	if req.HealthPath != nil {
		spec.HealthPath = *req.HealthPath
	}
	if req.MaxConns != nil {
		if *req.MaxConns < 0 {
			writeError(w, http.StatusBadRequest, "max_connections must be >= 0")
			return
		}
		spec.MaxConns = *req.MaxConns
	}
	if req.Tags != nil {
		spec.Tags = req.Tags
	}
	if req.Capabilities != nil {
		spec.Capabilities = req.Capabilities
	}

	updated, err := s.registry.Register(spec)
	if err != nil {
		writeError(w, http.StatusBadRequest, "failed to update backend")
		return
	}
	s.logAdmin(actor, "backend.patch", id, "ok", "")
	writeJSON(w, http.StatusOK, updated)
}

func (s *Server) handleDeleteBackend(w http.ResponseWriter, r *http.Request, actor string) {
	id := r.PathValue("id")
	if !s.registry.Remove(id) {
		writeError(w, http.StatusNotFound, "backend not found")
		return
	}
	s.logAdmin(actor, "backend.delete", id, "ok", "")
	writeJSON(w, http.StatusOK, map[string]any{"deleted": true, "id": id})
}

func (s *Server) handleDrainBackend(w http.ResponseWriter, r *http.Request, actor string) {
	id := r.PathValue("id")
	var req drainRequest
	if r.Body != nil && r.ContentLength != 0 {
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, "invalid JSON payload")
			return
		}
	}

	timeout := s.cfg.Capacity.DrainTimeout
	if req.Timeout != "" {
		parsed, err := time.ParseDuration(req.Timeout)
		if err != nil || parsed <= 0 {
			writeError(w, http.StatusBadRequest, "invalid drain timeout")
			return
		}
		timeout = parsed
	}

	if s.drainer == nil {
		if err := s.registry.SetAdminState(id, backend.AdminDraining); err != nil {
			writeError(w, http.StatusNotFound, "backend not found")
			return
		}
		s.logAdmin(actor, "backend.drain", id, "ok", "")
		writeJSON(w, http.StatusOK, map[string]any{"backend_id": id, "state": backend.AdminDraining})
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), timeout+2*time.Second)
	defer cancel()
	res, err := s.drainer.Drain(ctx, id, timeout, req.RemoveAfter)
	if err != nil {
		s.logAdmin(actor, "backend.drain", id, "error", err.Error())
		writeError(w, http.StatusNotFound, "drain failed")
		return
	}
	s.logAdmin(actor, "backend.drain", id, "ok", "")
	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleEnableBackend(w http.ResponseWriter, r *http.Request, actor string) {
	id := r.PathValue("id")
	if err := s.registry.SetAdminState(id, backend.AdminEnabled); err != nil {
		writeError(w, http.StatusNotFound, "backend not found")
		return
	}
	s.logAdmin(actor, "backend.enable", id, "ok", "")
	b, _ := s.registry.Get(id)
	writeJSON(w, http.StatusOK, b)
}

func (s *Server) handleDisableBackend(w http.ResponseWriter, r *http.Request, actor string) {
	id := r.PathValue("id")
	if err := s.registry.SetAdminState(id, backend.AdminDisabled); err != nil {
		writeError(w, http.StatusNotFound, "backend not found")
		return
	}
	s.logAdmin(actor, "backend.disable", id, "ok", "")
	b, _ := s.registry.Get(id)
	writeJSON(w, http.StatusOK, b)
}

func (s *Server) logAdmin(actor, action, target, outcome, detail string) {
	if s.audit != nil {
		s.audit.Log(observability.AuditEvent{
			Category: "admin",
			Action:   action,
			Actor:    actor,
			Target:   target,
			Outcome:  outcome,
			Detail:   detail,
		})
	}
}
