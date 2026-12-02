package discovery

import (
	"context"
	"fmt"
	"log"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/l7-loadbalancer/backend"
)

// Manager coordinates all configured DiscoveryProviders, normalizes and deduplicates
// endpoints, reconciles source ownership in the unified backend.Registry, and handles
// provider failures and clean shutdown.
type Manager struct {
	registry             *backend.Registry
	allowPrivateBackends bool

	mu        sync.RWMutex
	providers []DiscoveryProvider
	statuses  map[string]*ProviderStatus

	cancel context.CancelFunc
	wg     sync.WaitGroup
}

// NewManager creates a DiscoveryManager targeting reg.
func NewManager(reg *backend.Registry, allowPrivateBackends bool) *Manager {
	return &Manager{
		registry:             reg,
		allowPrivateBackends: allowPrivateBackends,
		statuses:             make(map[string]*ProviderStatus),
	}
}

// AddProvider registers a DiscoveryProvider before Start is called.
func (m *Manager) AddProvider(p DiscoveryProvider) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.providers = append(m.providers, p)
	m.statuses[p.Name()] = &ProviderStatus{
		Name: p.Name(),
	}
}

// Start launches all registered providers and their event-consumer loops.
func (m *Manager) Start(ctx context.Context) error {
	runCtx, cancel := context.WithCancel(ctx)
	m.cancel = cancel

	m.mu.RLock()
	providers := append([]DiscoveryProvider(nil), m.providers...)
	m.mu.RUnlock()

	for _, p := range providers {
		if err := p.Start(runCtx); err != nil {
			m.recordError(p.Name(), "", err)
			log.Printf("[discovery] WARN: provider %s failed to start: %v", p.Name(), err)
			continue
		}
		m.setRunning(p.Name(), true)
		m.wg.Add(1)
		go m.consumeProvider(runCtx, p)
	}
	return nil
}

func (m *Manager) consumeProvider(ctx context.Context, p DiscoveryProvider) {
	defer m.wg.Done()
	defer m.setRunning(p.Name(), false)

	events := p.Events()
	for {
		select {
		case <-ctx.Done():
			return
		case ev, ok := <-events:
			if !ok {
				return
			}
			m.handleEvent(ev)
		}
	}
}

func (m *Manager) handleEvent(ev Event) {
	if ev.Err != nil || ev.Type == EventError {
		m.recordError(ev.Provider, string(ev.Source), ev.Err)
		log.Printf("[discovery] provider %s error: %v", ev.Provider, ev.Err)
		return
	}

	normalized := normalizeAndDeduplicate(ev.Source, ev.Specs)

	switch ev.Type {
	case EventSync:
		_, _, _, err := m.registry.ReconcileSource(ev.Source, normalized)
		if err != nil {
			m.recordError(ev.Provider, string(ev.Source), err)
			log.Printf("[discovery] reconcile %s failed: %v", ev.Provider, err)
			return
		}
		m.recordSync(ev.Provider, string(ev.Source), ev.Timestamp)
	case EventUpsert:
		for _, spec := range normalized {
			if _, err := m.registry.Register(spec); err != nil {
				m.recordError(ev.Provider, string(ev.Source), err)
			}
		}
		m.recordSync(ev.Provider, string(ev.Source), ev.Timestamp)
	case EventRemove:
		for _, id := range ev.RemoveIDs {
			m.registry.Remove(id)
		}
		m.recordSync(ev.Provider, string(ev.Source), ev.Timestamp)
	}
}

// Reload triggers a manual reload on all ReloadableProviders (e.g., static YAML).
func (m *Manager) Reload(ctx context.Context) error {
	m.mu.RLock()
	providers := append([]DiscoveryProvider(nil), m.providers...)
	m.mu.RUnlock()

	var firstErr error
	for _, p := range providers {
		if rp, ok := p.(ReloadableProvider); ok {
			if err := rp.Reload(ctx); err != nil && firstErr == nil {
				firstErr = fmt.Errorf("reload %s: %w", p.Name(), err)
			}
		}
	}
	return firstErr
}

// Statuses returns a snapshot of all provider statuses.
func (m *Manager) Statuses() []ProviderStatus {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]ProviderStatus, 0, len(m.statuses))
	for _, st := range m.statuses {
		out = append(out, *st)
	}
	return out
}

// Stop stops all providers and waits for event consumers to exit.
func (m *Manager) Stop() {
	if m.cancel != nil {
		m.cancel()
	}
	m.mu.RLock()
	providers := append([]DiscoveryProvider(nil), m.providers...)
	m.mu.RUnlock()

	for _, p := range providers {
		_ = p.Stop()
	}
	m.wg.Wait()
}

func (m *Manager) setRunning(name string, running bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if st, ok := m.statuses[name]; ok {
		st.Running = running
	}
}

func (m *Manager) recordSync(name, source string, ts time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	st, ok := m.statuses[name]
	if !ok {
		st = &ProviderStatus{Name: name}
		m.statuses[name] = st
	}
	if source != "" {
		st.Source = source
	}
	if ts.IsZero() {
		ts = time.Now()
	}
	st.LastSync = ts
	st.LastError = ""
	st.EventCount++
}

func (m *Manager) recordError(name, source string, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	st, ok := m.statuses[name]
	if !ok {
		st = &ProviderStatus{Name: name}
		m.statuses[name] = st
	}
	if source != "" {
		st.Source = source
	}
	if err != nil {
		st.LastError = err.Error()
	}
	st.ErrorCount++
}

func normalizeAndDeduplicate(source backend.SourceType, specs []backend.BackendSpec) []backend.BackendSpec {
	seen := make(map[string]struct{}, len(specs))
	out := make([]backend.BackendSpec, 0, len(specs))
	for _, s := range specs {
		s.Source = source
		s.URL = strings.TrimRight(strings.TrimSpace(s.URL), "/")
		u, err := url.Parse(s.URL)
		if err != nil || u.Scheme == "" || u.Host == "" {
			continue
		}
		if s.Weight <= 0 {
			s.Weight = 1
		}
		s.ID = backend.CanonicalID(s)
		if _, dup := seen[s.ID]; dup {
			continue
		}
		seen[s.ID] = struct{}{}
		out = append(out, s)
	}
	return out
}
