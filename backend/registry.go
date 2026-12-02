package backend

import (
	"fmt"
	"net/url"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

// Registry is the unified, concurrency-safe backend registry.
// Writes are serialized under mu; request-path reads use atomic.Pointer[BackendSnapshot]
// with zero locking.
type Registry struct {
	mu       sync.Mutex
	backends map[string]*Backend
	nextSeq  uint64
	version  atomic.Uint64
	snapshot atomic.Pointer[BackendSnapshot]
}

// NewRegistry creates an empty Registry with an initial empty snapshot.
func NewRegistry() *Registry {
	r := &Registry{
		backends: make(map[string]*Backend),
	}
	r.snapshot.Store(&BackendSnapshot{
		Version:     0,
		GeneratedAt: time.Now(),
		ByID:        map[string]*Backend{},
		ByName:      map[string][]*Backend{},
	})
	return r
}

// Snapshot returns the current immutable BackendSnapshot lock-free.
func (r *Registry) Snapshot() *BackendSnapshot {
	return r.snapshot.Load()
}

// Register adds a new backend or updates an existing backend's provider spec.
// Provider updates never overwrite operator-controlled AdminState or observed Health/Circuit states.
func (r *Registry) Register(spec BackendSpec) (*Backend, error) {
	if spec.URL == "" {
		return nil, fmt.Errorf("backend URL must not be empty")
	}
	parsed, err := url.Parse(spec.URL)
	if err != nil || parsed.Scheme == "" || parsed.Host == "" {
		return nil, fmt.Errorf("invalid backend URL %q", spec.URL)
	}
	if spec.Source == "" {
		spec.Source = SourceConfig
	}
	if spec.Weight <= 0 {
		spec.Weight = 1
	}
	id := CanonicalID(spec)
	spec.ID = id

	r.mu.Lock()
	defer r.mu.Unlock()

	now := time.Now()
	existing, exists := r.backends[id]
	if exists {
		// Preserve AdminState, LifecycleState, HealthStatus, CircuitState, and RuntimeCounters.
		existing.Name = spec.Name
		existing.URL = spec.URL
		existing.ParsedURL = parsed
		existing.Source = spec.Source
		existing.Spec = cloneSpec(spec)
		existing.Telemetry.MaxConnections = spec.MaxConns
		existing.LastUpdated = now
		r.publishLocked(now)
		return cloneBackend(existing), nil
	}

	r.nextSeq++
	b := &Backend{
		ID:             id,
		Name:           spec.Name,
		URL:            spec.URL,
		Source:         spec.Source,
		ParsedURL:      parsed,
		Spec:           cloneSpec(spec),
		AdminState:     AdminEnabled,
		LifecycleState: StateHealthy,
		HealthStatus:   HealthUnknown,
		CircuitState:   CircuitClosed,
		Telemetry: Telemetry{
			MaxConnections: spec.MaxConns,
		},
		CreatedAt:   now,
		LastUpdated: now,
		seq:         r.nextSeq,
		Counters:    &RuntimeCounters{},
	}
	r.backends[id] = b
	r.publishLocked(now)
	return cloneBackend(b), nil
}

// Remove deletes a backend by ID from the registry. Returns true if it existed.
func (r *Registry) Remove(id string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.backends[id]; !ok {
		return false
	}
	delete(r.backends, id)
	r.publishLocked(time.Now())
	return true
}

// Get returns a cloned snapshot of a single backend by ID.
func (r *Registry) Get(id string) (*Backend, bool) {
	snap := r.Snapshot()
	b := snap.GetByID(id)
	if b == nil {
		return nil, false
	}
	return cloneBackend(b), true
}

// SetAdminState updates operator-controlled administrative state (ENABLED/DISABLED/DRAINING).
func (r *Registry) SetAdminState(id string, state AdminState) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	b, ok := r.backends[id]
	if !ok {
		return fmt.Errorf("backend %q not found", id)
	}
	b.AdminState = state
	if state == AdminDraining {
		b.LifecycleState = StateDraining
	} else if state == AdminEnabled && b.LifecycleState == StateDraining {
		if b.HealthStatus == HealthUnhealthy {
			b.LifecycleState = StateUnhealthy
		} else {
			b.LifecycleState = StateHealthy
		}
	}
	b.LastUpdated = time.Now()
	r.publishLocked(b.LastUpdated)
	return nil
}

// SetHealth updates observed health and lifecycle state without modifying AdminState.
func (r *Registry) SetHealth(id string, status HealthStatus, lifecycle LifecycleState) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	b, ok := r.backends[id]
	if !ok {
		return fmt.Errorf("backend %q not found", id)
	}
	now := time.Now()
	b.HealthStatus = status
	if b.AdminState != AdminDraining {
		b.LifecycleState = lifecycle
	}
	b.Telemetry.LastHealthCheck = now
	b.LastUpdated = now
	r.publishLocked(now)
	return nil
}

// SetCircuitState updates the per-backend circuit breaker state.
func (r *Registry) SetCircuitState(id string, state CircuitState) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	b, ok := r.backends[id]
	if !ok {
		return fmt.Errorf("backend %q not found", id)
	}
	b.CircuitState = state
	b.LastUpdated = time.Now()
	r.publishLocked(b.LastUpdated)
	return nil
}

// UpdateTelemetry updates capacity & latency metrics for a backend.
func (r *Registry) UpdateTelemetry(id string, t Telemetry) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	b, ok := r.backends[id]
	if !ok {
		return fmt.Errorf("backend %q not found", id)
	}
	now := time.Now()
	t.MaxConnections = b.Spec.MaxConns
	if b.Counters != nil {
		t.ActiveConnections = b.Counters.ActiveConnections.Load()
	}
	t.LastMetricsUpdate = now
	b.Telemetry = t
	b.LastUpdated = now
	r.publishLocked(now)
	return nil
}

// ReconcileSource atomically replaces the set of backends owned by source,
// preserving AdminState, HealthStatus, CircuitState, and RuntimeCounters for retained backends.
func (r *Registry) ReconcileSource(source SourceType, specs []BackendSpec) (added, updated, removed int, err error) {
	parsedSpecs := make([]BackendSpec, 0, len(specs))
	parsedURLs := make([]*url.URL, 0, len(specs))
	desired := make(map[string]int, len(specs))

	for _, s := range specs {
		if s.URL == "" {
			return 0, 0, 0, fmt.Errorf("empty URL for backend %q", s.Name)
		}
		u, parseErr := url.Parse(s.URL)
		if parseErr != nil || u.Scheme == "" || u.Host == "" {
			return 0, 0, 0, fmt.Errorf("invalid URL %q for backend %q", s.URL, s.Name)
		}
		s.Source = source
		if s.Weight <= 0 {
			s.Weight = 1
		}
		s.ID = CanonicalID(s)
		if _, dup := desired[s.ID]; dup {
			continue // Deduplicate identical specs from the same source
		}
		desired[s.ID] = len(parsedSpecs)
		parsedSpecs = append(parsedSpecs, s)
		parsedURLs = append(parsedURLs, u)
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	now := time.Now()
	for id, b := range r.backends {
		if b.Source == source {
			if _, keep := desired[id]; !keep {
				delete(r.backends, id)
				removed++
			}
		}
	}

	for i, s := range parsedSpecs {
		if existing, ok := r.backends[s.ID]; ok {
			existing.Name = s.Name
			existing.URL = s.URL
			existing.ParsedURL = parsedURLs[i]
			existing.Spec = cloneSpec(s)
			existing.Telemetry.MaxConnections = s.MaxConns
			existing.LastUpdated = now
			updated++
		} else {
			r.nextSeq++
			r.backends[s.ID] = &Backend{
				ID:             s.ID,
				Name:           s.Name,
				URL:            s.URL,
				Source:         source,
				ParsedURL:      parsedURLs[i],
				Spec:           cloneSpec(s),
				AdminState:     AdminEnabled,
				LifecycleState: StateHealthy,
				HealthStatus:   HealthUnknown,
				CircuitState:   CircuitClosed,
				Telemetry: Telemetry{
					MaxConnections: s.MaxConns,
				},
				CreatedAt:   now,
				LastUpdated: now,
				seq:         r.nextSeq,
				Counters:    &RuntimeCounters{},
			}
			added++
		}
	}

	r.publishLocked(now)
	return added, updated, removed, nil
}

func (r *Registry) publishLocked(now time.Time) {
	all := make([]*Backend, 0, len(r.backends))
	for _, b := range r.backends {
		all = append(all, cloneBackend(b))
	}
	sort.Slice(all, func(i, j int) bool {
		return all[i].seq < all[j].seq
	})

	byID := make(map[string]*Backend, len(all))
	byName := make(map[string][]*Backend, len(all))
	eligible := make([]*Backend, 0, len(all))

	for _, b := range all {
		byID[b.ID] = b
		byName[b.Name] = append(byName[b.Name], b)
		if b.IsEligible() {
			eligible = append(eligible, b)
		}
	}

	ver := r.version.Add(1)
	r.snapshot.Store(&BackendSnapshot{
		Version:     ver,
		GeneratedAt: now,
		All:         all,
		Eligible:    eligible,
		ByID:        byID,
		ByName:      byName,
	})
}

func cloneSpec(s BackendSpec) BackendSpec {
	cp := s
	if s.Tags != nil {
		cp.Tags = make(map[string]string, len(s.Tags))
		for k, v := range s.Tags {
			cp.Tags[k] = v
		}
	}
	if s.Capabilities != nil {
		cp.Capabilities = append([]string(nil), s.Capabilities...)
	}
	return cp
}
