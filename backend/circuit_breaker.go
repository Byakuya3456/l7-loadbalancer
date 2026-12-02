package backend

import (
	"sync"
	"time"

	"github.com/l7-loadbalancer/config"
)

type breakerEntry struct {
	state             CircuitState
	consecutiveFails  int
	openedAt          time.Time
	halfOpenInFlight  int
	halfOpenSuccesses int
}

// CircuitBreakerManager maintains per-backend CLOSED / OPEN / HALF_OPEN state
// machines and synchronizes transitions into the unified Registry.
type CircuitBreakerManager struct {
	cfg      config.CircuitBreakerConfig
	registry *Registry
	nowFn    func() time.Time

	mu      sync.Mutex
	entries map[string]*breakerEntry
}

// NewCircuitBreakerManager creates a per-backend circuit breaker manager.
func NewCircuitBreakerManager(cfg config.CircuitBreakerConfig, reg *Registry) *CircuitBreakerManager {
	if cfg.ConsecutiveFailures <= 0 {
		cfg.ConsecutiveFailures = 5
	}
	if cfg.OpenDuration <= 0 {
		cfg.OpenDuration = 15 * time.Second
	}
	if cfg.HalfOpenMaxProbes <= 0 {
		cfg.HalfOpenMaxProbes = 3
	}
	return &CircuitBreakerManager{
		cfg:      cfg,
		registry: reg,
		nowFn:    time.Now,
		entries:  make(map[string]*breakerEntry),
	}
}

func (m *CircuitBreakerManager) getOrCreateLocked(id string) *breakerEntry {
	ent, ok := m.entries[id]
	if !ok {
		ent = &breakerEntry{state: CircuitClosed}
		m.entries[id] = ent
	}
	return ent
}

// State returns the current circuit state for a backend ID.
func (m *CircuitBreakerManager) State(id string) CircuitState {
	m.mu.Lock()
	defer m.mu.Unlock()
	if ent, ok := m.entries[id]; ok {
		return ent.state
	}
	return CircuitClosed
}

// CanRoute reports whether backend id is eligible for selection without
// consuming a HALF_OPEN probe slot. Expired OPEN circuits promote to HALF_OPEN.
func (m *CircuitBreakerManager) CanRoute(id string) bool {
	if !m.cfg.Enabled {
		return true
	}

	var syncState *CircuitState
	m.mu.Lock()
	ent, ok := m.entries[id]
	if !ok {
		m.mu.Unlock()
		return true
	}
	now := m.nowFn()
	allowed := true

	switch ent.state {
	case CircuitClosed:
		allowed = true
	case CircuitOpen:
		if now.Sub(ent.openedAt) >= m.cfg.OpenDuration {
			ent.state = CircuitHalfOpen
			ent.halfOpenInFlight = 0
			ent.halfOpenSuccesses = 0
			s := CircuitHalfOpen
			syncState = &s
			allowed = true
		} else {
			allowed = false
		}
	case CircuitHalfOpen:
		allowed = ent.halfOpenInFlight < m.cfg.HalfOpenMaxProbes
	}
	m.mu.Unlock()

	if syncState != nil && m.registry != nil {
		_ = m.registry.SetCircuitState(id, *syncState)
	}
	return allowed
}

// AllowRequest checks whether a request (or probe) is permitted for backend id.
// Expired OPEN circuits transition to HALF_OPEN automatically.
func (m *CircuitBreakerManager) AllowRequest(id string) bool {
	if !m.cfg.Enabled {
		return true
	}

	var syncState *CircuitState
	m.mu.Lock()
	ent := m.getOrCreateLocked(id)
	now := m.nowFn()
	allowed := true

	switch ent.state {
	case CircuitClosed:
		allowed = true
	case CircuitOpen:
		if now.Sub(ent.openedAt) >= m.cfg.OpenDuration {
			ent.state = CircuitHalfOpen
			ent.halfOpenInFlight = 1
			ent.halfOpenSuccesses = 0
			s := CircuitHalfOpen
			syncState = &s
			allowed = true
		} else {
			allowed = false
		}
	case CircuitHalfOpen:
		if ent.halfOpenInFlight < m.cfg.HalfOpenMaxProbes {
			ent.halfOpenInFlight++
			allowed = true
		} else {
			allowed = false
		}
	}
	m.mu.Unlock()

	if syncState != nil && m.registry != nil {
		_ = m.registry.SetCircuitState(id, *syncState)
	}
	return allowed
}

// RecordSuccess records a successful request or probe for backend id.
func (m *CircuitBreakerManager) RecordSuccess(id string) {
	if !m.cfg.Enabled {
		return
	}

	var syncState *CircuitState
	m.mu.Lock()
	ent := m.getOrCreateLocked(id)
	switch ent.state {
	case CircuitClosed:
		ent.consecutiveFails = 0
	case CircuitHalfOpen:
		if ent.halfOpenInFlight > 0 {
			ent.halfOpenInFlight--
		}
		ent.halfOpenSuccesses++
		if ent.halfOpenSuccesses >= m.cfg.HalfOpenMaxProbes {
			ent.state = CircuitClosed
			ent.consecutiveFails = 0
			ent.halfOpenInFlight = 0
			ent.halfOpenSuccesses = 0
			s := CircuitClosed
			syncState = &s
		}
	}
	m.mu.Unlock()

	if syncState != nil && m.registry != nil {
		_ = m.registry.SetCircuitState(id, *syncState)
	}
}

// RecordFailure records a failed request or probe for backend id.
func (m *CircuitBreakerManager) RecordFailure(id string) {
	if !m.cfg.Enabled {
		return
	}

	var syncState *CircuitState
	m.mu.Lock()
	ent := m.getOrCreateLocked(id)
	now := m.nowFn()

	switch ent.state {
	case CircuitClosed:
		ent.consecutiveFails++
		if ent.consecutiveFails >= m.cfg.ConsecutiveFailures {
			ent.state = CircuitOpen
			ent.openedAt = now
			ent.halfOpenInFlight = 0
			ent.halfOpenSuccesses = 0
			s := CircuitOpen
			syncState = &s
		}
	case CircuitHalfOpen:
		ent.state = CircuitOpen
		ent.openedAt = now
		ent.halfOpenInFlight = 0
		ent.halfOpenSuccesses = 0
		s := CircuitOpen
		syncState = &s
	case CircuitOpen:
		ent.openedAt = now
	}
	m.mu.Unlock()

	if syncState != nil && m.registry != nil {
		_ = m.registry.SetCircuitState(id, *syncState)
	}
}

// CheckTimeouts promotes any OPEN breakers whose OpenDuration has elapsed to HALF_OPEN.
func (m *CircuitBreakerManager) CheckTimeouts() {
	if !m.cfg.Enabled {
		return
	}
	now := m.nowFn()
	var promoted []string

	m.mu.Lock()
	for id, ent := range m.entries {
		if ent.state == CircuitOpen && now.Sub(ent.openedAt) >= m.cfg.OpenDuration {
			ent.state = CircuitHalfOpen
			ent.halfOpenInFlight = 0
			ent.halfOpenSuccesses = 0
			promoted = append(promoted, id)
		}
	}
	m.mu.Unlock()

	if m.registry != nil {
		for _, id := range promoted {
			_ = m.registry.SetCircuitState(id, CircuitHalfOpen)
		}
	}
}
