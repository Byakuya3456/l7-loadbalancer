package backend

import "time"

// BackendSnapshot is an immutable, lock-free point-in-time view of all backends
// published atomically by the Registry. Callers must never mutate returned slices or structs.
type BackendSnapshot struct {
	Version     uint64
	GeneratedAt time.Time
	All         []*Backend
	Eligible    []*Backend
	ByID        map[string]*Backend
	ByName      map[string][]*Backend
}

// GetByID returns a backend by ID in O(1), or nil if absent.
func (s *BackendSnapshot) GetByID(id string) *Backend {
	if s == nil {
		return nil
	}
	return s.ByID[id]
}

// Len returns the total number of registered backends in this snapshot.
func (s *BackendSnapshot) Len() int {
	if s == nil {
		return 0
	}
	return len(s.All)
}

// EligibleLen returns the number of eligible backends in this snapshot.
func (s *BackendSnapshot) EligibleLen() int {
	if s == nil {
		return 0
	}
	return len(s.Eligible)
}
