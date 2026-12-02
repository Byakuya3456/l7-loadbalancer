package discovery

import (
	"context"
	"time"

	"github.com/l7-loadbalancer/backend"
)

// EventType identifies the kind of discovery update emitted by a provider.
type EventType string

const (
	EventSync   EventType = "SYNC"   // Full source snapshot reconciliation
	EventUpsert EventType = "UPSERT" // Incremental add/update
	EventRemove EventType = "REMOVE" // Incremental removal
	EventError  EventType = "ERROR"  // Non-fatal provider error
)

// Event represents a normalized backend discovery event from a provider.
type Event struct {
	Provider  string
	Source    backend.SourceType
	Type      EventType
	Specs     []backend.BackendSpec
	RemoveIDs []string
	Err       error
	Timestamp time.Time
}

// DiscoveryProvider is the common lifecycle and event interface implemented by all
// service discovery sources (Static YAML, Docker, Kubernetes, DNS).
type DiscoveryProvider interface {
	Name() string
	Start(ctx context.Context) error
	Events() <-chan Event
	Stop() error
}

// ReloadableProvider is optionally implemented by providers that support manual reload.
type ReloadableProvider interface {
	Reload(ctx context.Context) error
}

// ProviderStatus tracks runtime status and health of a registered discovery provider.
type ProviderStatus struct {
	Name       string    `json:"name"`
	Source     string    `json:"source"`
	Running    bool      `json:"running"`
	LastSync   time.Time `json:"last_sync"`
	LastError  string    `json:"last_error,omitempty"`
	EventCount uint64    `json:"event_count"`
	ErrorCount uint64    `json:"error_count"`
}
