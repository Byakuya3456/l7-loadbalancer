package backend

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"net/url"
	"sync/atomic"
	"time"
)

// SourceType identifies which discovery or configuration source owns a backend.
type SourceType string

const (
	SourceConfig     SourceType = "config"
	SourceStatic     SourceType = "static"
	SourceDocker     SourceType = "docker"
	SourceKubernetes SourceType = "kubernetes"
	SourceDNS        SourceType = "dns"
	SourceAdmin      SourceType = "admin"
)

// AdminState represents operator-controlled administrative policy, independent of health.
type AdminState string

const (
	AdminEnabled  AdminState = "ENABLED"
	AdminDisabled AdminState = "DISABLED"
	AdminDraining AdminState = "DRAINING"
)

// LifecycleState represents the operational lifecycle of a backend instance.
type LifecycleState string

const (
	StateDiscovered LifecycleState = "DISCOVERED"
	StateChecking   LifecycleState = "CHECKING"
	StateHealthy    LifecycleState = "HEALTHY"
	StateDegraded   LifecycleState = "DEGRADED"
	StateUnhealthy  LifecycleState = "UNHEALTHY"
	StateRecovering LifecycleState = "RECOVERING"
	StateDraining   LifecycleState = "DRAINING"
	StateRemoved    LifecycleState = "REMOVED"
)

// HealthStatus represents observed active/passive health.
type HealthStatus string

const (
	HealthUnknown   HealthStatus = "UNKNOWN"
	HealthHealthy   HealthStatus = "HEALTHY"
	HealthDegraded  HealthStatus = "DEGRADED"
	HealthUnhealthy HealthStatus = "UNHEALTHY"
)

// CircuitState represents the per-backend circuit breaker state.
type CircuitState string

const (
	CircuitClosed   CircuitState = "CLOSED"
	CircuitOpen     CircuitState = "OPEN"
	CircuitHalfOpen CircuitState = "HALF_OPEN"
)

// RuntimeCounters holds lock-free per-backend counters shared across immutable snapshots.
type RuntimeCounters struct {
	ActiveConnections atomic.Int64
	HijackedConns     atomic.Int64
	TotalRequests     atomic.Uint64
	TotalErrors       atomic.Uint64
}

// BackendSpec holds provider-reported configuration and metadata.
type BackendSpec struct {
	ID           string            `json:"id" yaml:"id"`
	Name         string            `json:"name" yaml:"name"`
	URL          string            `json:"url" yaml:"url"`
	Description  string            `json:"description,omitempty" yaml:"description,omitempty"`
	Source       SourceType        `json:"source" yaml:"source"`
	SourceID     string            `json:"source_id,omitempty" yaml:"source_id,omitempty"`
	Weight       int               `json:"weight" yaml:"weight"`
	Tags         map[string]string `json:"tags,omitempty" yaml:"tags,omitempty"`
	Capabilities []string          `json:"capabilities,omitempty" yaml:"capabilities,omitempty"`
	Region       string            `json:"region,omitempty" yaml:"region,omitempty"`
	Zone         string            `json:"zone,omitempty" yaml:"zone,omitempty"`
	HealthPath   string            `json:"health_path,omitempty" yaml:"health_path,omitempty"`
	MaxConns     int64             `json:"max_connections,omitempty" yaml:"max_connections,omitempty"`
}

// Telemetry holds observed capacity and latency metrics for a backend.
type Telemetry struct {
	ActiveConnections int64     `json:"active_connections"`
	MaxConnections    int64     `json:"max_connections"`
	CPUUsage          float64   `json:"cpu_usage"`
	MemoryUsage       float64   `json:"memory_usage"`
	RequestRate       float64   `json:"request_rate"`
	AvgLatencyMs      float64   `json:"avg_latency_ms"`
	P95LatencyMs      float64   `json:"p95_latency_ms"`
	ErrorRate         float64   `json:"error_rate"`
	SampleCount       uint64    `json:"sample_count"`
	LastHealthCheck   time.Time `json:"last_health_check"`
	LastMetricsUpdate time.Time `json:"last_metrics_update"`
}

// Backend is an immutable point-in-time view of a registered upstream backend,
// separating provider spec, observed health, administrative state, and effective eligibility.
type Backend struct {
	// Convenience top-level identity & endpoint fields
	ID     string     `json:"id"`
	Name   string     `json:"name"`
	URL    string     `json:"url"`
	Source SourceType `json:"source"`

	ParsedURL *url.URL `json:"-"`

	Spec           BackendSpec    `json:"spec"`
	AdminState     AdminState     `json:"admin_state"`
	LifecycleState LifecycleState `json:"lifecycle_state"`
	HealthStatus   HealthStatus   `json:"health_status"`
	CircuitState   CircuitState   `json:"circuit_state"`
	Telemetry      Telemetry      `json:"telemetry"`

	LastUpdated time.Time `json:"last_updated"`
	CreatedAt   time.Time `json:"created_at"`

	seq      uint64
	Counters *RuntimeCounters `json:"-"`
}

// CanonicalID derives a deterministic, stable backend ID from source and endpoint identity.
func CanonicalID(spec BackendSpec) string {
	if spec.ID != "" {
		return spec.ID
	}
	src := spec.Source
	if src == "" {
		src = SourceConfig
	}
	key := fmt.Sprintf("%s|%s|%s|%s", src, spec.SourceID, spec.Name, spec.URL)
	sum := sha256.Sum256([]byte(key))
	prefix := spec.Name
	if prefix == "" {
		prefix = "backend"
	}
	return fmt.Sprintf("%s-%s", prefix, hex.EncodeToString(sum[:6]))
}

// ActiveConnections returns the current live active connection count.
func (b *Backend) ActiveConnections() int64 {
	if b.Counters != nil {
		return b.Counters.ActiveConnections.Load()
	}
	return b.Telemetry.ActiveConnections
}

// IsEligible returns true iff administrative policy, lifecycle, health, circuit breaker,
// and hard connection limits permit routing new traffic to this backend.
func (b *Backend) IsEligible() bool {
	return b.IneligibilityReason() == ""
}

// IneligibilityReason returns a non-empty reason if the backend cannot accept new traffic.
func (b *Backend) IneligibilityReason() string {
	switch b.AdminState {
	case AdminDisabled:
		return "admin_disabled"
	case AdminDraining:
		return "admin_draining"
	}
	switch b.LifecycleState {
	case StateUnhealthy, StateDraining, StateRemoved:
		return "lifecycle_" + string(b.LifecycleState)
	}
	if b.HealthStatus == HealthUnhealthy {
		return "health_unhealthy"
	}
	if b.CircuitState == CircuitOpen {
		return "circuit_open"
	}
	if b.Spec.MaxConns > 0 && b.ActiveConnections() >= b.Spec.MaxConns {
		return "max_connections_reached"
	}
	return ""
}

func cloneBackend(b *Backend) *Backend {
	cp := *b
	if b.Spec.Tags != nil {
		cp.Spec.Tags = make(map[string]string, len(b.Spec.Tags))
		for k, v := range b.Spec.Tags {
			cp.Spec.Tags[k] = v
		}
	}
	if b.Spec.Capabilities != nil {
		cp.Spec.Capabilities = append([]string(nil), b.Spec.Capabilities...)
	}
	if b.Counters != nil {
		cp.Telemetry.ActiveConnections = b.Counters.ActiveConnections.Load()
	}
	return &cp
}
