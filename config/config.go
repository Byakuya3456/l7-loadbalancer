// Package config defines configuration structures and defaults for the L7 load balancer.
package config

import (
	"time"
)

// Backend represents a single upstream server target, including semantic schema
// descriptions used dynamically by the Laya ONNX engine at inference time.
type Backend struct {
	Name        string `json:"name" yaml:"name"`
	URL         string `json:"url" yaml:"url"`
	Description string `json:"description" yaml:"description"` // Semantic meaning used for Dynamic Schema Passing
	Weight      int    `json:"weight,omitempty" yaml:"weight,omitempty"`
	Region      string `json:"region,omitempty" yaml:"region,omitempty"`
	Zone        string `json:"zone,omitempty" yaml:"zone,omitempty"`
}

// Config holds the complete server configuration.
type Config struct {
	// ListenAddr is the address the proxy listens on (e.g., ":8080").
	ListenAddr string `json:"listen_addr"`

	// Backends is an ordered list of upstream servers.
	Backends []Backend `json:"backends"`

	// ModelPath is the filesystem path to the ONNX model.
	ModelPath string `json:"model_path"`

	// TokenizerPath is the filesystem path to HuggingFace tokenizer.json for the Laya transformer.
	TokenizerPath string `json:"tokenizer_path"`

	// ONNXLibPath is the path to the ONNX Runtime shared library.
	ONNXLibPath string `json:"onnx_lib_path"`

	// InferenceWorkers controls the size of the ONNX evaluation worker pool.
	InferenceWorkers int `json:"inference_workers"`

	// InferenceTimeout is the maximum wall-clock time allowed for a single inference.
	InferenceTimeout time.Duration `json:"inference_timeout"`

	// ConfidenceThreshold is the minimum top-class probability to trust the AI decision.
	// Below this threshold, routing falls back to Round-Robin.
	ConfidenceThreshold float64 `json:"confidence_threshold"`

	// Temperature is the softmax temperature scaling parameter (T).
	// T < 1.0 sharpens, T > 1.0 smooths the distribution. T = 1.0 is neutral.
	Temperature float64 `json:"temperature"`

	// InferenceCacheSize bounds the number of cached inference decisions (0 uses default 4096).
	InferenceCacheSize int `json:"inference_cache_size"`

	// InferenceCacheTTL controls how long identical request signatures stay cached.
	InferenceCacheTTL time.Duration `json:"inference_cache_ttl"`

	// MaxSeqLen and HeadMaxLen configure sequence truncation for transformer ONNX models.
	MaxSeqLen  int `json:"max_seq_len"`
	HeadMaxLen int `json:"head_max_len"`

	// DebugInference enables verbose per-request logit/probability debug logs (default false).
	DebugInference bool `json:"debug_inference"`

	// MaxIdleConnsPerHost controls Keep-Alive connection pooling to each backend.
	MaxIdleConnsPerHost int `json:"max_idle_conns_per_host"`

	// MaxRequestBodySize is the maximum allowed request body size in bytes.
	// Requests exceeding this limit will receive 413 Payload Too Large.
	// Default: 10 MB (10 * 1024 * 1024).
	MaxRequestBodySize int64 `json:"max_request_body_size"`

	// GracefulShutdownTimeout is the maximum duration to wait for in-flight requests during shutdown.
	GracefulShutdownTimeout time.Duration `json:"graceful_shutdown_timeout"`

	// EnableAIRouting toggles AI-based routing. When false, pure Round-Robin is used.
	EnableAIRouting bool `json:"enable_ai_routing"`

	// AdminAuth enables HTTP Basic Auth for admin endpoints (/healthz, /metrics).
	// If set, both AdminUser and AdminPass must be non-empty.
	AdminAuthEnabled bool   `json:"admin_auth_enabled"`
	AdminUser        string `json:"admin_user"`
	AdminPass        string `json:"admin_pass"`

	// TLSConfig holds TLS certificate and key paths for HTTPS.
	// If both TLSCertFile and TLSKeyFile are set, the server will use TLS.
	TLSCertFile string `json:"tls_cert_file"`
	TLSKeyFile  string `json:"tls_key_file"`

	// BackendURLValidation configures SSRF protection for backend URLs.
	// If enabled, only URLs with allowed schemes and non-private hosts are accepted.
	AllowPrivateBackends  bool     `json:"allow_private_backends"`  // Allow RFC1918/localhost (default false)
	AllowedBackendSchemes []string `json:"allowed_backend_schemes"` // e.g., ["http", "https"] (default both)

	// ShadowModeConfig controls the ML feedback logging (disabled by default).
	ShadowModeEnabled    bool   `json:"shadow_mode_enabled"`     // Enable shadow mode logging
	ShadowModeLogPath    string `json:"shadow_mode_log_path"`    // Log file path
	ShadowModeMaxSize    int    `json:"shadow_mode_max_size"`    // Max log file size in MB (rotation)
	ShadowModeMaxAge     int    `json:"shadow_mode_max_age"`     // Max log file age in days
	ShadowModeMaxBackups int    `json:"shadow_mode_max_backups"` // Max rotated files to keep

	// Health configures active probing and passive rolling-window health tracking.
	Health HealthConfig `json:"health"`

	// CircuitBreakers configures per-backend circuit breaker thresholds.
	CircuitBreakers CircuitBreakerConfig `json:"circuit_breakers"`

	// Routing configures algorithm selection, topology preferences, and fallback.
	Routing RoutingConfig `json:"routing"`

	// Sessions configures optional bounded session affinity.
	Sessions SessionConfig `json:"sessions"`

	// Capacity configures capacity-aware metric freshness and drain defaults.
	Capacity CapacityConfig `json:"capacity"`

	// Discovery configures optional service discovery providers.
	Discovery DiscoveryConfig `json:"discovery"`

	// Security configures deterministic CIDR filters, rate limiting, and route policies.
	Security SecurityConfig `json:"security"`

	// Admin configures the dedicated management API listener.
	Admin AdminConfig `json:"admin"`

	// Intelligence configures routing explanations, anomaly detection, and optimization.
	Intelligence IntelligenceConfig `json:"intelligence"`
}

// IntelligenceConfig configures AI operational intelligence (recommend-only by default).
type IntelligenceConfig struct {
	Enabled             bool          `json:"enabled"`
	Mode                string        `json:"mode"` // "recommend_only" (default) or "bounded_auto"
	ExplanationHistory  int           `json:"explanation_history"`
	AnalysisInterval    time.Duration `json:"analysis_interval"`
	AnomalyZThreshold   float64       `json:"anomaly_z_threshold"`
	SaturationThreshold float64       `json:"saturation_threshold"`
	MinWeight           int           `json:"min_weight"`
	MaxWeight           int           `json:"max_weight"`
	MinConfidence       float64       `json:"min_confidence"`
	MaxConfidence       float64       `json:"max_confidence"`
	Cooldown            time.Duration `json:"cooldown"`
}

// SecurityConfig holds deterministic L7 security controls.
type SecurityConfig struct {
	AllowCIDRs     []string      `json:"allow_cidrs"`
	DenyCIDRs      []string      `json:"deny_cidrs"`
	TrustedProxies []string      `json:"trusted_proxies"`
	RateLimit      RateLimitCfg  `json:"rate_limit"`
	RoutePolicies  []RoutePolicy `json:"route_policies"`
}

// RateLimitCfg configures per-client token-bucket rate limiting.
type RateLimitCfg struct {
	Enabled    bool    `json:"enabled"`
	RatePerSec float64 `json:"rate_per_sec"`
	Burst      int     `json:"burst"`
	MaxClients int     `json:"max_clients"`
}

// RoutePolicy enforces deterministic per-path access controls.
type RoutePolicy struct {
	PathPrefix     string   `json:"path_prefix" yaml:"path_prefix"`
	AllowedMethods []string `json:"allowed_methods" yaml:"allowed_methods"`
	AllowCIDRs     []string `json:"allow_cidrs" yaml:"allow_cidrs"`
	DenyCIDRs      []string `json:"deny_cidrs" yaml:"deny_cidrs"`
	MaxBodySize    int64    `json:"max_body_size" yaml:"max_body_size"`
	Deny           bool     `json:"deny" yaml:"deny"`
}

// AdminConfig configures the separate management listener.
type AdminConfig struct {
	Enabled                 bool   `json:"enabled"`
	ListenAddr              string `json:"listen_addr"`
	BearerToken             string `json:"bearer_token"`
	MaxBodyBytes            int64  `json:"max_body_bytes"`
	AllowInsecureLocalAdmin bool   `json:"allow_insecure_local_admin"`
}

// DiscoveryConfig configures Static YAML, Docker, Kubernetes, and DNS discovery.
type DiscoveryConfig struct {
	Static struct {
		Enabled       bool          `json:"enabled"`
		FilePath      string        `json:"file_path"`
		WatchInterval time.Duration `json:"watch_interval"`
	} `json:"static"`

	Docker struct {
		Enabled        bool          `json:"enabled"`
		Host           string        `json:"host"`
		ResyncInterval time.Duration `json:"resync_interval"`
	} `json:"docker"`

	Kubernetes struct {
		Enabled        bool          `json:"enabled"`
		Kubeconfig     string        `json:"kubeconfig"`
		Namespaces     []string      `json:"namespaces"`
		LabelSelector  string        `json:"label_selector"`
		ServiceNames   []string      `json:"service_names"`
		PortName       string        `json:"port_name"`
		Scheme         string        `json:"scheme"`
		HealthPath     string        `json:"health_path"`
		ResyncInterval time.Duration `json:"resync_interval"`
	} `json:"kubernetes"`

	DNS struct {
		Enabled           bool          `json:"enabled"`
		RefreshInterval   time.Duration `json:"refresh_interval"`
		LookupTimeout     time.Duration `json:"lookup_timeout"`
		RetainStaleOnFail bool          `json:"retain_stale_on_fail"`
		StaleTTL          time.Duration `json:"stale_ttl"`
		Targets           []DNSTarget   `json:"targets"`
	} `json:"dns"`
}

// DNSTarget defines a DNS discovery entry.
type DNSTarget struct {
	Name        string `json:"name" yaml:"name"`
	Host        string `json:"host" yaml:"host"`
	RecordType  string `json:"record_type" yaml:"record_type"`
	SRVService  string `json:"srv_service" yaml:"srv_service"`
	SRVProto    string `json:"srv_proto" yaml:"srv_proto"`
	Port        int    `json:"port" yaml:"port"`
	Scheme      string `json:"scheme" yaml:"scheme"`
	Weight      int    `json:"weight" yaml:"weight"`
	HealthPath  string `json:"health_path" yaml:"health_path"`
	Region      string `json:"region" yaml:"region"`
	Zone        string `json:"zone" yaml:"zone"`
	Description string `json:"description" yaml:"description"`
}

// RoutingConfig configures routing algorithms and topology awareness.
type RoutingConfig struct {
	Algorithm         string `json:"algorithm"`          // "ai", "round_robin", "weighted", "least_connections", "capacity"
	FallbackAlgorithm string `json:"fallback_algorithm"` // "round_robin", "weighted", "least_connections", "capacity"
	TopologyAware     bool   `json:"topology_aware"`
	LocalRegion       string `json:"local_region"`
	LocalZone         string `json:"local_zone"`
}

// SessionConfig controls optional session persistence.
type SessionConfig struct {
	Strategy   string        `json:"strategy"` // "none", "client_ip", "cookie"
	CookieName string        `json:"cookie_name"`
	TTL        time.Duration `json:"ttl"`
	MaxEntries int           `json:"max_entries"`
}

// CapacityConfig controls capacity-aware routing and draining timeouts.
type CapacityConfig struct {
	MetricStaleAfter time.Duration `json:"metric_stale_after"`
	DrainTimeout     time.Duration `json:"drain_timeout"`
}

// HealthConfig controls active and passive backend health checks.
type HealthConfig struct {
	ActiveEnabled          bool          `json:"active_enabled"`
	Interval               time.Duration `json:"interval"`
	Timeout                time.Duration `json:"timeout"`
	Path                   string        `json:"path"`
	FailureThreshold       int           `json:"failure_threshold"`
	RecoveryThreshold      int           `json:"recovery_threshold"`
	PassiveEnabled         bool          `json:"passive_enabled"`
	PassiveWindow          time.Duration `json:"passive_window"`
	PassiveErrorThreshold  float64       `json:"passive_error_threshold"`
	PassiveMinSamples      int           `json:"passive_min_samples"`
	PassiveLatencyDegraded time.Duration `json:"passive_latency_degraded"`
	ProbeConcurrency       int           `json:"probe_concurrency"`
}

// CircuitBreakerConfig controls per-backend circuit breaking.
type CircuitBreakerConfig struct {
	Enabled             bool          `json:"enabled"`
	ConsecutiveFailures int           `json:"consecutive_failures"`
	OpenDuration        time.Duration `json:"open_duration"`
	HalfOpenMaxProbes   int           `json:"half_open_max_probes"`
}

// DefaultConfig returns a production-grade default configuration.
func DefaultConfig() *Config {
	return &Config{
		ListenAddr: ":8080",
		Backends: []Backend{
			{Name: "gpu_cluster", URL: "http://host.docker.internal:9001", Description: "High-compute nodes for machine learning APIs"},
			{Name: "standard_nodes", URL: "http://host.docker.internal:9002", Description: "Standard instances for typical CRUD endpoints"},
			{Name: "quarantine", URL: "http://host.docker.internal:9003", Description: "Blackhole destination for malicious or WAF-blocked payloads"},
		},
		ModelPath:               "models/laya_typed_decisions.int8.onnx",
		TokenizerPath:           "laya-typed-decisions/tokenizer/tokenizer.json",
		ONNXLibPath:             "",
		InferenceWorkers:        4,
		InferenceTimeout:        10 * time.Millisecond,
		ConfidenceThreshold:     0.85,
		Temperature:             1.0,
		InferenceCacheSize:      4096,
		InferenceCacheTTL:       10 * time.Second,
		MaxSeqLen:               512,
		HeadMaxLen:              256,
		DebugInference:          false,
		MaxIdleConnsPerHost:     1000,
		MaxRequestBodySize:      10 * 1024 * 1024, // 10 MB
		GracefulShutdownTimeout: 30 * time.Second,
		EnableAIRouting:         true,
		AllowPrivateBackends:    false,
		AllowedBackendSchemes:   []string{"http", "https"},
		ShadowModeEnabled:       false,
		ShadowModeLogPath:       "shadow_mode_low_confidence.log",
		ShadowModeMaxSize:       100, // 100 MB
		ShadowModeMaxAge:        30,  // 30 days
		ShadowModeMaxBackups:    10,
		Health: HealthConfig{
			ActiveEnabled:          true,
			Interval:               5 * time.Second,
			Timeout:                2 * time.Second,
			Path:                   "/healthz",
			FailureThreshold:       3,
			RecoveryThreshold:      2,
			PassiveEnabled:         true,
			PassiveWindow:          30 * time.Second,
			PassiveErrorThreshold:  0.5,
			PassiveMinSamples:      10,
			PassiveLatencyDegraded: 1 * time.Second,
			ProbeConcurrency:       16,
		},
		CircuitBreakers: CircuitBreakerConfig{
			Enabled:             true,
			ConsecutiveFailures: 5,
			OpenDuration:        15 * time.Second,
			HalfOpenMaxProbes:   3,
		},
		Routing: RoutingConfig{
			Algorithm:         "ai",
			FallbackAlgorithm: "round_robin",
			TopologyAware:     true,
		},
		Sessions: SessionConfig{
			Strategy:   "none",
			CookieName: "l7lb_affinity",
			TTL:        30 * time.Minute,
			MaxEntries: 10000,
		},
		Capacity: CapacityConfig{
			MetricStaleAfter: 30 * time.Second,
			DrainTimeout:     15 * time.Second,
		},
		Security: SecurityConfig{
			RateLimit: RateLimitCfg{
				Enabled:    false,
				RatePerSec: 100,
				Burst:      200,
				MaxClients: 10000,
			},
		},
		Admin: AdminConfig{
			Enabled:      true,
			ListenAddr:   "127.0.0.1:9090",
			MaxBodyBytes: 1 << 20, // 1 MB
		},
		Intelligence: IntelligenceConfig{
			Enabled:             true,
			Mode:                "recommend_only",
			ExplanationHistory:  256,
			AnalysisInterval:    10 * time.Second,
			AnomalyZThreshold:   3.0,
			SaturationThreshold: 0.85,
			MinWeight:           1,
			MaxWeight:           20,
			MinConfidence:       0.60,
			MaxConfidence:       0.95,
			Cooldown:            30 * time.Second,
		},
	}
}
