package config

import (
	"fmt"
	"os"
	"time"

	"gopkg.in/yaml.v3"
)

// YAMLConfig represents the unified YAML configuration schema.
// Pointer fields allow distinguishing omitted values (preserve default) from explicit zero values.
type YAMLConfig struct {
	Server *struct {
		ListenAddr              *string        `yaml:"listen_addr"`
		MaxIdleConnsPerHost     *int           `yaml:"max_idle_conns_per_host"`
		MaxRequestBodySize      *int64         `yaml:"max_request_body_size"`
		GracefulShutdownTimeout *time.Duration `yaml:"graceful_shutdown_timeout"`
		TLSCertFile             *string        `yaml:"tls_cert_file"`
		TLSKeyFile              *string        `yaml:"tls_key_file"`
	} `yaml:"server"`

	AI *struct {
		Enabled             *bool          `yaml:"enabled"`
		ModelPath           *string        `yaml:"model_path"`
		TokenizerPath       *string        `yaml:"tokenizer_path"`
		ONNXLibPath         *string        `yaml:"onnx_lib_path"`
		Workers             *int           `yaml:"workers"`
		Timeout             *time.Duration `yaml:"timeout"`
		ConfidenceThreshold *float64       `yaml:"confidence_threshold"`
		Temperature         *float64       `yaml:"temperature"`
		CacheSize           *int           `yaml:"cache_size"`
		CacheTTL            *time.Duration `yaml:"cache_ttl"`
		MaxSeqLen           *int           `yaml:"max_seq_len"`
		HeadMaxLen          *int           `yaml:"head_max_len"`
		Debug               *bool          `yaml:"debug"`
	} `yaml:"ai"`

	Backends []Backend `yaml:"backends"`

	Security *struct {
		AllowPrivateBackends  *bool         `yaml:"allow_private_backends"`
		AllowedBackendSchemes []string      `yaml:"allowed_backend_schemes"`
		AdminAuthEnabled      *bool         `yaml:"admin_auth_enabled"`
		AdminUser             *string       `yaml:"admin_user"`
		AdminPass             *string       `yaml:"admin_pass"`
		AllowCIDRs            []string      `yaml:"allow_cidrs"`
		DenyCIDRs             []string      `yaml:"deny_cidrs"`
		TrustedProxies        []string      `yaml:"trusted_proxies"`
		RoutePolicies         []RoutePolicy `yaml:"route_policies"`
		RateLimit             *struct {
			Enabled    *bool    `yaml:"enabled"`
			RatePerSec *float64 `yaml:"rate_per_sec"`
			Burst      *int     `yaml:"burst"`
			MaxClients *int     `yaml:"max_clients"`
		} `yaml:"rate_limit"`
	} `yaml:"security"`

	Admin *struct {
		Enabled                 *bool   `yaml:"enabled"`
		ListenAddr              *string `yaml:"listen_addr"`
		BearerToken             *string `yaml:"bearer_token"`
		MaxBodyBytes            *int64  `yaml:"max_body_bytes"`
		AllowInsecureLocalAdmin *bool   `yaml:"allow_insecure_local_admin"`
	} `yaml:"admin"`

	Intelligence *struct {
		Enabled             *bool          `yaml:"enabled"`
		Mode                *string        `yaml:"mode"`
		ExplanationHistory  *int           `yaml:"explanation_history"`
		AnalysisInterval    *time.Duration `yaml:"analysis_interval"`
		AnomalyZThreshold   *float64       `yaml:"anomaly_z_threshold"`
		SaturationThreshold *float64       `yaml:"saturation_threshold"`
		MinWeight           *int           `yaml:"min_weight"`
		MaxWeight           *int           `yaml:"max_weight"`
		MinConfidence       *float64       `yaml:"min_confidence"`
		MaxConfidence       *float64       `yaml:"max_confidence"`
		Cooldown            *time.Duration `yaml:"cooldown"`
	} `yaml:"intelligence"`

	Observability *struct {
		ShadowModeEnabled    *bool   `yaml:"shadow_mode_enabled"`
		ShadowModeLogPath    *string `yaml:"shadow_mode_log_path"`
		ShadowModeMaxSize    *int    `yaml:"shadow_mode_max_size"`
		ShadowModeMaxAge     *int    `yaml:"shadow_mode_max_age"`
		ShadowModeMaxBackups *int    `yaml:"shadow_mode_max_backups"`
	} `yaml:"observability"`

	Health *struct {
		ActiveEnabled          *bool          `yaml:"active_enabled"`
		Interval               *time.Duration `yaml:"interval"`
		Timeout                *time.Duration `yaml:"timeout"`
		Path                   *string        `yaml:"path"`
		FailureThreshold       *int           `yaml:"failure_threshold"`
		RecoveryThreshold      *int           `yaml:"recovery_threshold"`
		PassiveEnabled         *bool          `yaml:"passive_enabled"`
		PassiveWindow          *time.Duration `yaml:"passive_window"`
		PassiveErrorThreshold  *float64       `yaml:"passive_error_threshold"`
		PassiveMinSamples      *int           `yaml:"passive_min_samples"`
		PassiveLatencyDegraded *time.Duration `yaml:"passive_latency_degraded"`
		ProbeConcurrency       *int           `yaml:"probe_concurrency"`
	} `yaml:"health"`

	CircuitBreakers *struct {
		Enabled             *bool          `yaml:"enabled"`
		ConsecutiveFailures *int           `yaml:"consecutive_failures"`
		OpenDuration        *time.Duration `yaml:"open_duration"`
		HalfOpenMaxProbes   *int           `yaml:"half_open_max_probes"`
	} `yaml:"circuit_breakers"`

	Routing *struct {
		Algorithm         *string `yaml:"algorithm"`
		FallbackAlgorithm *string `yaml:"fallback_algorithm"`
		TopologyAware     *bool   `yaml:"topology_aware"`
		LocalRegion       *string `yaml:"local_region"`
		LocalZone         *string `yaml:"local_zone"`
	} `yaml:"routing"`

	Sessions *struct {
		Strategy   *string        `yaml:"strategy"`
		CookieName *string        `yaml:"cookie_name"`
		TTL        *time.Duration `yaml:"ttl"`
		MaxEntries *int           `yaml:"max_entries"`
	} `yaml:"sessions"`

	Capacity *struct {
		MetricStaleAfter *time.Duration `yaml:"metric_stale_after"`
		DrainTimeout     *time.Duration `yaml:"drain_timeout"`
	} `yaml:"capacity"`

	Discovery *struct {
		Static *struct {
			Enabled       *bool          `yaml:"enabled"`
			FilePath      *string        `yaml:"file_path"`
			WatchInterval *time.Duration `yaml:"watch_interval"`
		} `yaml:"static"`
		Docker *struct {
			Enabled        *bool          `yaml:"enabled"`
			Host           *string        `yaml:"host"`
			ResyncInterval *time.Duration `yaml:"resync_interval"`
		} `yaml:"docker"`
		Kubernetes *struct {
			Enabled        *bool          `yaml:"enabled"`
			Kubeconfig     *string        `yaml:"kubeconfig"`
			Namespaces     []string       `yaml:"namespaces"`
			LabelSelector  *string        `yaml:"label_selector"`
			ServiceNames   []string       `yaml:"service_names"`
			PortName       *string        `yaml:"port_name"`
			Scheme         *string        `yaml:"scheme"`
			HealthPath     *string        `yaml:"health_path"`
			ResyncInterval *time.Duration `yaml:"resync_interval"`
		} `yaml:"kubernetes"`
		DNS *struct {
			Enabled           *bool          `yaml:"enabled"`
			RefreshInterval   *time.Duration `yaml:"refresh_interval"`
			LookupTimeout     *time.Duration `yaml:"lookup_timeout"`
			RetainStaleOnFail *bool          `yaml:"retain_stale_on_fail"`
			StaleTTL          *time.Duration `yaml:"stale_ttl"`
			Targets           []DNSTarget    `yaml:"targets"`
		} `yaml:"dns"`
	} `yaml:"discovery"`
}

// LoadFromYAML reads a YAML configuration file and overlays any explicitly set
// fields onto base (or DefaultConfig() if base is nil).
func LoadFromYAML(path string, base *Config) (*Config, error) {
	if base == nil {
		base = DefaultConfig()
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read config %q: %w", path, err)
	}
	var yc YAMLConfig
	dec := yaml.NewDecoder(stringsReader(data))
	dec.KnownFields(true)
	if err := dec.Decode(&yc); err != nil {
		return nil, fmt.Errorf("parse yaml config %q: %w", path, err)
	}

	applyYAML(base, &yc)
	return base, nil
}

func applyYAML(cfg *Config, yc *YAMLConfig) {
	if yc.Server != nil {
		if yc.Server.ListenAddr != nil {
			cfg.ListenAddr = *yc.Server.ListenAddr
		}
		if yc.Server.MaxIdleConnsPerHost != nil {
			cfg.MaxIdleConnsPerHost = *yc.Server.MaxIdleConnsPerHost
		}
		if yc.Server.MaxRequestBodySize != nil {
			cfg.MaxRequestBodySize = *yc.Server.MaxRequestBodySize
		}
		if yc.Server.GracefulShutdownTimeout != nil {
			cfg.GracefulShutdownTimeout = *yc.Server.GracefulShutdownTimeout
		}
		if yc.Server.TLSCertFile != nil {
			cfg.TLSCertFile = *yc.Server.TLSCertFile
		}
		if yc.Server.TLSKeyFile != nil {
			cfg.TLSKeyFile = *yc.Server.TLSKeyFile
		}
	}

	if yc.AI != nil {
		if yc.AI.Enabled != nil {
			cfg.EnableAIRouting = *yc.AI.Enabled
		}
		if yc.AI.ModelPath != nil {
			cfg.ModelPath = *yc.AI.ModelPath
		}
		if yc.AI.TokenizerPath != nil {
			cfg.TokenizerPath = *yc.AI.TokenizerPath
		}
		if yc.AI.ONNXLibPath != nil {
			cfg.ONNXLibPath = *yc.AI.ONNXLibPath
		}
		if yc.AI.Workers != nil {
			cfg.InferenceWorkers = *yc.AI.Workers
		}
		if yc.AI.Timeout != nil {
			cfg.InferenceTimeout = *yc.AI.Timeout
		}
		if yc.AI.ConfidenceThreshold != nil {
			cfg.ConfidenceThreshold = *yc.AI.ConfidenceThreshold
		}
		if yc.AI.Temperature != nil {
			cfg.Temperature = *yc.AI.Temperature
		}
		if yc.AI.CacheSize != nil {
			cfg.InferenceCacheSize = *yc.AI.CacheSize
		}
		if yc.AI.CacheTTL != nil {
			cfg.InferenceCacheTTL = *yc.AI.CacheTTL
		}
		if yc.AI.MaxSeqLen != nil {
			cfg.MaxSeqLen = *yc.AI.MaxSeqLen
		}
		if yc.AI.HeadMaxLen != nil {
			cfg.HeadMaxLen = *yc.AI.HeadMaxLen
		}
		if yc.AI.Debug != nil {
			cfg.DebugInference = *yc.AI.Debug
		}
	}

	if len(yc.Backends) > 0 {
		cfg.Backends = make([]Backend, len(yc.Backends))
		copy(cfg.Backends, yc.Backends)
	}

	if yc.Security != nil {
		if yc.Security.AllowPrivateBackends != nil {
			cfg.AllowPrivateBackends = *yc.Security.AllowPrivateBackends
		}
		if len(yc.Security.AllowedBackendSchemes) > 0 {
			cfg.AllowedBackendSchemes = append([]string(nil), yc.Security.AllowedBackendSchemes...)
		}
		if yc.Security.AdminAuthEnabled != nil {
			cfg.AdminAuthEnabled = *yc.Security.AdminAuthEnabled
		}
		if yc.Security.AdminUser != nil {
			cfg.AdminUser = *yc.Security.AdminUser
		}
		if yc.Security.AdminPass != nil {
			cfg.AdminPass = *yc.Security.AdminPass
		}
		if len(yc.Security.AllowCIDRs) > 0 {
			cfg.Security.AllowCIDRs = append([]string(nil), yc.Security.AllowCIDRs...)
		}
		if len(yc.Security.DenyCIDRs) > 0 {
			cfg.Security.DenyCIDRs = append([]string(nil), yc.Security.DenyCIDRs...)
		}
		if len(yc.Security.TrustedProxies) > 0 {
			cfg.Security.TrustedProxies = append([]string(nil), yc.Security.TrustedProxies...)
		}
		if len(yc.Security.RoutePolicies) > 0 {
			cfg.Security.RoutePolicies = append([]RoutePolicy(nil), yc.Security.RoutePolicies...)
		}
		if yc.Security.RateLimit != nil {
			if yc.Security.RateLimit.Enabled != nil {
				cfg.Security.RateLimit.Enabled = *yc.Security.RateLimit.Enabled
			}
			if yc.Security.RateLimit.RatePerSec != nil {
				cfg.Security.RateLimit.RatePerSec = *yc.Security.RateLimit.RatePerSec
			}
			if yc.Security.RateLimit.Burst != nil {
				cfg.Security.RateLimit.Burst = *yc.Security.RateLimit.Burst
			}
			if yc.Security.RateLimit.MaxClients != nil {
				cfg.Security.RateLimit.MaxClients = *yc.Security.RateLimit.MaxClients
			}
		}
	}

	if yc.Admin != nil {
		if yc.Admin.Enabled != nil {
			cfg.Admin.Enabled = *yc.Admin.Enabled
		}
		if yc.Admin.ListenAddr != nil {
			cfg.Admin.ListenAddr = *yc.Admin.ListenAddr
		}
		if yc.Admin.BearerToken != nil {
			cfg.Admin.BearerToken = *yc.Admin.BearerToken
		}
		if yc.Admin.MaxBodyBytes != nil {
			cfg.Admin.MaxBodyBytes = *yc.Admin.MaxBodyBytes
		}
		if yc.Admin.AllowInsecureLocalAdmin != nil {
			cfg.Admin.AllowInsecureLocalAdmin = *yc.Admin.AllowInsecureLocalAdmin
		}
	}

	if yc.Observability != nil {
		if yc.Observability.ShadowModeEnabled != nil {
			cfg.ShadowModeEnabled = *yc.Observability.ShadowModeEnabled
		}
		if yc.Observability.ShadowModeLogPath != nil {
			cfg.ShadowModeLogPath = *yc.Observability.ShadowModeLogPath
		}
		if yc.Observability.ShadowModeMaxSize != nil {
			cfg.ShadowModeMaxSize = *yc.Observability.ShadowModeMaxSize
		}
		if yc.Observability.ShadowModeMaxAge != nil {
			cfg.ShadowModeMaxAge = *yc.Observability.ShadowModeMaxAge
		}
		if yc.Observability.ShadowModeMaxBackups != nil {
			cfg.ShadowModeMaxBackups = *yc.Observability.ShadowModeMaxBackups
		}
	}

	if yc.Health != nil {
		if yc.Health.ActiveEnabled != nil {
			cfg.Health.ActiveEnabled = *yc.Health.ActiveEnabled
		}
		if yc.Health.Interval != nil {
			cfg.Health.Interval = *yc.Health.Interval
		}
		if yc.Health.Timeout != nil {
			cfg.Health.Timeout = *yc.Health.Timeout
		}
		if yc.Health.Path != nil {
			cfg.Health.Path = *yc.Health.Path
		}
		if yc.Health.FailureThreshold != nil {
			cfg.Health.FailureThreshold = *yc.Health.FailureThreshold
		}
		if yc.Health.RecoveryThreshold != nil {
			cfg.Health.RecoveryThreshold = *yc.Health.RecoveryThreshold
		}
		if yc.Health.PassiveEnabled != nil {
			cfg.Health.PassiveEnabled = *yc.Health.PassiveEnabled
		}
		if yc.Health.PassiveWindow != nil {
			cfg.Health.PassiveWindow = *yc.Health.PassiveWindow
		}
		if yc.Health.PassiveErrorThreshold != nil {
			cfg.Health.PassiveErrorThreshold = *yc.Health.PassiveErrorThreshold
		}
		if yc.Health.PassiveMinSamples != nil {
			cfg.Health.PassiveMinSamples = *yc.Health.PassiveMinSamples
		}
		if yc.Health.PassiveLatencyDegraded != nil {
			cfg.Health.PassiveLatencyDegraded = *yc.Health.PassiveLatencyDegraded
		}
		if yc.Health.ProbeConcurrency != nil {
			cfg.Health.ProbeConcurrency = *yc.Health.ProbeConcurrency
		}
	}

	if yc.CircuitBreakers != nil {
		if yc.CircuitBreakers.Enabled != nil {
			cfg.CircuitBreakers.Enabled = *yc.CircuitBreakers.Enabled
		}
		if yc.CircuitBreakers.ConsecutiveFailures != nil {
			cfg.CircuitBreakers.ConsecutiveFailures = *yc.CircuitBreakers.ConsecutiveFailures
		}
		if yc.CircuitBreakers.OpenDuration != nil {
			cfg.CircuitBreakers.OpenDuration = *yc.CircuitBreakers.OpenDuration
		}
		if yc.CircuitBreakers.HalfOpenMaxProbes != nil {
			cfg.CircuitBreakers.HalfOpenMaxProbes = *yc.CircuitBreakers.HalfOpenMaxProbes
		}
	}

	if yc.Routing != nil {
		if yc.Routing.Algorithm != nil {
			cfg.Routing.Algorithm = *yc.Routing.Algorithm
		}
		if yc.Routing.FallbackAlgorithm != nil {
			cfg.Routing.FallbackAlgorithm = *yc.Routing.FallbackAlgorithm
		}
		if yc.Routing.TopologyAware != nil {
			cfg.Routing.TopologyAware = *yc.Routing.TopologyAware
		}
		if yc.Routing.LocalRegion != nil {
			cfg.Routing.LocalRegion = *yc.Routing.LocalRegion
		}
		if yc.Routing.LocalZone != nil {
			cfg.Routing.LocalZone = *yc.Routing.LocalZone
		}
	}

	if yc.Sessions != nil {
		if yc.Sessions.Strategy != nil {
			cfg.Sessions.Strategy = *yc.Sessions.Strategy
		}
		if yc.Sessions.CookieName != nil {
			cfg.Sessions.CookieName = *yc.Sessions.CookieName
		}
		if yc.Sessions.TTL != nil {
			cfg.Sessions.TTL = *yc.Sessions.TTL
		}
		if yc.Sessions.MaxEntries != nil {
			cfg.Sessions.MaxEntries = *yc.Sessions.MaxEntries
		}
	}

	if yc.Capacity != nil {
		if yc.Capacity.MetricStaleAfter != nil {
			cfg.Capacity.MetricStaleAfter = *yc.Capacity.MetricStaleAfter
		}
		if yc.Capacity.DrainTimeout != nil {
			cfg.Capacity.DrainTimeout = *yc.Capacity.DrainTimeout
		}
	}

	if yc.Discovery != nil {
		if yc.Discovery.Static != nil {
			if yc.Discovery.Static.Enabled != nil {
				cfg.Discovery.Static.Enabled = *yc.Discovery.Static.Enabled
			}
			if yc.Discovery.Static.FilePath != nil {
				cfg.Discovery.Static.FilePath = *yc.Discovery.Static.FilePath
			}
			if yc.Discovery.Static.WatchInterval != nil {
				cfg.Discovery.Static.WatchInterval = *yc.Discovery.Static.WatchInterval
			}
		}
		if yc.Discovery.Docker != nil {
			if yc.Discovery.Docker.Enabled != nil {
				cfg.Discovery.Docker.Enabled = *yc.Discovery.Docker.Enabled
			}
			if yc.Discovery.Docker.Host != nil {
				cfg.Discovery.Docker.Host = *yc.Discovery.Docker.Host
			}
			if yc.Discovery.Docker.ResyncInterval != nil {
				cfg.Discovery.Docker.ResyncInterval = *yc.Discovery.Docker.ResyncInterval
			}
		}
		if yc.Discovery.Kubernetes != nil {
			if yc.Discovery.Kubernetes.Enabled != nil {
				cfg.Discovery.Kubernetes.Enabled = *yc.Discovery.Kubernetes.Enabled
			}
			if yc.Discovery.Kubernetes.Kubeconfig != nil {
				cfg.Discovery.Kubernetes.Kubeconfig = *yc.Discovery.Kubernetes.Kubeconfig
			}
			if len(yc.Discovery.Kubernetes.Namespaces) > 0 {
				cfg.Discovery.Kubernetes.Namespaces = append([]string(nil), yc.Discovery.Kubernetes.Namespaces...)
			}
			if yc.Discovery.Kubernetes.LabelSelector != nil {
				cfg.Discovery.Kubernetes.LabelSelector = *yc.Discovery.Kubernetes.LabelSelector
			}
			if len(yc.Discovery.Kubernetes.ServiceNames) > 0 {
				cfg.Discovery.Kubernetes.ServiceNames = append([]string(nil), yc.Discovery.Kubernetes.ServiceNames...)
			}
			if yc.Discovery.Kubernetes.PortName != nil {
				cfg.Discovery.Kubernetes.PortName = *yc.Discovery.Kubernetes.PortName
			}
			if yc.Discovery.Kubernetes.Scheme != nil {
				cfg.Discovery.Kubernetes.Scheme = *yc.Discovery.Kubernetes.Scheme
			}
			if yc.Discovery.Kubernetes.HealthPath != nil {
				cfg.Discovery.Kubernetes.HealthPath = *yc.Discovery.Kubernetes.HealthPath
			}
			if yc.Discovery.Kubernetes.ResyncInterval != nil {
				cfg.Discovery.Kubernetes.ResyncInterval = *yc.Discovery.Kubernetes.ResyncInterval
			}
		}
		if yc.Discovery.DNS != nil {
			if yc.Discovery.DNS.Enabled != nil {
				cfg.Discovery.DNS.Enabled = *yc.Discovery.DNS.Enabled
			}
			if yc.Discovery.DNS.RefreshInterval != nil {
				cfg.Discovery.DNS.RefreshInterval = *yc.Discovery.DNS.RefreshInterval
			}
			if yc.Discovery.DNS.LookupTimeout != nil {
				cfg.Discovery.DNS.LookupTimeout = *yc.Discovery.DNS.LookupTimeout
			}
			if yc.Discovery.DNS.RetainStaleOnFail != nil {
				cfg.Discovery.DNS.RetainStaleOnFail = *yc.Discovery.DNS.RetainStaleOnFail
			}
			if yc.Discovery.DNS.StaleTTL != nil {
				cfg.Discovery.DNS.StaleTTL = *yc.Discovery.DNS.StaleTTL
			}
			if len(yc.Discovery.DNS.Targets) > 0 {
				cfg.Discovery.DNS.Targets = append([]DNSTarget(nil), yc.Discovery.DNS.Targets...)
			}
		}
	}

	if yc.Intelligence != nil {
		if yc.Intelligence.Enabled != nil {
			cfg.Intelligence.Enabled = *yc.Intelligence.Enabled
		}
		if yc.Intelligence.Mode != nil {
			cfg.Intelligence.Mode = *yc.Intelligence.Mode
		}
		if yc.Intelligence.ExplanationHistory != nil {
			cfg.Intelligence.ExplanationHistory = *yc.Intelligence.ExplanationHistory
		}
		if yc.Intelligence.AnalysisInterval != nil {
			cfg.Intelligence.AnalysisInterval = *yc.Intelligence.AnalysisInterval
		}
		if yc.Intelligence.AnomalyZThreshold != nil {
			cfg.Intelligence.AnomalyZThreshold = *yc.Intelligence.AnomalyZThreshold
		}
		if yc.Intelligence.SaturationThreshold != nil {
			cfg.Intelligence.SaturationThreshold = *yc.Intelligence.SaturationThreshold
		}
		if yc.Intelligence.MinWeight != nil {
			cfg.Intelligence.MinWeight = *yc.Intelligence.MinWeight
		}
		if yc.Intelligence.MaxWeight != nil {
			cfg.Intelligence.MaxWeight = *yc.Intelligence.MaxWeight
		}
		if yc.Intelligence.MinConfidence != nil {
			cfg.Intelligence.MinConfidence = *yc.Intelligence.MinConfidence
		}
		if yc.Intelligence.MaxConfidence != nil {
			cfg.Intelligence.MaxConfidence = *yc.Intelligence.MaxConfidence
		}
		if yc.Intelligence.Cooldown != nil {
			cfg.Intelligence.Cooldown = *yc.Intelligence.Cooldown
		}
	}
}
