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
		AllowPrivateBackends  *bool    `yaml:"allow_private_backends"`
		AllowedBackendSchemes []string `yaml:"allowed_backend_schemes"`
		AdminAuthEnabled      *bool    `yaml:"admin_auth_enabled"`
		AdminUser             *string  `yaml:"admin_user"`
		AdminPass             *string  `yaml:"admin_pass"`
	} `yaml:"security"`

	Observability *struct {
		ShadowModeEnabled    *bool   `yaml:"shadow_mode_enabled"`
		ShadowModeLogPath    *string `yaml:"shadow_mode_log_path"`
		ShadowModeMaxSize    *int    `yaml:"shadow_mode_max_size"`
		ShadowModeMaxAge     *int    `yaml:"shadow_mode_max_age"`
		ShadowModeMaxBackups *int    `yaml:"shadow_mode_max_backups"`
	} `yaml:"observability"`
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
}
