package config

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestDefaultConfig_ValidValues(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.ListenAddr != ":8080" {
		t.Fatalf("ListenAddr = %q, want :8080", cfg.ListenAddr)
	}
	if cfg.InferenceTimeout != 10*time.Millisecond {
		t.Fatalf("InferenceTimeout = %v, want 10ms", cfg.InferenceTimeout)
	}
	if cfg.ConfidenceThreshold != 0.85 {
		t.Fatalf("ConfidenceThreshold = %v, want 0.85", cfg.ConfidenceThreshold)
	}
	if cfg.DebugInference {
		t.Fatal("DebugInference should default to false")
	}
}

func TestLoadFromYAML_PreservesOmittedDefaults(t *testing.T) {
	dir := t.TempDir()
	cfgFile := filepath.Join(dir, "config.yaml")
	content := `
server:
  listen_addr: ":9091"
ai:
  confidence_threshold: 0.72
  workers: 8
security:
  allow_private_backends: true
backends:
  - name: api
    url: http://127.0.0.1:9001
    description: API tier
`
	if err := os.WriteFile(cfgFile, []byte(content), 0600); err != nil {
		t.Fatal(err)
	}

	cfg, err := LoadFromYAML(cfgFile, nil)
	if err != nil {
		t.Fatalf("LoadFromYAML: %v", err)
	}
	if cfg.ListenAddr != ":9091" {
		t.Errorf("ListenAddr = %q, want :9091", cfg.ListenAddr)
	}
	if cfg.ConfidenceThreshold != 0.72 {
		t.Errorf("ConfidenceThreshold = %v, want 0.72", cfg.ConfidenceThreshold)
	}
	if cfg.InferenceWorkers != 8 {
		t.Errorf("InferenceWorkers = %d, want 8", cfg.InferenceWorkers)
	}
	// Omitted field must retain default
	if cfg.InferenceTimeout != 10*time.Millisecond {
		t.Errorf("InferenceTimeout = %v, want preserved default 10ms", cfg.InferenceTimeout)
	}
	if err := cfg.Validate(); err != nil {
		t.Errorf("Validate: %v", err)
	}
}

func TestLoadFromYAML_RejectsUnknownFields(t *testing.T) {
	dir := t.TempDir()
	cfgFile := filepath.Join(dir, "bad.yaml")
	if err := os.WriteFile(cfgFile, []byte("unknown_section:\n  foo: bar\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadFromYAML(cfgFile, nil); err == nil {
		t.Fatal("expected error for unknown YAML field")
	}
}

func TestValidate_ErrorsAndSSRF(t *testing.T) {
	cfg := DefaultConfig()
	cfg.AllowPrivateBackends = false
	cfg.Backends = []Backend{{Name: "local", URL: "http://127.0.0.1:9001"}}
	if err := cfg.Validate(); err == nil {
		t.Fatal("expected SSRF error for loopback backend when AllowPrivateBackends is false")
	}

	cfg.AllowPrivateBackends = true
	if err := cfg.Validate(); err != nil {
		t.Fatalf("expected valid config when AllowPrivateBackends is true: %v", err)
	}

	cfg.ConfidenceThreshold = 1.5
	if err := cfg.Validate(); err == nil {
		t.Fatal("expected error for confidence_threshold > 1")
	}

	cfg.ConfidenceThreshold = 0.85
	cfg.TLSCertFile = "cert.pem"
	if err := cfg.Validate(); err == nil {
		t.Fatal("expected error when only tls_cert_file is set")
	}
}
