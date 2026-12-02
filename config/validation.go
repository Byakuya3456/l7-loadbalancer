package config

import (
	"bytes"
	"fmt"
	"io"
	"net"
	"net/url"
	"strings"
)

func stringsReader(b []byte) io.Reader {
	return bytes.NewReader(b)
}

// Validate checks configuration invariants across server, AI, TLS, admin auth,
// and backend URL SSRF rules.
func (c *Config) Validate() error {
	if c.ListenAddr == "" {
		return fmt.Errorf("server.listen_addr must not be empty")
	}
	if c.InferenceWorkers < 1 {
		return fmt.Errorf("ai.workers must be >= 1, got %d", c.InferenceWorkers)
	}
	if c.InferenceTimeout <= 0 {
		return fmt.Errorf("ai.timeout must be > 0, got %s", c.InferenceTimeout)
	}
	if c.ConfidenceThreshold < 0 || c.ConfidenceThreshold > 1 {
		return fmt.Errorf("ai.confidence_threshold must be in [0, 1], got %v", c.ConfidenceThreshold)
	}
	if c.Temperature <= 0 {
		return fmt.Errorf("ai.temperature must be > 0, got %v", c.Temperature)
	}
	if c.MaxRequestBodySize < 0 {
		return fmt.Errorf("server.max_request_body_size must be >= 0, got %d", c.MaxRequestBodySize)
	}
	if (c.TLSCertFile != "") != (c.TLSKeyFile != "") {
		return fmt.Errorf("both tls_cert_file and tls_key_file must be set together")
	}
	if c.AdminAuthEnabled && (c.AdminUser == "" || c.AdminPass == "") {
		return fmt.Errorf("admin_user and admin_pass must both be non-empty when admin_auth_enabled is true")
	}
	return c.ValidateBackends()
}

// ValidateBackends validates all backend URLs against SSRF protection rules.
// Returns an error if any backend URL is invalid.
func (c *Config) ValidateBackends() error {
	schemeSet := make(map[string]bool)
	for _, s := range c.AllowedBackendSchemes {
		schemeSet[strings.ToLower(s)] = true
	}
	if len(schemeSet) == 0 {
		schemeSet["http"] = true
		schemeSet["https"] = true
	}

	for i, b := range c.Backends {
		parsed, err := url.Parse(b.URL)
		if err != nil {
			return fmt.Errorf("backend %d (%s): invalid URL: %w", i, b.Name, err)
		}
		scheme := strings.ToLower(parsed.Scheme)
		if !schemeSet[scheme] {
			return fmt.Errorf("backend %d (%s): scheme %q not allowed (allowed: %v)", i, b.Name, scheme, c.AllowedBackendSchemes)
		}
		if !c.AllowPrivateBackends {
			host := parsed.Hostname()
			if isPrivateIP(host) || isLocalhost(host) {
				return fmt.Errorf("backend %d (%s): host %q is private/localhost and AllowPrivateBackends is false", i, b.Name, host)
			}
		}
	}
	return nil
}

// isPrivateIP checks if a hostname resolves to a private IP (RFC1918, RFC4193, etc.)
func isPrivateIP(host string) bool {
	if ip := net.ParseIP(host); ip != nil {
		return isDisallowedIP(ip)
	}
	ips, err := net.LookupIP(host)
	if err != nil {
		// If we can't resolve, assume it might be private (fail closed)
		return true
	}
	for _, ip := range ips {
		if isDisallowedIP(ip) {
			return true
		}
	}
	return false
}

func isDisallowedIP(ip net.IP) bool {
	if ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || ip.IsUnspecified() {
		return true
	}
	// Check for RFC 6598 (Carrier-Grade NAT) 100.64.0.0/10
	if ip4 := ip.To4(); ip4 != nil {
		if ip4[0] == 100 && ip4[1] >= 64 && ip4[1] <= 127 {
			return true
		}
	}
	return false
}

// isLocalhost checks if hostname is localhost or equivalent.
func isLocalhost(host string) bool {
	lower := strings.ToLower(host)
	return lower == "localhost" || lower == "localhost.localdomain" || lower == "::1" || lower == "127.0.0.1"
}
