package security

import (
	"fmt"
	"net/http"
	"net/netip"
	"strings"

	"github.com/l7-loadbalancer/config"
)

type compiledRoutePolicy struct {
	prefix         string
	allowedMethods map[string]bool
	allowCIDRs     []netip.Prefix
	denyCIDRs      []netip.Prefix
	maxBodySize    int64
	deny           bool
}

// Decision represents the deterministic outcome of security policy evaluation.
type Decision struct {
	Allowed      bool
	StatusCode   int
	Reason       string
	ClientIP     string
	FromTrusted  bool
	MaxBodyBytes int64
}

// Engine evaluates deterministic IP filtering, rate limiting, per-route access policies,
// and header sanitization prior to any AI inference or proxying.
type Engine struct {
	ipFilter    *IPFilter
	rateLimiter *RateLimiter
	routes      []compiledRoutePolicy
}

// NewEngine compiles a SecurityConfig into an executable deterministic security Engine.
func NewEngine(cfg config.SecurityConfig) (*Engine, error) {
	ipf, err := NewIPFilter(cfg.AllowCIDRs, cfg.DenyCIDRs, cfg.TrustedProxies)
	if err != nil {
		return nil, err
	}
	rl := NewRateLimiter(cfg.RateLimit.Enabled, cfg.RateLimit.RatePerSec, cfg.RateLimit.Burst, cfg.RateLimit.MaxClients)

	routes := make([]compiledRoutePolicy, 0, len(cfg.RoutePolicies))
	for i, rp := range cfg.RoutePolicies {
		allow, err := parsePrefixes(rp.AllowCIDRs)
		if err != nil {
			return nil, fmt.Errorf("route_policies[%d] (%s): %w", i, rp.PathPrefix, err)
		}
		deny, err := parsePrefixes(rp.DenyCIDRs)
		if err != nil {
			return nil, fmt.Errorf("route_policies[%d] (%s): %w", i, rp.PathPrefix, err)
		}
		var methods map[string]bool
		if len(rp.AllowedMethods) > 0 {
			methods = make(map[string]bool, len(rp.AllowedMethods))
			for _, m := range rp.AllowedMethods {
				methods[strings.ToUpper(strings.TrimSpace(m))] = true
			}
		}
		routes = append(routes, compiledRoutePolicy{
			prefix:         rp.PathPrefix,
			allowedMethods: methods,
			allowCIDRs:     allow,
			denyCIDRs:      deny,
			maxBodySize:    rp.MaxBodySize,
			deny:           rp.Deny,
		})
	}

	return &Engine{
		ipFilter:    ipf,
		rateLimiter: rl,
		routes:      routes,
	}, nil
}

// Evaluate inspects the request deterministically. AI routing can never override a denial.
func (e *Engine) Evaluate(r *http.Request) Decision {
	if e == nil {
		return Decision{Allowed: true}
	}

	clientAddr, trusted := e.ipFilter.ResolveClientIP(r)
	clientIPStr := ""
	if clientAddr.IsValid() {
		clientIPStr = clientAddr.String()
	}

	if ok, reason := e.ipFilter.IsAllowed(clientAddr); !ok {
		return Decision{
			Allowed:     false,
			StatusCode:  http.StatusForbidden,
			Reason:      reason,
			ClientIP:    clientIPStr,
			FromTrusted: trusted,
		}
	}

	if !e.rateLimiter.Allow(clientIPStr) {
		return Decision{
			Allowed:     false,
			StatusCode:  http.StatusTooManyRequests,
			Reason:      "rate_limit_exceeded",
			ClientIP:    clientIPStr,
			FromTrusted: trusted,
		}
	}

	var maxBody int64
	for _, rp := range e.routes {
		if rp.prefix != "" && !strings.HasPrefix(r.URL.Path, rp.prefix) {
			continue
		}
		if rp.deny {
			return Decision{
				Allowed:     false,
				StatusCode:  http.StatusForbidden,
				Reason:      "route_policy_denied",
				ClientIP:    clientIPStr,
				FromTrusted: trusted,
			}
		}
		if len(rp.allowedMethods) > 0 && !rp.allowedMethods[strings.ToUpper(r.Method)] {
			return Decision{
				Allowed:     false,
				StatusCode:  http.StatusMethodNotAllowed,
				Reason:      "route_method_not_allowed",
				ClientIP:    clientIPStr,
				FromTrusted: trusted,
			}
		}
		if containsAddr(rp.denyCIDRs, clientAddr) {
			return Decision{
				Allowed:     false,
				StatusCode:  http.StatusForbidden,
				Reason:      "route_ip_denylisted",
				ClientIP:    clientIPStr,
				FromTrusted: trusted,
			}
		}
		if len(rp.allowCIDRs) > 0 && !containsAddr(rp.allowCIDRs, clientAddr) {
			return Decision{
				Allowed:     false,
				StatusCode:  http.StatusForbidden,
				Reason:      "route_ip_not_allowlisted",
				ClientIP:    clientIPStr,
				FromTrusted: trusted,
			}
		}
		if rp.maxBodySize > 0 {
			maxBody = rp.maxBodySize
		}
		break
	}

	return Decision{
		Allowed:      true,
		ClientIP:     clientIPStr,
		FromTrusted:  trusted,
		MaxBodyBytes: maxBody,
	}
}

// SanitizeHeaders strips untrusted forwarded headers and hop-by-hop smuggling vectors,
// and stamps X-Forwarded-For / X-Real-IP with the verified client IP.
func SanitizeHeaders(r *http.Request, dec Decision) {
	if r == nil {
		return
	}
	if !dec.FromTrusted {
		r.Header.Del("X-Forwarded-For")
		r.Header.Del("X-Real-IP")
		r.Header.Del("Forwarded")
	}
	if dec.ClientIP != "" {
		r.Header.Set("X-Real-IP", dec.ClientIP)
	}
	r.Header.Del("Proxy-Connection")
}

// ApplySecurityResponseHeaders adds defensive security headers to responses.
func ApplySecurityResponseHeaders(w http.ResponseWriter) {
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("X-Frame-Options", "DENY")
}
