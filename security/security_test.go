package security

import (
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/l7-loadbalancer/config"
)

func TestIPFilter_CIDRAllowDenyAndTrustedXFF(t *testing.T) {
	ipf, err := NewIPFilter(
		[]string{"10.0.0.0/8", "2001:db8::/32"},
		[]string{"10.0.0.99/32"},
		[]string{"192.168.1.0/24"},
	)
	if err != nil {
		t.Fatalf("NewIPFilter: %v", err)
	}

	// Untrusted client spoofing X-Forwarded-For must NOT override RemoteAddr!
	reqSpoof := httptest.NewRequest(http.MethodGet, "/", nil)
	reqSpoof.RemoteAddr = "203.0.113.5:1234"
	reqSpoof.Header.Set("X-Forwarded-For", "10.0.0.5")
	addr, trusted := ipf.ResolveClientIP(reqSpoof)
	if trusted || addr.String() != "203.0.113.5" {
		t.Fatalf("spoofed XFF was trusted! addr=%s trusted=%v", addr, trusted)
	}
	if ok, _ := ipf.IsAllowed(addr); ok {
		t.Fatal("unlisted external IP must be blocked")
	}

	// Trusted proxy forwarding allowed IPv6 client
	reqTrusted := httptest.NewRequest(http.MethodGet, "/", nil)
	reqTrusted.RemoteAddr = "192.168.1.10:443"
	reqTrusted.Header.Set("X-Forwarded-For", "2001:db8::42, 192.168.1.2")
	addr, trusted = ipf.ResolveClientIP(reqTrusted)
	if !trusted || addr.String() != "2001:db8::42" {
		t.Fatalf("trusted XFF failed: addr=%s trusted=%v", addr, trusted)
	}
	if ok, reason := ipf.IsAllowed(addr); !ok {
		t.Fatalf("allowlisted IPv6 denied: %s", reason)
	}

	// Explicitly denylisted IP inside allowlisted CIDR must be denied
	reqDenied := httptest.NewRequest(http.MethodGet, "/", nil)
	reqDenied.RemoteAddr = "192.168.1.10:443"
	reqDenied.Header.Set("X-Forwarded-For", "10.0.0.99")
	addr, _ = ipf.ResolveClientIP(reqDenied)
	if ok, reason := ipf.IsAllowed(addr); ok || reason != "ip_denylisted" {
		t.Fatalf("denylisted IP should be blocked, got ok=%v reason=%s", ok, reason)
	}
}

func TestRateLimiter_BurstAndBoundedClients(t *testing.T) {
	now := time.Now()
	rl := NewRateLimiter(true, 10, 2, 3)
	rl.nowFn = func() time.Time { return now }

	if !rl.Allow("1.1.1.1") || !rl.Allow("1.1.1.1") {
		t.Fatal("first 2 burst requests should pass")
	}
	if rl.Allow("1.1.1.1") {
		t.Fatal("3rd request in same instant should be rate-limited")
	}

	// Advance 200ms -> +2 tokens
	now = now.Add(200 * time.Millisecond)
	if !rl.Allow("1.1.1.1") {
		t.Fatal("expected token refill after 200ms")
	}

	// Bound check: adding 10 distinct clients caps map at MaxClients=3
	for i := 0; i < 10; i++ {
		rl.Allow(string(rune('a' + i)))
	}
	rl.mu.Lock()
	n := len(rl.clients)
	rl.mu.Unlock()
	if n != 3 {
		t.Fatalf("rate limiter clients=%d, want bounded max 3", n)
	}
}

func TestPolicyEngine_PerRouteAndHeaderSanitization(t *testing.T) {
	eng, err := NewEngine(config.SecurityConfig{
		RoutePolicies: []config.RoutePolicy{
			{
				PathPrefix:     "/internal",
				AllowedMethods: []string{"GET"},
				AllowCIDRs:     []string{"10.0.0.0/8"},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	req := httptest.NewRequest(http.MethodPost, "/internal/status", nil)
	req.RemoteAddr = "10.0.0.5:1000"
	dec := eng.Evaluate(req)
	if dec.Allowed || dec.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("expected 405 for POST on GET-only route, got %+v", dec)
	}

	reqOK := httptest.NewRequest(http.MethodGet, "/internal/status", nil)
	reqOK.RemoteAddr = "10.0.0.5:1000"
	reqOK.Header.Set("X-Forwarded-For", "1.2.3.4") // untrusted peer must strip spoofed XFF
	decOK := eng.Evaluate(reqOK)
	if !decOK.Allowed {
		t.Fatalf("expected GET from 10.0.0.5 to be allowed, got %+v", decOK)
	}
	SanitizeHeaders(reqOK, decOK)
	if reqOK.Header.Get("X-Forwarded-For") != "" {
		t.Fatal("expected untrusted X-Forwarded-For to be stripped")
	}
	if reqOK.Header.Get("X-Real-IP") != "10.0.0.5" {
		t.Fatalf("expected X-Real-IP=10.0.0.5, got %q", reqOK.Header.Get("X-Real-IP"))
	}
}
