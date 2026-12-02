package security

import (
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"strings"
)

// IPFilter performs IPv4/IPv6 CIDR allowlisting, denylisting, and trusted-proxy
// X-Forwarded-For client IP extraction.
type IPFilter struct {
	allowlist      []netip.Prefix
	denylist       []netip.Prefix
	trustedProxies []netip.Prefix
}

// NewIPFilter parses IPv4/IPv6 CIDR strings (or bare IPs) into prefixes.
func NewIPFilter(allowCIDRs, denyCIDRs, trustedProxies []string) (*IPFilter, error) {
	allow, err := parsePrefixes(allowCIDRs)
	if err != nil {
		return nil, fmt.Errorf("allow_cidrs: %w", err)
	}
	deny, err := parsePrefixes(denyCIDRs)
	if err != nil {
		return nil, fmt.Errorf("deny_cidrs: %w", err)
	}
	trusted, err := parsePrefixes(trustedProxies)
	if err != nil {
		return nil, fmt.Errorf("trusted_proxies: %w", err)
	}
	return &IPFilter{
		allowlist:      allow,
		denylist:       deny,
		trustedProxies: trusted,
	}, nil
}

func parsePrefixes(cidrs []string) ([]netip.Prefix, error) {
	if len(cidrs) == 0 {
		return nil, nil
	}
	out := make([]netip.Prefix, 0, len(cidrs))
	for _, raw := range cidrs {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			continue
		}
		if strings.Contains(raw, "/") {
			p, err := netip.ParsePrefix(raw)
			if err != nil {
				return nil, fmt.Errorf("invalid CIDR %q: %w", raw, err)
			}
			out = append(out, p)
		} else {
			addr, err := netip.ParseAddr(raw)
			if err != nil {
				return nil, fmt.Errorf("invalid IP %q: %w", raw, err)
			}
			out = append(out, netip.PrefixFrom(addr, addr.BitLen()))
		}
	}
	return out, nil
}

// ResolveClientIP extracts the effective client IP. Forwarded headers (X-Forwarded-For,
// X-Real-IP) are honored ONLY when the direct TCP peer belongs to trustedProxies.
func (f *IPFilter) ResolveClientIP(r *http.Request) (netip.Addr, bool) {
	peerIP, ok := parseAddrFromRemote(r.RemoteAddr)
	if !ok {
		return netip.Addr{}, false
	}
	if f == nil || !containsAddr(f.trustedProxies, peerIP) {
		return peerIP, false
	}

	if xff := r.Header.Get("X-Forwarded-For"); xff != "" {
		parts := strings.Split(xff, ",")
		// Walk right-to-left stripping trusted proxies to find the first untrusted client IP.
		for i := len(parts) - 1; i >= 0; i-- {
			candStr := strings.TrimSpace(parts[i])
			cand, err := netip.ParseAddr(candStr)
			if err != nil {
				continue
			}
			cand = cand.Unmap()
			if !containsAddr(f.trustedProxies, cand) {
				return cand, true
			}
		}
	}

	if xri := strings.TrimSpace(r.Header.Get("X-Real-IP")); xri != "" {
		if cand, err := netip.ParseAddr(xri); err == nil {
			return cand.Unmap(), true
		}
	}

	return peerIP, true
}

// IsAllowed checks clientIP against global denylist and allowlist.
func (f *IPFilter) IsAllowed(clientIP netip.Addr) (bool, string) {
	if f == nil {
		return true, ""
	}
	ip := clientIP.Unmap()
	if containsAddr(f.denylist, ip) {
		return false, "ip_denylisted"
	}
	if len(f.allowlist) > 0 && !containsAddr(f.allowlist, ip) {
		return false, "ip_not_allowlisted"
	}
	return true, ""
}

func containsAddr(prefixes []netip.Prefix, addr netip.Addr) bool {
	if !addr.IsValid() || len(prefixes) == 0 {
		return false
	}
	u := addr.Unmap()
	for _, p := range prefixes {
		if p.Contains(u) {
			return true
		}
	}
	return false
}

func parseAddrFromRemote(remoteAddr string) (netip.Addr, bool) {
	raw := strings.TrimSpace(remoteAddr)
	if raw == "" {
		return netip.Addr{}, false
	}
	host, _, err := net.SplitHostPort(raw)
	if err != nil {
		host = raw
	}
	addr, err := netip.ParseAddr(strings.Trim(host, "[]"))
	if err != nil {
		return netip.Addr{}, false
	}
	return addr.Unmap(), true
}
