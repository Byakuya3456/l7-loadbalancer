package routing

import (
	"container/list"
	"crypto/sha256"
	"encoding/binary"
	"net"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
)

type affinityEntry struct {
	key       string
	backendID string
	expiry    time.Time
}

// SessionAffinity provides bounded, TTL-expiring session persistence via Client IP
// or HTTP Cookie, using Rendezvous (HRW) consistent hashing and automatic invalidation
// when a target backend becomes ineligible.
type SessionAffinity struct {
	cfg config.SessionConfig

	mu      sync.Mutex
	entries map[string]*list.Element
	lru     *list.List
}

// NewSessionAffinity constructs a bounded SessionAffinity store.
func NewSessionAffinity(cfg config.SessionConfig) *SessionAffinity {
	if cfg.CookieName == "" {
		cfg.CookieName = "l7lb_affinity"
	}
	if cfg.TTL <= 0 {
		cfg.TTL = 30 * time.Minute
	}
	if cfg.MaxEntries <= 0 {
		cfg.MaxEntries = 10000
	}
	return &SessionAffinity{
		cfg:     cfg,
		entries: make(map[string]*list.Element),
		lru:     list.New(),
	}
}

// Enabled reports whether session affinity is active.
func (s *SessionAffinity) Enabled() bool {
	return s != nil && (s.cfg.Strategy == "client_ip" || s.cfg.Strategy == "cookie")
}

// Lookup returns an eligible pinned backend for the request, or nil if none/invalidated.
func (s *SessionAffinity) Lookup(rctx RouteContext, snap *backend.BackendSnapshot) (*backend.Backend, string) {
	if !s.Enabled() || snap == nil || rctx.Request == nil {
		return nil, ""
	}
	key := s.extractKey(rctx)
	if key == "" {
		return nil, ""
	}

	// Check bounded session table first.
	if backendID, ok := s.get(key); ok {
		b := snap.GetByID(backendID)
		if b != nil && b.IsEligible() {
			return b, key
		}
		// Automatically invalidate unavailable backend.
		s.delete(key)
	}

	// For cookie strategy, the cookie value may encode the backend ID directly across restarts.
	if s.cfg.Strategy == "cookie" {
		if c, err := rctx.Request.Cookie(s.cfg.CookieName); err == nil && c.Value != "" {
			if b := snap.GetByID(c.Value); b != nil && b.IsEligible() {
				s.put(key, b.ID)
				return b, key
			}
		}
	}

	return nil, key
}

// Bind records the chosen backend for the session key and returns an optional Set-Cookie.
func (s *SessionAffinity) Bind(rctx RouteContext, key string, b *backend.Backend) *http.Cookie {
	if !s.Enabled() || b == nil || !b.IsEligible() || b.Name == "quarantine" {
		return nil
	}
	if key == "" {
		key = s.extractKey(rctx)
	}
	if key != "" {
		s.put(key, b.ID)
	}
	if s.cfg.Strategy == "cookie" {
		return &http.Cookie{
			Name:     s.cfg.CookieName,
			Value:    b.ID,
			Path:     "/",
			MaxAge:   int(s.cfg.TTL.Seconds()),
			HttpOnly: true,
			SameSite: http.SameSiteLaxMode,
		}
	}
	return nil
}

// SelectConsistent picks an eligible backend deterministically for key using HRW hashing.
func SelectConsistent(key string, eligible []*backend.Backend) *backend.Backend {
	if len(eligible) == 0 || key == "" {
		return nil
	}
	var best *backend.Backend
	var bestScore uint64
	for _, b := range eligible {
		if b.Name == "quarantine" {
			continue
		}
		h := hrwHash(key, b.ID)
		if best == nil || h > bestScore {
			best = b
			bestScore = h
		}
	}
	return best
}

func hrwHash(key, backendID string) uint64 {
	sum := sha256.Sum256([]byte(key + "|" + backendID))
	return binary.BigEndian.Uint64(sum[:8])
}

func (s *SessionAffinity) extractKey(rctx RouteContext) string {
	switch s.cfg.Strategy {
	case "client_ip":
		if rctx.ClientIP != "" {
			return "ip:" + rctx.ClientIP
		}
		if rctx.Request != nil {
			host, _, err := net.SplitHostPort(rctx.Request.RemoteAddr)
			if err == nil && host != "" {
				return "ip:" + host
			}
			return "ip:" + strings.TrimSpace(rctx.Request.RemoteAddr)
		}
	case "cookie":
		if rctx.Request != nil {
			if c, err := rctx.Request.Cookie(s.cfg.CookieName); err == nil && c.Value != "" {
				return "cookie:" + c.Value
			}
		}
	}
	return ""
}

func (s *SessionAffinity) get(key string) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	elem, ok := s.entries[key]
	if !ok {
		return "", false
	}
	ent := elem.Value.(*affinityEntry)
	if time.Now().After(ent.expiry) {
		s.lru.Remove(elem)
		delete(s.entries, key)
		return "", false
	}
	s.lru.MoveToFront(elem)
	return ent.backendID, true
}

func (s *SessionAffinity) put(key, backendID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if elem, ok := s.entries[key]; ok {
		ent := elem.Value.(*affinityEntry)
		ent.backendID = backendID
		ent.expiry = time.Now().Add(s.cfg.TTL)
		s.lru.MoveToFront(elem)
		return
	}
	if s.lru.Len() >= s.cfg.MaxEntries {
		oldest := s.lru.Back()
		if oldest != nil {
			s.lru.Remove(oldest)
			delete(s.entries, oldest.Value.(*affinityEntry).key)
		}
	}
	ent := &affinityEntry{
		key:       key,
		backendID: backendID,
		expiry:    time.Now().Add(s.cfg.TTL),
	}
	elem := s.lru.PushFront(ent)
	s.entries[key] = elem
}

func (s *SessionAffinity) delete(key string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if elem, ok := s.entries[key]; ok {
		s.lru.Remove(elem)
		delete(s.entries, key)
	}
}
