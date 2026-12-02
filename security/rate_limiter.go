package security

import (
	"container/list"
	"sync"
	"time"
)

type bucketEntry struct {
	key        string
	tokens     float64
	lastRefill time.Time
}

// RateLimiter implements a bounded per-client token-bucket rate & burst limiter.
type RateLimiter struct {
	enabled    bool
	ratePerSec float64
	burst      float64
	maxClients int

	mu      sync.Mutex
	clients map[string]*list.Element
	lru     *list.List
	nowFn   func() time.Time
}

// NewRateLimiter creates a bounded per-client token bucket limiter.
func NewRateLimiter(enabled bool, ratePerSec float64, burst, maxClients int) *RateLimiter {
	if ratePerSec <= 0 {
		ratePerSec = 100
	}
	if burst <= 0 {
		burst = 200
	}
	if maxClients <= 0 {
		maxClients = 10000
	}
	return &RateLimiter{
		enabled:    enabled,
		ratePerSec: ratePerSec,
		burst:      float64(burst),
		maxClients: maxClients,
		clients:    make(map[string]*list.Element),
		lru:        list.New(),
		nowFn:      time.Now,
	}
}

// Allow consumes one token for key (e.g., client IP) and reports whether the request is allowed.
func (r *RateLimiter) Allow(key string) bool {
	if r == nil || !r.enabled {
		return true
	}
	if key == "" {
		key = "unknown"
	}

	now := r.nowFn()
	r.mu.Lock()
	defer r.mu.Unlock()

	if elem, ok := r.clients[key]; ok {
		ent := elem.Value.(*bucketEntry)
		elapsed := now.Sub(ent.lastRefill).Seconds()
		if elapsed > 0 {
			ent.tokens += elapsed * r.ratePerSec
			if ent.tokens > r.burst {
				ent.tokens = r.burst
			}
			ent.lastRefill = now
		}
		r.lru.MoveToFront(elem)
		if ent.tokens >= 1.0 {
			ent.tokens -= 1.0
			return true
		}
		return false
	}

	if r.lru.Len() >= r.maxClients {
		oldest := r.lru.Back()
		if oldest != nil {
			r.lru.Remove(oldest)
			delete(r.clients, oldest.Value.(*bucketEntry).key)
		}
	}

	ent := &bucketEntry{
		key:        key,
		tokens:     r.burst - 1.0,
		lastRefill: now,
	}
	elem := r.lru.PushFront(ent)
	r.clients[key] = elem
	return true
}
