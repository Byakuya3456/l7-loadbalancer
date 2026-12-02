// Package proxy implements the HTTP reverse proxy handler with AI-assisted
// routing and automatic Round-Robin fallback.
package proxy

import (
	"bufio"
	"context"
	"fmt"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
	"github.com/l7-loadbalancer/inference"
)

// ────────────────────────────────────────────────
// Shadow Mode Logger (Continuous Feedback Loop)
// ────────────────────────────────────────────────
//
// Shadow mode logs low-confidence AI routing decisions for ML team analysis.
// It is DISABLED by default and must be explicitly enabled via config.
// Features are sanitized to prevent PII leakage (no raw paths, headers, IPs).
// Log rotation is handled via size/age/backup limits.

type shadowRequest struct {
	Features  []float32 // Sanitized feature vector (no PII)
	TopProb   float64
	Timestamp time.Time
}

var (
	shadowQueue = make(chan shadowRequest, 1000)
	shadowLog   *os.File
	shadowOnce  sync.Once
)

// initShadowMode initializes the shadow mode logger if enabled in config.
// Call this from NewRouter after config is available.
func initShadowMode(cfg *config.Config) {
	if !cfg.ShadowModeEnabled {
		return
	}
	shadowOnce.Do(func() {
		// Use lumberjack-style rotation via manual file management
		// For simplicity, we'll use a basic rotating writer
		f, err := os.OpenFile(cfg.ShadowModeLogPath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
		if err != nil {
			log.Printf("[shadow] WARN: could not open shadow log: %v", err)
			return
		}
		shadowLog = f

		go func() {
			for req := range shadowQueue {
				if shadowLog == nil {
					continue
				}
				// Write sanitized feature vector
				strFeatures := make([]string, len(req.Features))
				for i, v := range req.Features {
					strFeatures[i] = fmt.Sprintf("%.4f", v)
				}
				line := fmt.Sprintf(`{"ts":"%s","prob":%.4f,"features":[%s]}`+"\n",
					req.Timestamp.Format(time.RFC3339),
					req.TopProb,
					strings.Join(strFeatures, ","),
				)
				if _, err := shadowLog.WriteString(line); err != nil {
					log.Printf("[shadow] WARN: write failed: %v", err)
				}
				// Simple rotation check (size-based)
				if fi, err := shadowLog.Stat(); err == nil {
					if fi.Size() > int64(cfg.ShadowModeMaxSize)*1024*1024 {
						rotateShadowLog(cfg)
					}
				}
			}
		}()
	})
}

func rotateShadowLog(cfg *config.Config) {
	if shadowLog == nil {
		return
	}
	shadowLog.Close()
	// Rotate: rename current to .1, .1 to .2, etc.
	for i := cfg.ShadowModeMaxBackups - 1; i >= 1; i-- {
		old := fmt.Sprintf("%s.%d", cfg.ShadowModeLogPath, i)
		new := fmt.Sprintf("%s.%d", cfg.ShadowModeLogPath, i+1)
		os.Rename(old, new)
	}
	os.Rename(cfg.ShadowModeLogPath, cfg.ShadowModeLogPath+".1")
	f, err := os.OpenFile(cfg.ShadowModeLogPath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		log.Printf("[shadow] WARN: could not reopen log after rotation: %v", err)
		return
	}
	shadowLog = f
}

// sanitizeFeatures creates a copy of features with sensitive data zeroed.
// Features that may contain PII: IP hash (idx 4), User-Agent hash (idx 5), path segments (idx 7+).
func sanitizeFeatures(features []float32) []float32 {
	sanitized := make([]float32, len(features))
	copy(sanitized, features)
	// Zero out potentially sensitive features
	// idx 4: IP subnet hash
	// idx 5: User-Agent hash
	// idx 7+: Path/query segments (may contain IDs, paths)
	if len(sanitized) > 4 {
		sanitized[4] = 0 // IP hash
	}
	if len(sanitized) > 5 {
		sanitized[5] = 0 // UA hash
	}
	// Zero path segments (indices 7 to MaxTokenLen-1)
	for i := 7; i < len(sanitized); i++ {
		sanitized[i] = 0
	}
	return sanitized
}

// ────────────────────────────────────────────────
// Metrics (lock-free atomic counters)
// ────────────────────────────────────────────────

// RouterMetrics tracks routing statistics for observability.
type RouterMetrics struct {
	TotalRequests     atomic.Uint64
	AIRouted          atomic.Uint64
	FallbackRouted    atomic.Uint64
	InferenceErrors   atomic.Uint64
	InferenceTimeouts atomic.Uint64
	LowConfidence     atomic.Uint64
	SecurityBlocks    atomic.Uint64 // New: AI WAF Blocks
}

// Snapshot returns a point-in-time copy of the metrics.
func (m *RouterMetrics) Snapshot() map[string]uint64 {
	return map[string]uint64{
		"total_requests":     m.TotalRequests.Load(),
		"ai_routed":          m.AIRouted.Load(),
		"fallback_routed":    m.FallbackRouted.Load(),
		"inference_errors":   m.InferenceErrors.Load(),
		"inference_timeouts": m.InferenceTimeouts.Load(),
		"low_confidence":     m.LowConfidence.Load(),
		"security_blocks":    m.SecurityBlocks.Load(),
	}
}

// ────────────────────────────────────────────────
// Router
// ────────────────────────────────────────────────

// Router is the core HTTP handler that selects backends via AI inference
// with automatic fallback to Round-Robin, backed by a unified Backend Registry.
type Router struct {
	engine    *inference.LayaEngine
	cfg       *config.Config
	registry  *backend.Registry
	breakers  *backend.CircuitBreakerManager
	health    *backend.HealthMonitor
	proxyPool sync.Map // map[string]*BackendProxy keyed by backend ID
	rrCounter atomic.Uint64
	Metrics   RouterMetrics
}

// BackendProxy pairs a backend identity with a pre-configured reverse proxy.
type BackendProxy struct {
	ID     string
	Name   string
	RawURL string
	URL    *url.URL
	Proxy  *httputil.ReverseProxy
}

// NewRouter initializes the router, creating a Registry seeded from cfg.Backends.
func NewRouter(cfg *config.Config, engine *inference.LayaEngine) (*Router, error) {
	if len(cfg.Backends) == 0 {
		return nil, fmt.Errorf("no backends configured")
	}
	reg := backend.NewRegistry()
	for _, b := range cfg.Backends {
		if _, err := reg.Register(backend.BackendSpec{
			Name:        b.Name,
			URL:         b.URL,
			Description: b.Description,
			Source:      backend.SourceConfig,
			Weight:      b.Weight,
			Region:      b.Region,
			Zone:        b.Zone,
		}); err != nil {
			return nil, fmt.Errorf("invalid backend URL %q: %w", b.URL, err)
		}
	}
	return NewRouterWithRegistry(cfg, engine, reg)
}

// NewRouterWithRegistry initializes a Router backed by an existing Registry.
func NewRouterWithRegistry(cfg *config.Config, engine *inference.LayaEngine, reg *backend.Registry) (*Router, error) {
	if reg == nil {
		return nil, fmt.Errorf("registry must not be nil")
	}
	breakers := backend.NewCircuitBreakerManager(cfg.CircuitBreakers, reg)
	health := backend.NewHealthMonitor(cfg.Health, reg, breakers)

	r := &Router{
		engine:   engine,
		cfg:      cfg,
		registry: reg,
		breakers: breakers,
		health:   health,
	}

	snap := reg.Snapshot()
	for _, b := range snap.All {
		if _, err := r.getOrCreateProxy(b); err != nil {
			return nil, err
		}
	}

	// Initialize shadow mode logger if enabled.
	initShadowMode(cfg)

	return r, nil
}

// Registry returns the underlying backend Registry.
func (r *Router) Registry() *backend.Registry {
	return r.registry
}

// Breakers returns the per-backend CircuitBreakerManager.
func (r *Router) Breakers() *backend.CircuitBreakerManager {
	return r.breakers
}

// HealthMonitor returns the active/passive HealthMonitor.
func (r *Router) HealthMonitor() *backend.HealthMonitor {
	return r.health
}

func (r *Router) getOrCreateProxy(b *backend.Backend) (*BackendProxy, error) {
	if v, ok := r.proxyPool.Load(b.ID); ok {
		bp := v.(*BackendProxy)
		if bp.RawURL == b.URL {
			return bp, nil
		}
	}

	parsed := b.ParsedURL
	if parsed == nil {
		var err error
		parsed, err = url.Parse(b.URL)
		if err != nil {
			return nil, fmt.Errorf("invalid backend URL %q: %w", b.URL, err)
		}
	}

	transport := &http.Transport{
		MaxIdleConnsPerHost: r.cfg.MaxIdleConnsPerHost,
		MaxIdleConns:        r.cfg.MaxIdleConnsPerHost * 2,
		IdleConnTimeout:     90 * time.Second,
		DisableCompression:  false,
		ForceAttemptHTTP2:   true,
	}

	rp := httputil.NewSingleHostReverseProxy(parsed)
	rp.Transport = transport
	rp.ErrorHandler = r.proxyErrorHandler

	bp := &BackendProxy{
		ID:     b.ID,
		Name:   b.Name,
		RawURL: b.URL,
		URL:    parsed,
		Proxy:  rp,
	}
	r.proxyPool.Store(b.ID, bp)
	return bp, nil
}

// ServeHTTP is the main request entry point.
func (r *Router) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	r.Metrics.TotalRequests.Add(1)

	// Enforce request body size limit to prevent DoS via large payloads.
	if r.cfg.MaxRequestBodySize > 0 {
		req.Body = http.MaxBytesReader(w, req.Body, r.cfg.MaxRequestBodySize)
	}

	// Admin endpoint authentication (if enabled).
	if r.cfg.AdminAuthEnabled && (req.URL.Path == "/healthz" || req.URL.Path == "/metrics") {
		if !r.checkAdminAuth(req) {
			w.Header().Set("WWW-Authenticate", `Basic realm="Admin"`)
			http.Error(w, "401 Unauthorized", http.StatusUnauthorized)
			return
		}
	}

	// Health-check endpoint.
	if req.URL.Path == "/healthz" {
		r.handleHealthz(w)
		return
	}

	// Metrics endpoint.
	if req.URL.Path == "/metrics" {
		r.handleMetrics(w)
		return
	}

	snap := r.registry.Snapshot()
	selected := r.selectBackend(req, snap)
	if selected == nil {
		http.Error(w, "Service Unavailable: no eligible backends", http.StatusServiceUnavailable)
		return
	}

	// AI Web Application Firewall (WAF) interception
	if selected.Name == "quarantine" {
		r.Metrics.SecurityBlocks.Add(1)
		http.Error(w, "403 Forbidden: Blocked by AI Security Policy", http.StatusForbidden)
		return
	}

	if r.breakers != nil && !r.breakers.AllowRequest(selected.ID) {
		selected = r.firstAllowedFallback(snap, selected.ID)
		if selected == nil {
			http.Error(w, "Service Unavailable: circuit open", http.StatusServiceUnavailable)
			return
		}
		if selected.Name == "quarantine" {
			r.Metrics.SecurityBlocks.Add(1)
			http.Error(w, "403 Forbidden: Blocked by AI Security Policy", http.StatusForbidden)
			return
		}
	}

	bp, err := r.getOrCreateProxy(selected)
	if err != nil {
		if r.health != nil {
			r.health.RecordOutcome(selected.ID, 0, 0, err)
		}
		r.proxyErrorHandler(w, req, err)
		return
	}

	if selected.Counters != nil {
		selected.Counters.ActiveConnections.Add(1)
		selected.Counters.TotalRequests.Add(1)
		defer selected.Counters.ActiveConnections.Add(-1)
	}

	rec := &statusRecorder{ResponseWriter: w, statusCode: http.StatusOK}
	start := time.Now()
	bp.Proxy.ServeHTTP(rec, req)
	elapsed := time.Since(start)

	if r.health != nil {
		r.health.RecordOutcome(selected.ID, rec.statusCode, elapsed, rec.proxyErr)
	}
}

func (r *Router) firstAllowedFallback(snap *backend.BackendSnapshot, excludeID string) *backend.Backend {
	for _, b := range snap.Eligible {
		if b.ID == excludeID {
			continue
		}
		if r.breakers == nil || r.breakers.AllowRequest(b.ID) {
			return b
		}
	}
	return nil
}

// selectBackend uses AI inference over <= 15 ranked candidates when enabled and
// confident; otherwise falls back to Round-Robin over eligible backends.
func (r *Router) selectBackend(req *http.Request, snap *backend.BackendSnapshot) *backend.Backend {
	if r.cfg.EnableAIRouting && r.engine != nil {
		if b := r.aiRoute(req, snap); b != nil {
			return b
		}
	}
	return r.roundRobin(snap)
}

// aiRoute selects up to 15 eligible candidates, runs inference, applies calibrated softmax,
// and checks the confidence threshold.
func (r *Router) aiRoute(req *http.Request, snap *backend.BackendSnapshot) *backend.Backend {
	candidates, _ := backend.SelectCandidates(snap, backend.DefaultMaxONNXCandidates)
	if len(candidates) == 0 {
		return nil
	}

	schemas := make([]inference.CandidateSchema, len(candidates))
	for i, c := range candidates {
		schemas[i] = c.Schema
	}

	logits, err := r.engine.InferCandidates(req.Context(), req, schemas)
	if err != nil {
		if context.DeadlineExceeded.Error() == err.Error() || isTimeout(err) {
			r.Metrics.InferenceTimeouts.Add(1)
		} else {
			r.Metrics.InferenceErrors.Add(1)
		}
		r.Metrics.FallbackRouted.Add(1)
		return nil // caller uses Round-Robin
	}

	_, topIdx, topProb := inference.CalibratedSoftmax(logits, r.cfg.Temperature)

	if topProb < r.cfg.ConfidenceThreshold {
		r.Metrics.LowConfidence.Add(1)
		r.Metrics.FallbackRouted.Add(1)

		// Continuous Feedback Loop: Log to Shadow Mode asynchronously (if enabled)
		if r.cfg.ShadowModeEnabled {
			featuresPtr := inference.EncodeRequest(req)
			shadowFeatures := sanitizeFeatures(*featuresPtr)
			inference.PutFeatureVector(featuresPtr)

			select {
			case shadowQueue <- shadowRequest{
				Features:  shadowFeatures,
				TopProb:   topProb,
				Timestamp: time.Now(),
			}:
			default:
				// Queue is full, drop the log so we don't block the proxy
			}
		}

		return nil
	}

	if topIdx < 0 || topIdx >= len(candidates) {
		r.Metrics.InferenceErrors.Add(1)
		r.Metrics.FallbackRouted.Add(1)
		return nil
	}

	chosen := candidates[topIdx].Backend
	if !chosen.IsEligible() {
		r.Metrics.FallbackRouted.Add(1)
		return nil
	}

	r.Metrics.AIRouted.Add(1)
	return chosen
}

// roundRobin performs a simple atomic counter-based round-robin selection over eligible backends.
func (r *Router) roundRobin(snap *backend.BackendSnapshot) *backend.Backend {
	eligible := snap.Eligible
	if len(eligible) == 0 {
		return nil
	}
	idx := r.rrCounter.Add(1) - 1
	r.Metrics.FallbackRouted.Add(1)
	return eligible[idx%uint64(len(eligible))]
}

// isTimeout checks if an error contains timeout-related messages.
func isTimeout(err error) bool {
	if err == nil {
		return false
	}
	s := err.Error()
	return contains(s, "timeout") || contains(s, "deadline")
}

func contains(s, substr string) bool {
	return len(s) >= len(substr) && searchString(s, substr)
}

func searchString(s, substr string) bool {
	for i := 0; i <= len(s)-len(substr); i++ {
		if s[i:i+len(substr)] == substr {
			return true
		}
	}
	return false
}

// statusRecorder captures upstream HTTP status codes and transport errors
// while preserving Flusher and Hijacker interfaces for streaming/WebSockets.
type statusRecorder struct {
	http.ResponseWriter
	statusCode int
	proxyErr   error
}

func (s *statusRecorder) WriteHeader(code int) {
	s.statusCode = code
	s.ResponseWriter.WriteHeader(code)
}

func (s *statusRecorder) Flush() {
	if f, ok := s.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (s *statusRecorder) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	if h, ok := s.ResponseWriter.(http.Hijacker); ok {
		return h.Hijack()
	}
	return nil, nil, fmt.Errorf("underlying ResponseWriter does not implement http.Hijacker")
}

// proxyErrorHandler handles backend connection failures.
func (r *Router) proxyErrorHandler(w http.ResponseWriter, req *http.Request, err error) {
	log.Printf("[proxy] backend error: %v", err)
	if rec, ok := w.(*statusRecorder); ok {
		rec.proxyErr = err
		rec.statusCode = http.StatusServiceUnavailable
	}
	http.Error(w, "Service Unavailable", http.StatusServiceUnavailable)
}

// ────────────────────────────────────────────────
// Introspection Endpoints
// ────────────────────────────────────────────────

var metricsPool = sync.Pool{
	New: func() interface{} {
		b := make([]byte, 0, 512)
		return &b
	},
}

func (r *Router) handleHealthz(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/plain")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte("ok"))
}

func (r *Router) handleMetrics(w http.ResponseWriter) {
	snap := r.Metrics.Snapshot()
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	fmt.Fprintf(w,
		`{"total_requests":%d,"ai_routed":%d,"fallback_routed":%d,"inference_errors":%d,"inference_timeouts":%d,"low_confidence":%d,"security_blocks":%d}`,
		snap["total_requests"],
		snap["ai_routed"],
		snap["fallback_routed"],
		snap["inference_errors"],
		snap["inference_timeouts"],
		snap["low_confidence"],
		snap["security_blocks"],
	)
}

// checkAdminAuth verifies HTTP Basic Auth credentials for admin endpoints.
func (r *Router) checkAdminAuth(req *http.Request) bool {
	user, pass, ok := req.BasicAuth()
	if !ok {
		return false
	}
	return user == r.cfg.AdminUser && pass == r.cfg.AdminPass
}
