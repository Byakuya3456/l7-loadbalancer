package backend

import (
	"context"
	"io"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/l7-loadbalancer/config"
)

const maxPassiveSamples = 1024

type passiveSample struct {
	ts        time.Time
	latencyMs float64
	isError   bool
}

type backendHealthState struct {
	activeFails       int
	activeSuccesses   int
	samples           []passiveSample
	lastTelemetrySync time.Time
}

// HealthMonitor executes active HTTP health probes and tracks passive request
// outcomes over a bounded rolling window, updating the Registry and CircuitBreakerManager.
type HealthMonitor struct {
	cfg      config.HealthConfig
	registry *Registry
	breakers *CircuitBreakerManager
	client   *http.Client

	mu     sync.Mutex
	states map[string]*backendHealthState

	cancel context.CancelFunc
	wg     sync.WaitGroup
}

// NewHealthMonitor constructs a HealthMonitor.
func NewHealthMonitor(cfg config.HealthConfig, reg *Registry, breakers *CircuitBreakerManager) *HealthMonitor {
	if cfg.Interval <= 0 {
		cfg.Interval = 5 * time.Second
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = 2 * time.Second
	}
	if cfg.Path == "" {
		cfg.Path = "/healthz"
	}
	if cfg.FailureThreshold <= 0 {
		cfg.FailureThreshold = 3
	}
	if cfg.RecoveryThreshold <= 0 {
		cfg.RecoveryThreshold = 2
	}
	if cfg.PassiveWindow <= 0 {
		cfg.PassiveWindow = 30 * time.Second
	}
	if cfg.PassiveErrorThreshold <= 0 {
		cfg.PassiveErrorThreshold = 0.5
	}
	if cfg.PassiveMinSamples <= 0 {
		cfg.PassiveMinSamples = 10
	}
	if cfg.ProbeConcurrency <= 0 {
		cfg.ProbeConcurrency = 16
	}

	return &HealthMonitor{
		cfg:      cfg,
		registry: reg,
		breakers: breakers,
		client: &http.Client{
			Timeout: cfg.Timeout,
		},
		states: make(map[string]*backendHealthState),
	}
}

// Start launches the background health probe & circuit-breaker recovery loop.
func (h *HealthMonitor) Start(ctx context.Context) {
	if !h.cfg.ActiveEnabled && h.breakers == nil {
		return
	}
	runCtx, cancel := context.WithCancel(ctx)
	h.cancel = cancel

	h.wg.Add(1)
	go func() {
		defer h.wg.Done()
		ticker := time.NewTicker(h.cfg.Interval)
		defer ticker.Stop()

		for {
			select {
			case <-runCtx.Done():
				return
			case <-ticker.C:
				if h.breakers != nil {
					h.breakers.CheckTimeouts()
				}
				if h.cfg.ActiveEnabled {
					h.ProbeOnce(runCtx)
				}
			}
		}
	}()
}

// Stop cancels background health probing and waits for clean exit.
func (h *HealthMonitor) Stop() {
	if h.cancel != nil {
		h.cancel()
	}
	h.wg.Wait()
}

// ProbeOnce runs one active health check pass across all eligible/checking/unhealthy
// non-quarantine backends using a bounded worker pool.
func (h *HealthMonitor) ProbeOnce(ctx context.Context) {
	snap := h.registry.Snapshot()
	if snap == nil || len(snap.All) == 0 {
		return
	}

	jobs := make(chan *Backend, len(snap.All))
	for _, b := range snap.All {
		if b.Name == "quarantine" || b.AdminState == AdminDisabled || b.LifecycleState == StateRemoved {
			continue
		}
		jobs <- b
	}
	close(jobs)

	workers := h.cfg.ProbeConcurrency
	if len(snap.All) < workers {
		workers = len(snap.All)
	}
	if workers < 1 {
		workers = 1
	}

	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for b := range jobs {
				if ctx.Err() != nil {
					return
				}
				h.probeBackend(ctx, b)
			}
		}()
	}
	wg.Wait()
}

func (h *HealthMonitor) probeBackend(ctx context.Context, b *Backend) {
	path := b.Spec.HealthPath
	if path == "" {
		path = h.cfg.Path
	}
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	target := strings.TrimRight(b.URL, "/") + path

	reqCtx, cancel := context.WithTimeout(ctx, h.cfg.Timeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, target, nil)
	if err != nil {
		h.recordActiveFailure(b.ID)
		return
	}

	resp, err := h.client.Do(req)
	if err != nil {
		h.recordActiveFailure(b.ID)
		return
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	_ = resp.Body.Close()

	if resp.StatusCode >= 200 && resp.StatusCode < 400 {
		h.recordActiveSuccess(b.ID)
	} else {
		h.recordActiveFailure(b.ID)
	}
}

func (h *HealthMonitor) getOrCreateStateLocked(id string) *backendHealthState {
	st, ok := h.states[id]
	if !ok {
		st = &backendHealthState{}
		h.states[id] = st
	}
	return st
}

func (h *HealthMonitor) recordActiveSuccess(id string) {
	h.mu.Lock()
	st := h.getOrCreateStateLocked(id)
	st.activeFails = 0
	st.activeSuccesses++
	recovered := st.activeSuccesses >= h.cfg.RecoveryThreshold
	h.mu.Unlock()

	if recovered {
		_ = h.registry.SetHealth(id, HealthHealthy, StateHealthy)
	} else {
		_ = h.registry.SetHealth(id, HealthDegraded, StateRecovering)
	}
	if h.breakers != nil {
		h.breakers.RecordSuccess(id)
	}
}

func (h *HealthMonitor) recordActiveFailure(id string) {
	h.mu.Lock()
	st := h.getOrCreateStateLocked(id)
	st.activeSuccesses = 0
	st.activeFails++
	unhealthy := st.activeFails >= h.cfg.FailureThreshold
	h.mu.Unlock()

	if unhealthy {
		_ = h.registry.SetHealth(id, HealthUnhealthy, StateUnhealthy)
	} else {
		_ = h.registry.SetHealth(id, HealthDegraded, StateDegraded)
	}
	if h.breakers != nil {
		h.breakers.RecordFailure(id)
	}
}

// RecordOutcome records a passive request observation (status code, latency, transport error).
func (h *HealthMonitor) RecordOutcome(id string, statusCode int, latency time.Duration, reqErr error) {
	isFailure := reqErr != nil || statusCode >= 500 || statusCode == 0

	if h.breakers != nil {
		if isFailure {
			h.breakers.RecordFailure(id)
		} else {
			h.breakers.RecordSuccess(id)
		}
	}

	if !h.cfg.PassiveEnabled {
		return
	}

	now := time.Now()
	cutoff := now.Add(-h.cfg.PassiveWindow)
	latMs := float64(latency.Microseconds()) / 1000.0

	h.mu.Lock()
	st := h.getOrCreateStateLocked(id)
	st.samples = append(st.samples, passiveSample{
		ts:        now,
		latencyMs: latMs,
		isError:   isFailure,
	})
	// Prune samples outside rolling window and bound slice size.
	pruneIdx := 0
	for pruneIdx < len(st.samples) && st.samples[pruneIdx].ts.Before(cutoff) {
		pruneIdx++
	}
	if pruneIdx > 0 {
		st.samples = append(st.samples[:0], st.samples[pruneIdx:]...)
	}
	if len(st.samples) > maxPassiveSamples {
		st.samples = append(st.samples[:0], st.samples[len(st.samples)-maxPassiveSamples:]...)
	}

	n := len(st.samples)
	var errCount int
	var sumLat float64
	latencies := make([]float64, n)
	for i, s := range st.samples {
		if s.isError {
			errCount++
		}
		sumLat += s.latencyMs
		latencies[i] = s.latencyMs
	}
	shouldSyncTelemetry := now.Sub(st.lastTelemetrySync) >= 250*time.Millisecond
	if shouldSyncTelemetry {
		st.lastTelemetrySync = now
	}
	h.mu.Unlock()

	errRate := float64(errCount) / float64(n)
	avgLat := sumLat / float64(n)
	p95Lat := avgLat
	if n >= 5 {
		sort.Float64s(latencies)
		idx := int(float64(n-1) * 0.95)
		p95Lat = latencies[idx]
	}

	var targetHealth *HealthStatus
	var targetLifecycle LifecycleState
	if n >= h.cfg.PassiveMinSamples {
		if errRate >= h.cfg.PassiveErrorThreshold {
			hs := HealthUnhealthy
			targetHealth = &hs
			targetLifecycle = StateUnhealthy
		} else if h.cfg.PassiveLatencyDegraded > 0 && avgLat > float64(h.cfg.PassiveLatencyDegraded.Milliseconds()) {
			hs := HealthDegraded
			targetHealth = &hs
			targetLifecycle = StateDegraded
		}
	}

	if targetHealth != nil {
		_ = h.registry.SetHealth(id, *targetHealth, targetLifecycle)
		shouldSyncTelemetry = true
	}

	if shouldSyncTelemetry {
		if b, ok := h.registry.Get(id); ok {
			t := b.Telemetry
			t.AvgLatencyMs = avgLat
			t.P95LatencyMs = p95Lat
			t.ErrorRate = errRate
			t.SampleCount = uint64(n)
			_ = h.registry.UpdateTelemetry(id, t)
		}
	}
}
