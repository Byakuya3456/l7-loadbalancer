// L7 Load Balancer — main entry point.
//
// Initializes the ONNX inference engine, configures the proxy router,
// starts the HTTP server, and handles graceful shutdown on SIGINT/SIGTERM.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/l7-loadbalancer/api"
	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/config"
	"github.com/l7-loadbalancer/discovery"
	dnsdisc "github.com/l7-loadbalancer/discovery/dns"
	dockerdisc "github.com/l7-loadbalancer/discovery/docker"
	k8sdisc "github.com/l7-loadbalancer/discovery/kubernetes"
	staticdisc "github.com/l7-loadbalancer/discovery/static"
	"github.com/l7-loadbalancer/inference"
	"github.com/l7-loadbalancer/intelligence"
	"github.com/l7-loadbalancer/proxy"
)

func main() {
	// ── CLI flags ─────────────────────────────────
	defaults := config.DefaultConfig()
	configPath := flag.String("config", "", "Path to unified YAML configuration file")
	listenAddr := flag.String("listen", defaults.ListenAddr, "Proxy listen address")
	modelPath := flag.String("model", defaults.ModelPath, "Path to ONNX model")
	tokenizerPath := flag.String("tokenizer", defaults.TokenizerPath, "Path to Laya tokenizer.json")
	ortLib := flag.String("ort-lib", defaults.ONNXLibPath, "Path to ONNX Runtime shared library")
	workers := flag.Int("workers", defaults.InferenceWorkers, "Inference worker pool size")
	timeout := flag.Duration("timeout", defaults.InferenceTimeout, "Inference timeout per request")
	confidence := flag.Float64("confidence", defaults.ConfidenceThreshold, "Minimum AI confidence threshold")
	temperature := flag.Float64("temperature", defaults.Temperature, "Softmax temperature scaling")
	enableAI := flag.Bool("ai", defaults.EnableAIRouting, "Enable AI-based routing (false = pure Round-Robin)")
	debugAI := flag.Bool("debug-ai", defaults.DebugInference, "Enable verbose AI inference debug logging")
	maxBodySize := flag.Int64("max-body-size", defaults.MaxRequestBodySize, "Maximum request body size in bytes")
	adminUser := flag.String("admin-user", "", "Admin username for /healthz and /metrics (enables basic auth)")
	adminPass := flag.String("admin-pass", "", "Admin password for /healthz and /metrics")
	adminListen := flag.String("admin-listen", defaults.Admin.ListenAddr, "Management API listen address")
	adminToken := flag.String("admin-token", "", "Bearer token for management API (/admin/*)")
	tlsCert := flag.String("tls-cert", "", "TLS certificate file path (enables HTTPS)")
	tlsKey := flag.String("tls-key", "", "TLS private key file path (enables HTTPS)")
	flag.Parse()

	// ── Build config (Defaults -> YAML -> Env -> Explicit CLI Flags) ──
	cfg := config.DefaultConfig()
	if *configPath != "" {
		loaded, err := config.LoadFromYAML(*configPath, cfg)
		if err != nil {
			log.Fatalf("[main] failed to load YAML config: %v", err)
		}
		cfg = loaded
	}

	flag.Visit(func(f *flag.Flag) {
		switch f.Name {
		case "listen":
			cfg.ListenAddr = *listenAddr
		case "model":
			cfg.ModelPath = *modelPath
		case "tokenizer":
			cfg.TokenizerPath = *tokenizerPath
		case "ort-lib":
			cfg.ONNXLibPath = *ortLib
		case "workers":
			cfg.InferenceWorkers = *workers
		case "timeout":
			cfg.InferenceTimeout = *timeout
		case "confidence":
			cfg.ConfidenceThreshold = *confidence
		case "temperature":
			cfg.Temperature = *temperature
		case "ai":
			cfg.EnableAIRouting = *enableAI
		case "debug-ai":
			cfg.DebugInference = *debugAI
		case "max-body-size":
			cfg.MaxRequestBodySize = *maxBodySize
		case "admin-user":
			cfg.AdminUser = *adminUser
		case "admin-pass":
			cfg.AdminPass = *adminPass
		case "admin-listen":
			cfg.Admin.ListenAddr = *adminListen
		case "admin-token":
			cfg.Admin.BearerToken = *adminToken
		case "tls-cert":
			cfg.TLSCertFile = *tlsCert
		case "tls-key":
			cfg.TLSKeyFile = *tlsKey
		}
	})
	if cfg.AdminUser != "" && cfg.AdminPass != "" {
		cfg.AdminAuthEnabled = true
	}

	// Allow backend override via environment (comma-separated).
	if envBackends := os.Getenv("LB_BACKENDS"); envBackends != "" {
		cfg.Backends = parseEnvBackends(envBackends)
	}

	// Validate full configuration and backend URLs (SSRF protection).
	if err := cfg.Validate(); err != nil {
		log.Fatalf("[main] config validation failed: %v", err)
	}

	// ── Initialize unified backend registry ───────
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
			log.Fatalf("[main] failed to register backend %s: %v", b.Name, err)
		}
	}

	// ── Initialize inference engine ───────────────
	candidateBudget := len(cfg.Backends)
	if candidateBudget > backend.DefaultMaxONNXCandidates {
		candidateBudget = backend.DefaultMaxONNXCandidates
	}
	engine, err := inference.NewLayaEngine(cfg, candidateBudget)
	if err != nil {
		log.Fatalf("[main] failed to initialize inference engine: %v", err)
	}

	modeStr := "AI-routed"
	if engine.IsMock() {
		modeStr = "mock-inference (Round-Robin dominant)"
	}
	if !cfg.EnableAIRouting {
		modeStr = "pure Round-Robin"
	}

	// ── Initialize proxy router ───────────────────
	router, err := proxy.NewRouterWithRegistry(cfg, engine, reg)
	if err != nil {
		log.Fatalf("[main] failed to initialize router: %v", err)
	}

	healthCtx, healthCancel := context.WithCancel(context.Background())
	defer healthCancel()
	router.HealthMonitor().Start(healthCtx)

	// ── Initialize optional discovery manager ─────
	discMgr := buildDiscoveryManager(cfg, reg)
	if err := discMgr.Start(healthCtx); err != nil {
		log.Printf("[main] WARN: discovery manager start error: %v", err)
	}

	// ── Initialize operational intelligence ───────
	var explainer *intelligence.Explainer
	if cfg.Intelligence.Enabled {
		anomalyDet := intelligence.NewAnomalyDetector(cfg.Intelligence.AnomalyZThreshold)
		capPred := intelligence.NewCapacityPredictor(cfg.Intelligence.SaturationThreshold)
		optimizer := intelligence.NewRoutingOptimizer(cfg.Intelligence, reg, router.AuditLogger())
		explainer = intelligence.NewExplainer(cfg.Intelligence.ExplanationHistory, anomalyDet, capPred, optimizer)
		router.SetDecisionObserver(explainer.Record)

		interval := cfg.Intelligence.AnalysisInterval
		if interval <= 0 {
			interval = 10 * time.Second
		}
		go func() {
			ticker := time.NewTicker(interval)
			defer ticker.Stop()
			var prevTotal uint64
			var prevFallback uint64
			for {
				select {
				case <-healthCtx.Done():
					return
				case <-ticker.C:
					snap := reg.Snapshot()
					forecasts := capPred.Evaluate(snap)
					optimizer.Evaluate(snap, forecasts)

					mSnap := router.Metrics.Snapshot()
					total := mSnap["total_requests"]
					fb := mSnap["fallback_routed"]
					deltaTotal := total - prevTotal
					deltaFB := fb - prevFallback
					prevTotal = total
					prevFallback = fb

					rps := float64(deltaTotal) / interval.Seconds()
					fbRate := 0.0
					if deltaTotal > 0 {
						fbRate = float64(deltaFB) / float64(deltaTotal)
					}
					var sumErr, sumLat float64
					var count int
					for _, b := range snap.All {
						if b.Name == "quarantine" {
							continue
						}
						sumErr += b.Telemetry.ErrorRate
						sumLat += b.Telemetry.AvgLatencyMs
						count++
					}
					if count > 0 {
						anomalyDet.Observe(intelligence.TrafficObservation{
							RequestsPerSec: rps,
							ErrorRate:      sumErr / float64(count),
							AvgLatencyMs:   sumLat / float64(count),
							FallbackRate:   fbRate,
						})
					}
				}
			}
		}()
	}

	// ── Dedicated management API listener ─────────
	var adminSrv *api.Server
	if cfg.Admin.Enabled && cfg.Admin.ListenAddr != "" {
		adminSrv = api.NewServer(api.Options{
			Config:    cfg,
			Registry:  reg,
			Drainer:   router.Drainer(),
			Discovery: discMgr,
			Metrics:   router.PrometheusMetrics(),
			Audit:     router.AuditLogger(),
			Explainer: explainer,
		})
		go func() {
			log.Printf("[main] Management API listening on %s", cfg.Admin.ListenAddr)
			if err := adminSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
				log.Printf("[main] WARN: management API error: %v", err)
			}
		}()
	}

	// ── HTTP server with timeouts ─────────────────
	srv := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           router,
		ReadHeaderTimeout: 5 * time.Second,
		WriteTimeout:      30 * time.Second,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    1 << 20, // 1 MB
	}

	// ── Start server ──────────────────────────────
	go func() {
		log.Printf("[main] L7 Load Balancer starting on %s [mode: %s]", cfg.ListenAddr, modeStr)
		log.Printf("[main] Backends: %d | Workers: %d | Confidence: %.2f | Temperature: %.2f",
			len(cfg.Backends), cfg.InferenceWorkers, cfg.ConfidenceThreshold, cfg.Temperature)

		var err error
		if cfg.TLSCertFile != "" && cfg.TLSKeyFile != "" {
			log.Printf("[main] TLS enabled: cert=%s, key=%s", cfg.TLSCertFile, cfg.TLSKeyFile)
			err = srv.ListenAndServeTLS(cfg.TLSCertFile, cfg.TLSKeyFile)
		} else {
			err = srv.ListenAndServe()
		}
		if err != nil && err != http.ErrServerClosed {
			log.Fatalf("[main] server error: %v", err)
		}
	}()

	// ── Graceful shutdown ─────────────────────────
	quit := make(chan os.Signal, 1)
	signal.Notify(quit, syscall.SIGINT, syscall.SIGTERM)
	sig := <-quit
	log.Printf("[main] received signal %v, shutting down...", sig)

	shutdownCtx, cancel := context.WithTimeout(context.Background(), cfg.GracefulShutdownTimeout)
	defer cancel()

	// Stop discovery & health probing.
	healthCancel()
	discMgr.Stop()
	router.HealthMonitor().Stop()

	// Drain HTTP connections.
	if err := srv.Shutdown(shutdownCtx); err != nil {
		log.Printf("[main] HTTP shutdown error: %v", err)
	}
	if adminSrv != nil {
		if err := adminSrv.Shutdown(shutdownCtx); err != nil {
			log.Printf("[main] management API shutdown error: %v", err)
		}
	}

	// Drain inference workers.
	engine.Shutdown()

	log.Println("[main] shutdown complete")
}

func buildDiscoveryManager(cfg *config.Config, reg *backend.Registry) *discovery.Manager {
	mgr := discovery.NewManager(reg, cfg.AllowPrivateBackends)
	if cfg.Discovery.Static.Enabled && cfg.Discovery.Static.FilePath != "" {
		mgr.AddProvider(staticdisc.NewProvider(cfg.Discovery.Static.FilePath, cfg.Discovery.Static.WatchInterval))
	}
	if cfg.Discovery.Docker.Enabled {
		p, err := dockerdisc.NewProvider(dockerdisc.Config{
			Host:           cfg.Discovery.Docker.Host,
			ResyncInterval: cfg.Discovery.Docker.ResyncInterval,
		}, nil)
		if err != nil {
			log.Printf("[main] WARN: docker discovery disabled: %v", err)
		} else {
			mgr.AddProvider(p)
		}
	}
	if cfg.Discovery.DNS.Enabled && len(cfg.Discovery.DNS.Targets) > 0 {
		targets := make([]dnsdisc.Target, 0, len(cfg.Discovery.DNS.Targets))
		for _, t := range cfg.Discovery.DNS.Targets {
			targets = append(targets, dnsdisc.Target{
				Name:        t.Name,
				Host:        t.Host,
				RecordType:  t.RecordType,
				SRVService:  t.SRVService,
				SRVProto:    t.SRVProto,
				Port:        t.Port,
				Scheme:      t.Scheme,
				Weight:      t.Weight,
				HealthPath:  t.HealthPath,
				Region:      t.Region,
				Zone:        t.Zone,
				Description: t.Description,
			})
		}
		mgr.AddProvider(dnsdisc.NewProvider(dnsdisc.Config{
			Targets:           targets,
			RefreshInterval:   cfg.Discovery.DNS.RefreshInterval,
			LookupTimeout:     cfg.Discovery.DNS.LookupTimeout,
			RetainStaleOnFail: cfg.Discovery.DNS.RetainStaleOnFail,
			StaleTTL:          cfg.Discovery.DNS.StaleTTL,
		}, nil))
	}
	if cfg.Discovery.Kubernetes.Enabled {
		p, err := k8sdisc.NewProvider(k8sdisc.Config{
			Kubeconfig:     cfg.Discovery.Kubernetes.Kubeconfig,
			Namespaces:     cfg.Discovery.Kubernetes.Namespaces,
			LabelSelector:  cfg.Discovery.Kubernetes.LabelSelector,
			ServiceNames:   cfg.Discovery.Kubernetes.ServiceNames,
			PortName:       cfg.Discovery.Kubernetes.PortName,
			Scheme:         cfg.Discovery.Kubernetes.Scheme,
			HealthPath:     cfg.Discovery.Kubernetes.HealthPath,
			ResyncInterval: cfg.Discovery.Kubernetes.ResyncInterval,
		}, nil)
		if err != nil {
			log.Printf("[main] WARN: kubernetes discovery disabled: %v", err)
		} else {
			mgr.AddProvider(p)
		}
	}
	return mgr
}

// parseEnvBackends parses "name=url,name=url,..." into backend configs.
func parseEnvBackends(raw string) []config.Backend {
	var backends []config.Backend
	entries := splitNonEmpty(raw, ',')
	for _, entry := range entries {
		parts := splitNonEmpty(entry, '=')
		if len(parts) == 2 {
			backends = append(backends, config.Backend{
				Name: parts[0],
				URL:  parts[1],
			})
		}
	}
	return backends
}

func splitNonEmpty(s string, sep byte) []string {
	var result []string
	start := 0
	for i := 0; i <= len(s); i++ {
		if i == len(s) || s[i] == sep {
			part := s[start:i]
			if len(part) > 0 {
				result = append(result, part)
			}
			start = i + 1
		}
	}
	return result
}

func init() {
	// Structured log prefix for all output.
	log.SetFlags(log.Ldate | log.Ltime | log.Lmicroseconds)
	log.SetPrefix("")
	fmt.Println(`
 ╔═══════════════════════════════════════════════════╗
 ║  L7 Load Balancer — AI-Assisted Reverse Proxy     ║
 ║  Engine: Laya Typed Decisions (ONNX INT8)         ║
 ╚═══════════════════════════════════════════════════╝`)
}
