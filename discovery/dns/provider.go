package dns

import (
	"context"
	"fmt"
	"net"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/discovery"
)

// Resolver abstracts DNS lookups for deterministic testing.
type Resolver interface {
	LookupIPAddr(ctx context.Context, host string) ([]net.IPAddr, error)
	LookupSRV(ctx context.Context, service, proto, name string) (cname string, addrs []*net.SRV, err error)
}

// Target describes one DNS-backed service target.
type Target struct {
	Name        string `yaml:"name" json:"name"`
	Host        string `yaml:"host" json:"host"`
	RecordType  string `yaml:"record_type" json:"record_type"` // "A", "AAAA", "A+AAAA", "SRV"
	SRVService  string `yaml:"srv_service" json:"srv_service"`
	SRVProto    string `yaml:"srv_proto" json:"srv_proto"`
	Port        int    `yaml:"port" json:"port"`
	Scheme      string `yaml:"scheme" json:"scheme"`
	Weight      int    `yaml:"weight" json:"weight"`
	HealthPath  string `yaml:"health_path" json:"health_path"`
	Region      string `yaml:"region" json:"region"`
	Zone        string `yaml:"zone" json:"zone"`
	Description string `yaml:"description" json:"description"`
}

// Config configures DNS discovery.
type Config struct {
	Targets           []Target
	RefreshInterval   time.Duration
	LookupTimeout     time.Duration
	RetainStaleOnFail bool
	StaleTTL          time.Duration
}

type cachedTarget struct {
	specs     []backend.BackendSpec
	updatedAt time.Time
}

// Provider performs periodic, TTL-aware DNS discovery for A, AAAA, and SRV records.
type Provider struct {
	cfg      Config
	resolver Resolver
	events   chan discovery.Event

	mu     sync.Mutex
	cache  map[string]cachedTarget
	cancel context.CancelFunc
	wg     sync.WaitGroup
}

// NewProvider creates a DNS discovery provider.
func NewProvider(cfg Config, resolver Resolver) *Provider {
	if resolver == nil {
		resolver = net.DefaultResolver
	}
	if cfg.RefreshInterval <= 0 {
		cfg.RefreshInterval = 10 * time.Second
	}
	if cfg.LookupTimeout <= 0 {
		cfg.LookupTimeout = 3 * time.Second
	}
	if cfg.StaleTTL <= 0 {
		cfg.StaleTTL = 5 * time.Minute
	}
	return &Provider{
		cfg:      cfg,
		resolver: resolver,
		events:   make(chan discovery.Event, 16),
		cache:    make(map[string]cachedTarget),
	}
}

func (p *Provider) Name() string                   { return "dns" }
func (p *Provider) Events() <-chan discovery.Event { return p.events }

func (p *Provider) Start(ctx context.Context) error {
	runCtx, cancel := context.WithCancel(ctx)
	p.cancel = cancel

	p.SyncOnce(runCtx)

	p.wg.Add(1)
	go func() {
		defer p.wg.Done()
		ticker := time.NewTicker(p.cfg.RefreshInterval)
		defer ticker.Stop()
		for {
			select {
			case <-runCtx.Done():
				return
			case <-ticker.C:
				p.SyncOnce(runCtx)
			}
		}
	}()
	return nil
}

// SyncOnce resolves all configured DNS targets and emits a single deduplicated EventSync.
func (p *Provider) SyncOnce(ctx context.Context) {
	now := time.Now()
	allSpecs := make([]backend.BackendSpec, 0)

	for _, t := range p.cfg.Targets {
		lookupCtx, cancel := context.WithTimeout(ctx, p.cfg.LookupTimeout)
		specs, err := p.resolveTarget(lookupCtx, t)
		cancel()

		key := t.Name + "|" + t.Host + "|" + strings.ToUpper(t.RecordType)
		if err != nil {
			p.emitError(ctx, fmt.Errorf("dns lookup %s (%s): %w", t.Name, t.Host, err))
			if p.cfg.RetainStaleOnFail {
				p.mu.Lock()
				cached, ok := p.cache[key]
				p.mu.Unlock()
				if ok && now.Sub(cached.updatedAt) <= p.cfg.StaleTTL {
					allSpecs = append(allSpecs, cached.specs...)
				}
			}
			continue
		}

		p.mu.Lock()
		p.cache[key] = cachedTarget{specs: specs, updatedAt: now}
		p.mu.Unlock()
		allSpecs = append(allSpecs, specs...)
	}

	select {
	case p.events <- discovery.Event{
		Provider:  p.Name(),
		Source:    backend.SourceDNS,
		Type:      discovery.EventSync,
		Specs:     allSpecs,
		Timestamp: now,
	}:
	case <-ctx.Done():
	}
}

func (p *Provider) resolveTarget(ctx context.Context, t Target) ([]backend.BackendSpec, error) {
	scheme := strings.ToLower(t.Scheme)
	if scheme != "https" {
		scheme = "http"
	}
	recType := strings.ToUpper(strings.TrimSpace(t.RecordType))
	if recType == "" {
		recType = "A+AAAA"
	}

	baseName := t.Name
	if baseName == "" {
		baseName = t.Host
	}
	baseWeight := t.Weight
	if baseWeight <= 0 {
		baseWeight = 1
	}

	if recType == "SRV" {
		proto := t.SRVProto
		if proto == "" {
			proto = "tcp"
		}
		_, srvs, err := p.resolver.LookupSRV(ctx, t.SRVService, proto, t.Host)
		if err != nil {
			return nil, err
		}
		specs := make([]backend.BackendSpec, 0, len(srvs))
		for _, srv := range srvs {
			targetHost := strings.TrimSuffix(srv.Target, ".")
			if targetHost == "" {
				continue
			}
			// Resolve A/AAAA for SRV target so we register concrete IP endpoints when available.
			ips, ipErr := p.resolver.LookupIPAddr(ctx, targetHost)
			w := int(srv.Weight)
			if w <= 0 {
				w = baseWeight
			}
			port := int(srv.Port)
			if port <= 0 {
				port = t.Port
			}
			if port <= 0 {
				port = 80
			}
			if ipErr == nil && len(ips) > 0 {
				for _, ip := range ips {
					hostPort := net.JoinHostPort(ip.IP.String(), fmt.Sprintf("%d", port))
					specs = append(specs, backend.BackendSpec{
						Name:        baseName,
						URL:         fmt.Sprintf("%s://%s", scheme, hostPort),
						Description: t.Description,
						Source:      backend.SourceDNS,
						SourceID:    fmt.Sprintf("srv:%s:%s", t.Host, hostPort),
						Weight:      w,
						HealthPath:  t.HealthPath,
						Region:      t.Region,
						Zone:        t.Zone,
					})
				}
			} else {
				hostPort := net.JoinHostPort(targetHost, fmt.Sprintf("%d", port))
				specs = append(specs, backend.BackendSpec{
					Name:        baseName,
					URL:         fmt.Sprintf("%s://%s", scheme, hostPort),
					Description: t.Description,
					Source:      backend.SourceDNS,
					SourceID:    fmt.Sprintf("srv:%s:%s", t.Host, hostPort),
					Weight:      w,
					HealthPath:  t.HealthPath,
					Region:      t.Region,
					Zone:        t.Zone,
				})
			}
		}
		return specs, nil
	}

	addrs, err := p.resolver.LookupIPAddr(ctx, t.Host)
	if err != nil {
		return nil, err
	}

	port := t.Port
	if port <= 0 {
		if scheme == "https" {
			port = 443
		} else {
			port = 80
		}
	}

	specs := make([]backend.BackendSpec, 0, len(addrs))
	for _, a := range addrs {
		isV4 := a.IP.To4() != nil
		if recType == "A" && !isV4 {
			continue
		}
		if recType == "AAAA" && isV4 {
			continue
		}
		hostPort := net.JoinHostPort(a.IP.String(), fmt.Sprintf("%d", port))
		specs = append(specs, backend.BackendSpec{
			Name:        baseName,
			URL:         fmt.Sprintf("%s://%s", scheme, hostPort),
			Description: t.Description,
			Source:      backend.SourceDNS,
			SourceID:    fmt.Sprintf("%s:%s:%s", recType, t.Host, hostPort),
			Weight:      baseWeight,
			HealthPath:  t.HealthPath,
			Region:      t.Region,
			Zone:        t.Zone,
		})
	}
	sort.Slice(specs, func(i, j int) bool { return specs[i].URL < specs[j].URL })
	return specs, nil
}

func (p *Provider) emitError(ctx context.Context, err error) {
	select {
	case p.events <- discovery.Event{
		Provider:  p.Name(),
		Source:    backend.SourceDNS,
		Type:      discovery.EventError,
		Err:       err,
		Timestamp: time.Now(),
	}:
	case <-ctx.Done():
	default:
	}
}

func (p *Provider) Stop() error {
	if p.cancel != nil {
		p.cancel()
	}
	p.wg.Wait()
	return nil
}
