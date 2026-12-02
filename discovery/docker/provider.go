package docker

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/docker/docker/api/types"
	"github.com/docker/docker/api/types/container"
	"github.com/docker/docker/api/types/events"
	"github.com/docker/docker/api/types/filters"
	"github.com/docker/docker/client"
	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/discovery"
)

const (
	LabelEnable      = "l7lb.enable"
	LabelService     = "l7lb.service"
	LabelPort        = "l7lb.port"
	LabelWeight      = "l7lb.weight"
	LabelHealthPath  = "l7lb.health_path"
	LabelRegion      = "l7lb.region"
	LabelZone        = "l7lb.zone"
	LabelDescription = "l7lb.description"
	LabelScheme      = "l7lb.scheme"
)

// DockerClient abstracts the Docker Engine API for testability without a live daemon.
type DockerClient interface {
	ContainerList(ctx context.Context, options container.ListOptions) ([]types.Container, error)
	Events(ctx context.Context, options events.ListOptions) (<-chan events.Message, <-chan error)
	Close() error
}

// Config configures Docker container discovery.
type Config struct {
	Host           string        // e.g. unix:///var/run/docker.sock or empty for env default
	ResyncInterval time.Duration // periodic full reconciliation interval
	LabelPrefix    string        // reserved for future prefix customization
}

// Provider discovers opt-in Docker containers labeled with l7lb.enable=true.
type Provider struct {
	cfg    Config
	client DockerClient
	events chan discovery.Event

	cancel context.CancelFunc
	wg     sync.WaitGroup
}

// NewProvider creates a Docker discovery provider using the official Docker Go SDK.
func NewProvider(cfg Config, cli DockerClient) (*Provider, error) {
	if cli == nil {
		opts := []client.Opt{client.FromEnv, client.WithAPIVersionNegotiation()}
		if cfg.Host != "" {
			opts = append(opts, client.WithHost(cfg.Host))
		}
		realCli, err := client.NewClientWithOpts(opts...)
		if err != nil {
			return nil, fmt.Errorf("create docker client: %w", err)
		}
		cli = realCli
	}
	if cfg.ResyncInterval <= 0 {
		cfg.ResyncInterval = 15 * time.Second
	}
	return &Provider{
		cfg:    cfg,
		client: cli,
		events: make(chan discovery.Event, 32),
	}, nil
}

func (p *Provider) Name() string                   { return "docker" }
func (p *Provider) Events() <-chan discovery.Event { return p.events }

func (p *Provider) Start(ctx context.Context) error {
	runCtx, cancel := context.WithCancel(ctx)
	p.cancel = cancel

	// Initial sync (non-fatal if daemon is temporarily unreachable; loop retries).
	if err := p.syncContainers(runCtx); err != nil {
		p.emitError(runCtx, err)
	}

	p.wg.Add(1)
	go p.watchLoop(runCtx)
	return nil
}

func (p *Provider) watchLoop(ctx context.Context) {
	defer p.wg.Done()

	backoff := 1 * time.Second
	const maxBackoff = 30 * time.Second

	for {
		if ctx.Err() != nil {
			return
		}

		f := filters.NewArgs()
		f.Add("type", "container")
		f.Add("label", LabelEnable+"=true")

		msgCh, errCh := p.client.Events(ctx, events.ListOptions{Filters: f})
		resyncTicker := time.NewTicker(p.cfg.ResyncInterval)

		disconnected := false
		for !disconnected {
			select {
			case <-ctx.Done():
				resyncTicker.Stop()
				return
			case <-resyncTicker.C:
				if err := p.syncContainers(ctx); err != nil {
					p.emitError(ctx, err)
				} else {
					backoff = 1 * time.Second
				}
			case msg, ok := <-msgCh:
				if !ok {
					disconnected = true
					break
				}
				switch msg.Action {
				case "start", "die", "stop", "destroy", "health_status":
					if err := p.syncContainers(ctx); err != nil {
						p.emitError(ctx, err)
					} else {
						backoff = 1 * time.Second
					}
				}
			case err, ok := <-errCh:
				if ok && err != nil && ctx.Err() == nil {
					p.emitError(ctx, fmt.Errorf("docker events disconnected: %w", err))
				}
				disconnected = true
			}
		}
		resyncTicker.Stop()

		// Backoff before reconnecting to Docker daemon.
		select {
		case <-ctx.Done():
			return
		case <-time.After(backoff):
		}
		if backoff < maxBackoff {
			backoff *= 2
			if backoff > maxBackoff {
				backoff = maxBackoff
			}
		}
		if err := p.syncContainers(ctx); err == nil {
			backoff = 1 * time.Second
		}
	}
}

func (p *Provider) syncContainers(ctx context.Context) error {
	f := filters.NewArgs()
	f.Add("label", LabelEnable+"=true")

	containers, err := p.client.ContainerList(ctx, container.ListOptions{
		All:     false,
		Filters: f,
	})
	if err != nil {
		return fmt.Errorf("docker list containers: %w", err)
	}

	specs := make([]backend.BackendSpec, 0, len(containers))
	for _, c := range containers {
		if spec, ok := containerToSpec(c); ok {
			specs = append(specs, spec)
		}
	}

	select {
	case p.events <- discovery.Event{
		Provider:  p.Name(),
		Source:    backend.SourceDocker,
		Type:      discovery.EventSync,
		Specs:     specs,
		Timestamp: time.Now(),
	}:
	case <-ctx.Done():
		return ctx.Err()
	}
	return nil
}

func containerToSpec(c types.Container) (backend.BackendSpec, bool) {
	if strings.ToLower(c.Labels[LabelEnable]) != "true" {
		return backend.BackendSpec{}, false
	}
	// Exclude containers explicitly marked unhealthy by Docker HEALTHCHECK.
	if strings.Contains(strings.ToLower(c.Status), "(unhealthy)") {
		return backend.BackendSpec{}, false
	}

	scheme := c.Labels[LabelScheme]
	if scheme != "http" && scheme != "https" {
		scheme = "http"
	}

	port := 0
	if pStr := c.Labels[LabelPort]; pStr != "" {
		if parsed, err := strconv.Atoi(pStr); err == nil && parsed > 0 {
			port = parsed
		}
	}

	host := ""
	if c.NetworkSettings != nil {
		for _, nw := range c.NetworkSettings.Networks {
			if nw != nil && nw.IPAddress != "" {
				host = nw.IPAddress
				break
			}
		}
	}

	// Fallback to published host port if container network IP is unavailable (e.g., macOS/Windows Desktop).
	if host == "" && len(c.Ports) > 0 {
		for _, cp := range c.Ports {
			if port == 0 || int(cp.PrivatePort) == port {
				if cp.PublicPort > 0 {
					ip := cp.IP
					if ip == "" || ip == "0.0.0.0" || ip == "::" {
						ip = "127.0.0.1"
					}
					host = ip
					port = int(cp.PublicPort)
					break
				}
				if port == 0 && cp.PrivatePort > 0 {
					port = int(cp.PrivatePort)
				}
			}
		}
	}

	if host == "" {
		return backend.BackendSpec{}, false
	}
	if port == 0 {
		port = 80
	}

	svcName := c.Labels[LabelService]
	if svcName == "" && len(c.Names) > 0 {
		svcName = strings.TrimPrefix(c.Names[0], "/")
	}
	if svcName == "" {
		svcName = c.ID[:minLen(len(c.ID), 12)]
	}

	weight := 1
	if wStr := c.Labels[LabelWeight]; wStr != "" {
		if w, err := strconv.Atoi(wStr); err == nil && w > 0 {
			weight = w
		}
	}

	return backend.BackendSpec{
		Name:        svcName,
		URL:         fmt.Sprintf("%s://%s:%d", scheme, host, port),
		Description: c.Labels[LabelDescription],
		Source:      backend.SourceDocker,
		SourceID:    c.ID,
		Weight:      weight,
		HealthPath:  c.Labels[LabelHealthPath],
		Region:      c.Labels[LabelRegion],
		Zone:        c.Labels[LabelZone],
		Tags: map[string]string{
			"container_id": c.ID[:minLen(len(c.ID), 12)],
		},
	}, true
}

func minLen(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func (p *Provider) emitError(ctx context.Context, err error) {
	select {
	case p.events <- discovery.Event{
		Provider:  p.Name(),
		Source:    backend.SourceDocker,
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
	if p.client != nil {
		return p.client.Close()
	}
	return nil
}
