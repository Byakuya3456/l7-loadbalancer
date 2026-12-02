package static

import (
	"context"
	"crypto/sha256"
	"fmt"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/discovery"
	"gopkg.in/yaml.v3"
)

// Provider watches a static YAML backends file and emits full EventSync updates
// on startup, file modification, and manual Reload() calls.
type Provider struct {
	filePath      string
	watchInterval time.Duration
	events        chan discovery.Event

	mu       sync.Mutex
	lastHash [32]byte
	hasHash  bool
	cancel   context.CancelFunc
	wg       sync.WaitGroup
}

type staticFile struct {
	Backends []backend.BackendSpec `yaml:"backends"`
}

// NewProvider creates a Static YAML discovery provider.
func NewProvider(filePath string, watchInterval time.Duration) *Provider {
	if watchInterval <= 0 {
		watchInterval = 2 * time.Second
	}
	return &Provider{
		filePath:      filePath,
		watchInterval: watchInterval,
		events:        make(chan discovery.Event, 16),
	}
}

func (p *Provider) Name() string                   { return "static" }
func (p *Provider) Events() <-chan discovery.Event { return p.events }

func (p *Provider) Start(ctx context.Context) error {
	if p.filePath == "" {
		return fmt.Errorf("static discovery file path is empty")
	}
	if err := p.Reload(ctx); err != nil {
		return err
	}

	runCtx, cancel := context.WithCancel(ctx)
	p.cancel = cancel

	p.wg.Add(1)
	go func() {
		defer p.wg.Done()
		ticker := time.NewTicker(p.watchInterval)
		defer ticker.Stop()
		for {
			select {
			case <-runCtx.Done():
				return
			case <-ticker.C:
				_ = p.checkAndReload(runCtx)
			}
		}
	}()
	return nil
}

// Reload parses and validates the YAML file immediately and emits EventSync.
func (p *Provider) Reload(ctx context.Context) error {
	data, err := os.ReadFile(p.filePath)
	if err != nil {
		return fmt.Errorf("read static backends %q: %w", p.filePath, err)
	}
	specs, err := parseAndValidateStaticYAML(data)
	if err != nil {
		return fmt.Errorf("parse static backends %q: %w", p.filePath, err)
	}

	sum := sha256.Sum256(data)
	p.mu.Lock()
	p.lastHash = sum
	p.hasHash = true
	p.mu.Unlock()

	ev := discovery.Event{
		Provider:  p.Name(),
		Source:    backend.SourceStatic,
		Type:      discovery.EventSync,
		Specs:     specs,
		Timestamp: time.Now(),
	}
	select {
	case p.events <- ev:
	case <-ctx.Done():
		return ctx.Err()
	}
	return nil
}

func (p *Provider) checkAndReload(ctx context.Context) error {
	data, err := os.ReadFile(p.filePath)
	if err != nil {
		p.emitError(ctx, err)
		return err
	}
	sum := sha256.Sum256(data)

	p.mu.Lock()
	unchanged := p.hasHash && p.lastHash == sum
	p.mu.Unlock()
	if unchanged {
		return nil
	}

	specs, err := parseAndValidateStaticYAML(data)
	if err != nil {
		p.emitError(ctx, err)
		return err
	}

	p.mu.Lock()
	p.lastHash = sum
	p.hasHash = true
	p.mu.Unlock()

	select {
	case p.events <- discovery.Event{
		Provider:  p.Name(),
		Source:    backend.SourceStatic,
		Type:      discovery.EventSync,
		Specs:     specs,
		Timestamp: time.Now(),
	}:
	case <-ctx.Done():
	}
	return nil
}

func (p *Provider) emitError(ctx context.Context, err error) {
	select {
	case p.events <- discovery.Event{
		Provider:  p.Name(),
		Source:    backend.SourceStatic,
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

func parseAndValidateStaticYAML(data []byte) ([]backend.BackendSpec, error) {
	var wrapper staticFile
	if err := yaml.Unmarshal(data, &wrapper); err == nil && len(wrapper.Backends) > 0 {
		return validateSpecs(wrapper.Backends)
	}
	var list []backend.BackendSpec
	if err := yaml.Unmarshal(data, &list); err != nil {
		return nil, err
	}
	return validateSpecs(list)
}

func validateSpecs(specs []backend.BackendSpec) ([]backend.BackendSpec, error) {
	out := make([]backend.BackendSpec, 0, len(specs))
	for i, s := range specs {
		u, err := url.Parse(strings.TrimSpace(s.URL))
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return nil, fmt.Errorf("backend[%d] (%s): invalid URL %q", i, s.Name, s.URL)
		}
		s.Source = backend.SourceStatic
		if s.SourceID == "" {
			s.SourceID = s.Name + "@" + s.URL
		}
		if s.Weight <= 0 {
			s.Weight = 1
		}
		out = append(out, s)
	}
	return out, nil
}
