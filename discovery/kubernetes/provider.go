package kubernetes

import (
	"context"
	"fmt"
	"net"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/discovery"
	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
)

// Config configures Kubernetes EndpointSlice discovery.
type Config struct {
	Kubeconfig     string        // Optional path to kubeconfig; empty tries in-cluster config
	Namespaces     []string      // Empty watches all namespaces ("")
	LabelSelector  string        // Optional label selector (e.g. "kubernetes.io/service-name=api")
	ServiceNames   []string      // Optional allowlist of Service names
	PortName       string        // Optional named port filter
	Scheme         string        // "http" (default) or "https"
	HealthPath     string        // Optional default health path
	ResyncInterval time.Duration // Periodic full reconciliation interval
}

// Provider discovers ready Kubernetes endpoints via discovery.k8s.io/v1 EndpointSlice.
type Provider struct {
	cfg    Config
	client kubernetes.Interface
	events chan discovery.Event
	svcSet map[string]struct{}
	mu     sync.Mutex
	slices map[string]*discoveryv1.EndpointSlice // key: namespace/name
	cancel context.CancelFunc
	wg     sync.WaitGroup
}

// NewProvider builds a Kubernetes EndpointSlice provider. If client is nil, it
// uses in-cluster config or cfg.Kubeconfig.
func NewProvider(cfg Config, client kubernetes.Interface) (*Provider, error) {
	if client == nil {
		var restCfg *rest.Config
		var err error
		if cfg.Kubeconfig != "" {
			restCfg, err = clientcmd.BuildConfigFromFlags("", cfg.Kubeconfig)
		} else {
			restCfg, err = rest.InClusterConfig()
		}
		if err != nil {
			return nil, fmt.Errorf("kubernetes rest config: %w", err)
		}
		client, err = kubernetes.NewForConfig(restCfg)
		if err != nil {
			return nil, fmt.Errorf("kubernetes clientset: %w", err)
		}
	}
	if cfg.ResyncInterval <= 0 {
		cfg.ResyncInterval = 30 * time.Second
	}
	if cfg.Scheme != "https" {
		cfg.Scheme = "http"
	}

	svcSet := make(map[string]struct{}, len(cfg.ServiceNames))
	for _, s := range cfg.ServiceNames {
		if s != "" {
			svcSet[s] = struct{}{}
		}
	}

	return &Provider{
		cfg:    cfg,
		client: client,
		events: make(chan discovery.Event, 32),
		svcSet: svcSet,
		slices: make(map[string]*discoveryv1.EndpointSlice),
	}, nil
}

func (p *Provider) Name() string                   { return "kubernetes" }
func (p *Provider) Events() <-chan discovery.Event { return p.events }

func (p *Provider) Start(ctx context.Context) error {
	runCtx, cancel := context.WithCancel(ctx)
	p.cancel = cancel

	namespaces := p.cfg.Namespaces
	if len(namespaces) == 0 {
		namespaces = []string{metav1.NamespaceAll}
	}

	for _, ns := range namespaces {
		p.wg.Add(1)
		go p.runNamespaceLoop(runCtx, ns)
	}
	return nil
}

func (p *Provider) runNamespaceLoop(ctx context.Context, ns string) {
	defer p.wg.Done()

	backoff := 1 * time.Second
	const maxBackoff = 30 * time.Second

	for {
		if ctx.Err() != nil {
			return
		}
		rv, err := p.listAndSyncNamespace(ctx, ns)
		if err != nil {
			p.emitError(ctx, fmt.Errorf("list EndpointSlices (%s): %w", ns, err))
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
			continue
		}
		backoff = 1 * time.Second

		// Watch EndpointSlices starting at resourceVersion; reconnect & resync on close/410.
		if err := p.watchNamespace(ctx, ns, rv); err != nil && ctx.Err() == nil {
			p.emitError(ctx, fmt.Errorf("watch EndpointSlices (%s): %w", ns, err))
		}
	}
}

func (p *Provider) listAndSyncNamespace(ctx context.Context, ns string) (string, error) {
	list, err := p.client.DiscoveryV1().EndpointSlices(ns).List(ctx, metav1.ListOptions{
		LabelSelector: p.cfg.LabelSelector,
	})
	if err != nil {
		return "", err
	}

	p.mu.Lock()
	for k, slice := range p.slices {
		if ns == metav1.NamespaceAll || slice.Namespace == ns {
			delete(p.slices, k)
		}
	}
	for i := range list.Items {
		s := list.Items[i].DeepCopy()
		p.slices[s.Namespace+"/"+s.Name] = s
	}
	specs := p.buildAllSpecsLocked()
	p.mu.Unlock()

	p.emitSync(ctx, specs)
	return list.ResourceVersion, nil
}

func (p *Provider) watchNamespace(ctx context.Context, ns, resourceVersion string) error {
	w, err := p.client.DiscoveryV1().EndpointSlices(ns).Watch(ctx, metav1.ListOptions{
		LabelSelector:   p.cfg.LabelSelector,
		ResourceVersion: resourceVersion,
	})
	if err != nil {
		return err
	}
	defer w.Stop()

	resyncTimer := time.NewTimer(p.cfg.ResyncInterval)
	defer resyncTimer.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-resyncTimer.C:
			// Trigger periodic full reconciliation
			return nil
		case ev, ok := <-w.ResultChan():
			if !ok {
				// Watch closed or expired (410 Gone); caller performs full list+sync.
				return fmt.Errorf("watch channel closed (resync required)")
			}
			if ev.Type == watch.Error {
				return fmt.Errorf("watch error event: %v", ev.Object)
			}
			slice, ok := ev.Object.(*discoveryv1.EndpointSlice)
			if !ok || slice == nil {
				continue
			}

			p.mu.Lock()
			key := slice.Namespace + "/" + slice.Name
			switch ev.Type {
			case watch.Added, watch.Modified:
				p.slices[key] = slice.DeepCopy()
			case watch.Deleted:
				delete(p.slices, key)
			}
			specs := p.buildAllSpecsLocked()
			p.mu.Unlock()

			p.emitSync(ctx, specs)
		}
	}
}

func (p *Provider) buildAllSpecsLocked() []backend.BackendSpec {
	out := make([]backend.BackendSpec, 0)
	for _, slice := range p.slices {
		svcName := slice.Labels[discoveryv1.LabelServiceName]
		if svcName == "" {
			svcName = slice.Name
		}
		if len(p.svcSet) > 0 {
			if _, ok := p.svcSet[svcName]; !ok {
				continue
			}
		}

		port := selectPort(slice.Ports, p.cfg.PortName)
		if port <= 0 {
			continue
		}

		for _, ep := range slice.Endpoints {
			if !isEndpointReady(ep) {
				continue
			}
			if len(ep.Addresses) == 0 {
				continue
			}
			addr := ep.Addresses[0]
			hostPort := net.JoinHostPort(addr, strconv.Itoa(port))

			var zone, node string
			if ep.Zone != nil {
				zone = *ep.Zone
			}
			if ep.NodeName != nil {
				node = *ep.NodeName
			}

			region := ""
			if zone != "" {
				if idx := strings.LastIndex(zone, "-"); idx > 0 {
					region = zone[:idx]
				}
			}

			tags := map[string]string{
				"k8s_namespace": slice.Namespace,
				"k8s_service":   svcName,
			}
			if node != "" {
				tags["k8s_node"] = node
			}

			out = append(out, backend.BackendSpec{
				Name:       svcName,
				URL:        fmt.Sprintf("%s://%s", p.cfg.Scheme, hostPort),
				Source:     backend.SourceKubernetes,
				SourceID:   fmt.Sprintf("%s/%s/%s:%d", slice.Namespace, svcName, addr, port),
				Weight:     1,
				HealthPath: p.cfg.HealthPath,
				Region:     region,
				Zone:       zone,
				Tags:       tags,
			})
		}
	}
	return out
}

func selectPort(ports []discoveryv1.EndpointPort, desiredName string) int {
	for _, ep := range ports {
		if ep.Port == nil {
			continue
		}
		if desiredName != "" {
			if ep.Name != nil && *ep.Name == desiredName {
				return int(*ep.Port)
			}
			continue
		}
		return int(*ep.Port)
	}
	return 0
}

func isEndpointReady(ep discoveryv1.Endpoint) bool {
	if ep.Conditions.Terminating != nil && *ep.Conditions.Terminating {
		return false
	}
	if ep.Conditions.Ready != nil {
		return *ep.Conditions.Ready
	}
	if ep.Conditions.Serving != nil {
		return *ep.Conditions.Serving
	}
	return true
}

func (p *Provider) emitSync(ctx context.Context, specs []backend.BackendSpec) {
	select {
	case p.events <- discovery.Event{
		Provider:  p.Name(),
		Source:    backend.SourceKubernetes,
		Type:      discovery.EventSync,
		Specs:     specs,
		Timestamp: time.Now(),
	}:
	case <-ctx.Done():
	}
}

func (p *Provider) emitError(ctx context.Context, err error) {
	select {
	case p.events <- discovery.Event{
		Provider:  p.Name(),
		Source:    backend.SourceKubernetes,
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
