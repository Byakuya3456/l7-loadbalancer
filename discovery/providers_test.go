package discovery_test

import (
	"context"
	"errors"
	"net"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/docker/docker/api/types"
	"github.com/docker/docker/api/types/container"
	"github.com/docker/docker/api/types/events"
	"github.com/docker/docker/api/types/network"
	"github.com/l7-loadbalancer/backend"
	"github.com/l7-loadbalancer/discovery"
	dnsdisc "github.com/l7-loadbalancer/discovery/dns"
	dockerdisc "github.com/l7-loadbalancer/discovery/docker"
	k8sdisc "github.com/l7-loadbalancer/discovery/kubernetes"
	staticdisc "github.com/l7-loadbalancer/discovery/static"
	discoveryv1 "k8s.io/api/discovery/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"
)

func waitUntil(t *testing.T, timeout time.Duration, fn func() bool, msg string) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if fn() {
			return
		}
		time.Sleep(15 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for: %s", msg)
}

func TestStaticProvider_LoadAndHotReload(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "backends.yaml")
	initial := `backends:
  - name: api
    url: http://10.0.0.1:8080
    weight: 2
`
	if err := os.WriteFile(path, []byte(initial), 0600); err != nil {
		t.Fatal(err)
	}

	reg := backend.NewRegistry()
	mgr := discovery.NewManager(reg, true)
	p := staticdisc.NewProvider(path, 50*time.Millisecond)
	mgr.AddProvider(p)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := mgr.Start(ctx); err != nil {
		t.Fatal(err)
	}
	defer mgr.Stop()

	waitUntil(t, 2*time.Second, func() bool {
		return reg.Snapshot().Len() == 1
	}, "initial static backend registration")

	// Preserve operator disablement across hot reload.
	bID := reg.Snapshot().All[0].ID
	_ = reg.SetAdminState(bID, backend.AdminDisabled)

	updated := `backends:
  - name: api
    url: http://10.0.0.1:8080
    weight: 5
  - name: inference
    url: http://10.0.0.2:8080
    weight: 3
`
	if err := os.WriteFile(path, []byte(updated), 0600); err != nil {
		t.Fatal(err)
	}

	waitUntil(t, 2*time.Second, func() bool {
		return reg.Snapshot().Len() == 2
	}, "static file watch reload")

	if got, _ := reg.Get(bID); got.AdminState != backend.AdminDisabled {
		t.Fatalf("reload overwrote AdminState: got %s", got.AdminState)
	}
}

type mockDockerClient struct {
	mu         sync.Mutex
	containers []types.Container
	msgCh      chan events.Message
	errCh      chan error
}

func (m *mockDockerClient) ContainerList(_ context.Context, _ container.ListOptions) ([]types.Container, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]types.Container, len(m.containers))
	copy(out, m.containers)
	return out, nil
}

func (m *mockDockerClient) Events(_ context.Context, _ events.ListOptions) (<-chan events.Message, <-chan error) {
	return m.msgCh, m.errCh
}

func (m *mockDockerClient) Close() error { return nil }

func TestDockerProvider_OptInLabelsAndDaemonDisconnect(t *testing.T) {
	mock := &mockDockerClient{
		containers: []types.Container{
			{
				ID:     "c1-optin",
				Names:  []string{"/inference-1"},
				Status: "Up 2 minutes (healthy)",
				Labels: map[string]string{
					dockerdisc.LabelEnable:  "true",
					dockerdisc.LabelService: "inference-api",
					dockerdisc.LabelPort:    "8080",
					dockerdisc.LabelWeight:  "3",
				},
				NetworkSettings: &types.SummaryNetworkSettings{
					Networks: map[string]*network.EndpointSettings{
						"bridge": {IPAddress: "172.17.0.10"},
					},
				},
			},
			{
				ID:     "c2-no-optin",
				Names:  []string{"/redis-internal"},
				Status: "Up 5 minutes",
				Labels: map[string]string{},
				NetworkSettings: &types.SummaryNetworkSettings{
					Networks: map[string]*network.EndpointSettings{
						"bridge": {IPAddress: "172.17.0.11"},
					},
				},
			},
		},
		msgCh: make(chan events.Message, 8),
		errCh: make(chan error, 8),
	}

	reg := backend.NewRegistry()
	mgr := discovery.NewManager(reg, true)
	p, err := dockerdisc.NewProvider(dockerdisc.Config{ResyncInterval: 500 * time.Millisecond}, mock)
	if err != nil {
		t.Fatal(err)
	}
	mgr.AddProvider(p)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_ = mgr.Start(ctx)
	defer mgr.Stop()

	waitUntil(t, 2*time.Second, func() bool {
		return reg.Snapshot().Len() == 1
	}, "only opt-in docker container registered")

	if b := reg.Snapshot().All[0]; b.URL != "http://172.17.0.10:8080" || b.Spec.Weight != 3 {
		t.Fatalf("unexpected docker backend: %+v", b)
	}

	// Simulate daemon disconnect error + container die event recovery.
	mock.errCh <- errors.New("daemon EOF")
	mock.mu.Lock()
	mock.containers = nil
	mock.mu.Unlock()
	mock.msgCh <- events.Message{Action: "die"}

	waitUntil(t, 3*time.Second, func() bool {
		return reg.Snapshot().Len() == 0
	}, "docker container removed after die/resync")
}

type mockDNSResolver struct {
	mu      sync.Mutex
	ips     []net.IPAddr
	srvs    []*net.SRV
	failErr error
}

func (m *mockDNSResolver) LookupIPAddr(_ context.Context, _ string) ([]net.IPAddr, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.failErr != nil {
		return nil, m.failErr
	}
	return m.ips, nil
}

func (m *mockDNSResolver) LookupSRV(_ context.Context, _, _, _ string) (string, []*net.SRV, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.failErr != nil {
		return "", nil, m.failErr
	}
	return "", m.srvs, nil
}

func TestDNSProvider_ARecordsAndStaleRetentionOnFailure(t *testing.T) {
	res := &mockDNSResolver{
		ips: []net.IPAddr{
			{IP: net.ParseIP("10.10.0.1")},
			{IP: net.ParseIP("10.10.0.2")},
			{IP: net.ParseIP("10.10.0.2")}, // duplicate should be deduplicated
		},
	}

	reg := backend.NewRegistry()
	mgr := discovery.NewManager(reg, true)
	p := dnsdisc.NewProvider(dnsdisc.Config{
		RefreshInterval:   50 * time.Millisecond,
		RetainStaleOnFail: true,
		StaleTTL:          time.Minute,
		Targets: []dnsdisc.Target{
			{Name: "model-svc", Host: "models.internal", RecordType: "A", Port: 8080},
		},
	}, res)
	mgr.AddProvider(p)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_ = mgr.Start(ctx)
	defer mgr.Stop()

	waitUntil(t, 2*time.Second, func() bool {
		return reg.Snapshot().Len() == 2
	}, "2 deduplicated DNS endpoints")

	// Inject transient DNS failure -> stale endpoints must be retained!
	res.mu.Lock()
	res.failErr = errors.New("SERVFAIL")
	res.mu.Unlock()

	time.Sleep(150 * time.Millisecond)
	if got := reg.Snapshot().Len(); got != 2 {
		t.Fatalf("expected 2 retained stale DNS endpoints on failure, got %d", got)
	}
}

func TestKubernetesProvider_EndpointSliceListWatchAndResync(t *testing.T) {
	ready := true
	notReady := false
	port := int32(8080)
	zoneA := "us-east-1a"
	nodeA := "worker-1"

	slice := &discoveryv1.EndpointSlice{
		ObjectMeta: metav1.ObjectMeta{
			Name:            "api-abcde",
			Namespace:       "default",
			ResourceVersion: "1",
			Labels: map[string]string{
				discoveryv1.LabelServiceName: "api-svc",
			},
		},
		AddressType: discoveryv1.AddressTypeIPv4,
		Ports: []discoveryv1.EndpointPort{
			{Port: &port},
		},
		Endpoints: []discoveryv1.Endpoint{
			{
				Addresses:  []string{"10.244.1.5"},
				Conditions: discoveryv1.EndpointConditions{Ready: &ready},
				Zone:       &zoneA,
				NodeName:   &nodeA,
			},
			{
				Addresses:  []string{"10.244.1.6"},
				Conditions: discoveryv1.EndpointConditions{Ready: &notReady},
			},
		},
	}

	fakeClient := fake.NewSimpleClientset(slice)
	reg := backend.NewRegistry()
	mgr := discovery.NewManager(reg, true)

	p, err := k8sdisc.NewProvider(k8sdisc.Config{
		Namespaces:     []string{"default"},
		ResyncInterval: 200 * time.Millisecond,
	}, fakeClient)
	if err != nil {
		t.Fatal(err)
	}
	mgr.AddProvider(p)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	_ = mgr.Start(ctx)
	defer mgr.Stop()

	waitUntil(t, 2*time.Second, func() bool {
		return reg.Snapshot().Len() == 1
	}, "1 ready k8s endpoint registered")

	b := reg.Snapshot().All[0]
	if b.URL != "http://10.244.1.5:8080" || b.Spec.Zone != "us-east-1a" || b.Spec.Region != "us-east" {
		t.Fatalf("unexpected k8s endpoint metadata: %+v", b)
	}

	// Mark second endpoint ready -> triggers watch update & resync
	sliceUpdated := slice.DeepCopy()
	sliceUpdated.Endpoints[1].Conditions.Ready = &ready
	_, err = fakeClient.DiscoveryV1().EndpointSlices("default").Update(ctx, sliceUpdated, metav1.UpdateOptions{})
	if err != nil {
		t.Fatal(err)
	}

	waitUntil(t, 2*time.Second, func() bool {
		return reg.Snapshot().Len() == 2
	}, "second k8s endpoint becomes ready via watch/resync")
}
