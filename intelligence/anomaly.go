package intelligence

import (
	"math"
	"sync"
	"time"
)

// Anomaly represents a detected statistical deviation in traffic or routing behavior.
type Anomaly struct {
	Type      string    `json:"type"` // "traffic_spike", "error_rate_surge", "latency_degradation", "ai_fallback_surge"
	Severity  string    `json:"severity"`
	Value     float64   `json:"value"`
	Baseline  float64   `json:"baseline"`
	ZScore    float64   `json:"z_score"`
	Message   string    `json:"message"`
	Timestamp time.Time `json:"timestamp"`
}

type ewmaTracker struct {
	initialized bool
	alpha       float64
	mean        float64
	variance    float64
	samples     int
}

func (t *ewmaTracker) observe(x float64) (mean, stddev, z float64) {
	if !t.initialized {
		t.initialized = true
		t.mean = x
		t.variance = 1e-6
		t.samples = 1
		return x, 0, 0
	}
	diff := x - t.mean
	stddev = math.Sqrt(math.Max(t.variance, 1e-9))
	if t.samples >= 5 {
		z = diff / stddev
	}
	t.mean = t.mean + t.alpha*diff
	t.variance = (1.0-t.alpha)*t.variance + t.alpha*diff*diff
	t.samples++
	return t.mean, stddev, z
}

// TrafficObservation captures aggregate traffic metrics for one interval.
type TrafficObservation struct {
	RequestsPerSec float64
	ErrorRate      float64
	AvgLatencyMs   float64
	FallbackRate   float64
	Timestamp      time.Time
}

// AnomalyDetector tracks EWMA baselines and flags statistical z-score anomalies.
type AnomalyDetector struct {
	zThreshold float64

	mu        sync.Mutex
	rps       ewmaTracker
	errRate   ewmaTracker
	latency   ewmaTracker
	fallback  ewmaTracker
	anomalies []Anomaly
}

// NewAnomalyDetector creates a statistical EWMA/z-score AnomalyDetector.
func NewAnomalyDetector(zThreshold float64) *AnomalyDetector {
	if zThreshold <= 0 {
		zThreshold = 3.0
	}
	return &AnomalyDetector{
		zThreshold: zThreshold,
		rps:        ewmaTracker{alpha: 0.2},
		errRate:    ewmaTracker{alpha: 0.2},
		latency:    ewmaTracker{alpha: 0.2},
		fallback:   ewmaTracker{alpha: 0.2},
	}
}

// Observe updates EWMA baselines and returns any newly detected anomalies.
func (d *AnomalyDetector) Observe(obs TrafficObservation) []Anomaly {
	if obs.Timestamp.IsZero() {
		obs.Timestamp = time.Now().UTC()
	}

	d.mu.Lock()
	defer d.mu.Unlock()

	var detected []Anomaly
	check := func(kind, msg string, val float64, tr *ewmaTracker, minFloor float64) {
		mean, _, z := tr.observe(val)
		if z >= d.zThreshold && val > minFloor {
			sev := "warning"
			if z >= d.zThreshold*1.5 {
				sev = "critical"
			}
			detected = append(detected, Anomaly{
				Type:      kind,
				Severity:  sev,
				Value:     val,
				Baseline:  mean,
				ZScore:    z,
				Message:   msg,
				Timestamp: obs.Timestamp,
			})
		}
	}

	check("traffic_spike", "Request rate exceeded EWMA baseline", obs.RequestsPerSec, &d.rps, 5.0)
	check("error_rate_surge", "Error rate surged above EWMA baseline", obs.ErrorRate, &d.errRate, 0.05)
	check("latency_degradation", "Average latency degraded above EWMA baseline", obs.AvgLatencyMs, &d.latency, 20.0)
	check("ai_fallback_surge", "AI fallback rate surged above EWMA baseline", obs.FallbackRate, &d.fallback, 0.2)

	if len(detected) > 0 {
		d.anomalies = append(d.anomalies, detected...)
		if len(d.anomalies) > 100 {
			d.anomalies = d.anomalies[len(d.anomalies)-100:]
		}
	}
	return detected
}

// ActiveAnomalies returns a copy of recent detected anomalies.
func (d *AnomalyDetector) ActiveAnomalies() []Anomaly {
	d.mu.Lock()
	defer d.mu.Unlock()
	out := make([]Anomaly, len(d.anomalies))
	copy(out, d.anomalies)
	return out
}
