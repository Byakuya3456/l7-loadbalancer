package intelligence

import (
	"sync"
	"time"

	"github.com/l7-loadbalancer/backend"
)

// CapacityForecast captures current saturation and short-horizon utilization forecast.
type CapacityForecast struct {
	BackendID           string    `json:"backend_id"`
	BackendName         string    `json:"backend_name"`
	Utilization         float64   `json:"utilization"`
	PredictedUtil       float64   `json:"predicted_utilization"`
	HeadroomRatio       float64   `json:"headroom_ratio"`
	Saturated           bool      `json:"saturated"`
	PredictedSaturation bool      `json:"predicted_saturation"`
	Recommendation      string    `json:"recommendation,omitempty"`
	Timestamp           time.Time `json:"timestamp"`
}

type utilHistory struct {
	samples []float64
}

// CapacityPredictor detects backend saturation and projects short-horizon capacity headroom.
type CapacityPredictor struct {
	satThreshold float64

	mu        sync.Mutex
	history   map[string]*utilHistory
	forecasts []CapacityForecast
}

// NewCapacityPredictor builds a CapacityPredictor.
func NewCapacityPredictor(satThreshold float64) *CapacityPredictor {
	if satThreshold <= 0 || satThreshold > 1 {
		satThreshold = 0.85
	}
	return &CapacityPredictor{
		satThreshold: satThreshold,
		history:      make(map[string]*utilHistory),
	}
}

// Evaluate analyzes all non-quarantine backends in snap and updates forecasts.
func (c *CapacityPredictor) Evaluate(snap *backend.BackendSnapshot) []CapacityForecast {
	if snap == nil {
		return nil
	}
	now := time.Now().UTC()

	c.mu.Lock()
	defer c.mu.Unlock()

	out := make([]CapacityForecast, 0, len(snap.All))
	for _, b := range snap.All {
		if b.Name == "quarantine" {
			continue
		}
		util := computeUtilization(b)
		hist, ok := c.history[b.ID]
		if !ok {
			hist = &utilHistory{}
			c.history[b.ID] = hist
		}
		hist.samples = append(hist.samples, util)
		if len(hist.samples) > 12 {
			hist.samples = hist.samples[len(hist.samples)-12:]
		}

		// Simple linear slope over recent window for short-horizon projection
		slope := 0.0
		if len(hist.samples) >= 3 {
			slope = (hist.samples[len(hist.samples)-1] - hist.samples[0]) / float64(len(hist.samples)-1)
		}
		predicted := util + slope*3.0
		if predicted < 0 {
			predicted = 0
		}
		if predicted > 1.0 {
			predicted = 1.0
		}

		saturated := util >= c.satThreshold || b.Telemetry.ErrorRate >= 0.25
		predSat := predicted >= c.satThreshold
		rec := ""
		if saturated {
			rec = "reduce_weight_or_scale_out"
		} else if predSat {
			rec = "approaching_saturation_prepare_scale_out"
		}

		out = append(out, CapacityForecast{
			BackendID:           b.ID,
			BackendName:         b.Name,
			Utilization:         util,
			PredictedUtil:       predicted,
			HeadroomRatio:       1.0 - util,
			Saturated:           saturated,
			PredictedSaturation: predSat,
			Recommendation:      rec,
			Timestamp:           now,
		})
	}
	c.forecasts = out
	return out
}

// LatestForecasts returns the most recent capacity forecasts.
func (c *CapacityPredictor) LatestForecasts() []CapacityForecast {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]CapacityForecast, len(c.forecasts))
	copy(out, c.forecasts)
	return out
}

func computeUtilization(b *backend.Backend) float64 {
	connUtil := 0.0
	if b.Spec.MaxConns > 0 {
		connUtil = float64(b.ActiveConnections()) / float64(b.Spec.MaxConns)
	}
	util := connUtil
	if b.Telemetry.CPUUsage > util {
		util = b.Telemetry.CPUUsage
	}
	if b.Telemetry.MemoryUsage > util {
		util = b.Telemetry.MemoryUsage
	}
	if util > 1.0 {
		util = 1.0
	}
	if util < 0 {
		util = 0
	}
	return util
}
