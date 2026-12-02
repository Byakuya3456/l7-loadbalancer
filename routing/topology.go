package routing

import (
	"sort"

	"github.com/l7-loadbalancer/backend"
)

// FilterTopology narrows eligible backends according to topology preferences:
// 1. Healthy local-region + local-zone backends with sufficient capacity
// 2. Suitable local-region (low-latency) zones with sufficient capacity
// 3. Global fallback when local capacity is insufficient
// Virtual "quarantine" backends are preserved alongside selected pools for AI WAF.
func FilterTopology(eligible []*backend.Backend, localRegion, localZone string) []*backend.Backend {
	if len(eligible) == 0 || (localRegion == "" && localZone == "") {
		return eligible
	}

	var quarantine []*backend.Backend
	var sameZone []*backend.Backend
	var sameRegion []*backend.Backend

	for _, b := range eligible {
		if b.Name == "quarantine" {
			quarantine = append(quarantine, b)
			continue
		}
		if !backend.HasSufficientCapacity(b) {
			continue
		}
		regionMatch := localRegion == "" || b.Spec.Region == localRegion
		zoneMatch := localZone != "" && b.Spec.Zone == localZone && regionMatch

		if zoneMatch {
			sameZone = append(sameZone, b)
		} else if localRegion != "" && b.Spec.Region == localRegion {
			sameRegion = append(sameRegion, b)
		}
	}

	if len(sameZone) > 0 {
		return append(sameZone, quarantine...)
	}
	if len(sameRegion) > 0 {
		// Prefer lower-latency zones within the local region.
		sort.SliceStable(sameRegion, func(i, j int) bool {
			li, lj := sameRegion[i].Telemetry.AvgLatencyMs, sameRegion[j].Telemetry.AvgLatencyMs
			if li == 0 {
				li = 1e6
			}
			if lj == 0 {
				lj = 1e6
			}
			return li < lj
		})
		return append(sameRegion, quarantine...)
	}
	return eligible
}

// FilterConstraints filters eligible backends by required capabilities and tags.
func FilterConstraints(eligible []*backend.Backend, reqCaps []string, reqTags map[string]string) ([]*backend.Backend, []backend.ExcludedBackend) {
	if len(reqCaps) == 0 && len(reqTags) == 0 {
		return eligible, nil
	}

	out := make([]*backend.Backend, 0, len(eligible))
	var excluded []backend.ExcludedBackend

	for _, b := range eligible {
		if b.Name == "quarantine" {
			out = append(out, b)
			continue
		}
		if !hasAllCapabilities(b.Spec.Capabilities, reqCaps) {
			excluded = append(excluded, backend.ExcludedBackend{
				ID:     b.ID,
				Name:   b.Name,
				Reason: "missing_capability",
			})
			continue
		}
		if !hasAllTags(b.Spec.Tags, reqTags) {
			excluded = append(excluded, backend.ExcludedBackend{
				ID:     b.ID,
				Name:   b.Name,
				Reason: "tag_mismatch",
			})
			continue
		}
		out = append(out, b)
	}
	return out, excluded
}

func hasAllCapabilities(have, want []string) bool {
	if len(want) == 0 {
		return true
	}
	set := make(map[string]struct{}, len(have))
	for _, c := range have {
		set[c] = struct{}{}
	}
	for _, w := range want {
		if _, ok := set[w]; !ok {
			return false
		}
	}
	return true
}

func hasAllTags(have, want map[string]string) bool {
	for k, v := range want {
		if have == nil || have[k] != v {
			return false
		}
	}
	return true
}
