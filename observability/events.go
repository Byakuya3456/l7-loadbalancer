package observability

import (
	"encoding/json"
	"io"
	"os"
	"sync"
	"time"
)

// AuditEvent represents a structured JSON operational or security audit record.
type AuditEvent struct {
	Timestamp time.Time         `json:"ts"`
	Category  string            `json:"category"` // "admin", "security", "lifecycle", "discovery", "intelligence"
	Action    string            `json:"action"`
	Actor     string            `json:"actor,omitempty"`
	Target    string            `json:"target,omitempty"`
	Outcome   string            `json:"outcome"`
	Detail    string            `json:"detail,omitempty"`
	Metadata  map[string]string `json:"metadata,omitempty"`
}

// EventLogger writes structured JSON audit events safely across goroutines.
type EventLogger struct {
	mu  sync.Mutex
	out io.Writer
}

// NewEventLogger constructs a structured JSON EventLogger (defaults to os.Stderr).
func NewEventLogger(w io.Writer) *EventLogger {
	if w == nil {
		w = os.Stderr
	}
	return &EventLogger{out: w}
}

// Log emits an AuditEvent as one JSON line.
func (l *EventLogger) Log(ev AuditEvent) {
	if l == nil {
		return
	}
	if ev.Timestamp.IsZero() {
		ev.Timestamp = time.Now().UTC()
	}
	b, err := json.Marshal(ev)
	if err != nil {
		return
	}
	b = append(b, '\n')
	l.mu.Lock()
	_, _ = l.out.Write(b)
	l.mu.Unlock()
}
