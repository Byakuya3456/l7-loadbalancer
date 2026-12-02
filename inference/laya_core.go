package inference

import (
	"container/list"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"log"
	"math"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/l7-loadbalancer/config"
)

// ────────────────────────────────────────────────
// Request Feature Encoding (Legacy 64-float & Mock)
// ────────────────────────────────────────────────

const MaxTokenLen = 64

type schemaMode int

const (
	schemaLegacy64 schemaMode = iota
	schemaTransformer
)

var (
	// featurePool drastically reduces GC pressure by recycling the 64-float arrays.
	featurePool = sync.Pool{
		New: func() interface{} {
			v := make([]float32, MaxTokenLen)
			return &v
		},
	}
)

// GetFeatureVector retrieves a recycled float32 slice from the sync.Pool.
func GetFeatureVector() *[]float32 {
	return featurePool.Get().(*[]float32)
}

// PutFeatureVector returns a used slice to the sync.Pool.
func PutFeatureVector(vec *[]float32) {
	for i := range *vec {
		(*vec)[i] = 0
	}
	featurePool.Put(vec)
}

// EncodeRequest encodes HTTP request metadata into a 64-float feature vector.
func EncodeRequest(r *http.Request) *[]float32 {
	vecPtr := GetFeatureVector()
	vec := *vecPtr
	switch r.Method {
	case http.MethodGet:
		vec[0] = 1
	case http.MethodPost:
		vec[0] = 2
	case http.MethodPut:
		vec[0] = 3
	case http.MethodDelete:
		vec[0] = 4
	case http.MethodPatch:
		vec[0] = 5
	default:
		vec[0] = 0
	}
	cl := float64(r.ContentLength)
	if cl < 0 {
		cl = 0
	}
	vec[1] = float32(math.Min(math.Log2(1+cl)/30.0, 1.0))

	if r.Header.Get("Authorization") != "" {
		vec[2] = 1.0
	}

	pathStr := r.URL.Path
	vec[3] = float32(math.Min(float64(len(pathStr))/512.0, 1.0))

	ip := strings.Split(r.RemoteAddr, ":")[0]
	vec[4] = float32(fnv1a(ip)%256) / 255.0

	ua := r.Header.Get("User-Agent")
	vec[5] = float32(fnv1a(ua)%256) / 255.0

	queries := r.URL.Query()
	vec[6] = float32(math.Min(float64(len(queries))/20.0, 1.0))

	var segments []string
	if pathTrimmed := strings.Trim(pathStr, "/"); pathTrimmed != "" {
		segments = strings.Split(pathTrimmed, "/")
	}
	for k := range queries {
		segments = append(segments, k)
	}

	idx := 7
	for _, seg := range segments {
		if idx >= MaxTokenLen {
			break
		}
		h := fnv1a(seg)
		vec[idx] = float32(h%256) / 255.0
		idx++
	}
	return vecPtr
}

func fnv1a(s string) uint32 {
	const offset32 = uint32(2166136261)
	const prime32 = uint32(16777619)
	h := offset32
	for i := 0; i < len(s); i++ {
		h ^= uint32(s[i])
		h *= prime32
	}
	return h
}

// ────────────────────────────────────────────────
// Bounded LRU Inference Cache
// ────────────────────────────────────────────────

type cacheEntry struct {
	key    [32]byte
	logits []float32
	expiry time.Time
}

type boundedInferenceCache struct {
	mu      sync.Mutex
	maxSize int
	ttl     time.Duration
	entries map[[32]byte]*list.Element
	lru     *list.List
}

func newBoundedInferenceCache(maxSize int, ttl time.Duration) *boundedInferenceCache {
	if maxSize <= 0 {
		maxSize = 4096
	}
	if ttl <= 0 {
		ttl = 10 * time.Second
	}
	return &boundedInferenceCache{
		maxSize: maxSize,
		ttl:     ttl,
		entries: make(map[[32]byte]*list.Element, maxSize),
		lru:     list.New(),
	}
}

func (c *boundedInferenceCache) get(key [32]byte) ([]float32, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	elem, ok := c.entries[key]
	if !ok {
		return nil, false
	}
	ent := elem.Value.(*cacheEntry)
	if time.Now().After(ent.expiry) {
		c.lru.Remove(elem)
		delete(c.entries, key)
		return nil, false
	}
	c.lru.MoveToFront(elem)
	out := make([]float32, len(ent.logits))
	copy(out, ent.logits)
	return out, true
}

func (c *boundedInferenceCache) put(key [32]byte, logits []float32) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if elem, ok := c.entries[key]; ok {
		ent := elem.Value.(*cacheEntry)
		ent.logits = append([]float32(nil), logits...)
		ent.expiry = time.Now().Add(c.ttl)
		c.lru.MoveToFront(elem)
		return
	}
	if c.lru.Len() >= c.maxSize {
		oldest := c.lru.Back()
		if oldest != nil {
			c.lru.Remove(oldest)
			delete(c.entries, oldest.Value.(*cacheEntry).key)
		}
	}
	ent := &cacheEntry{
		key:    key,
		logits: append([]float32(nil), logits...),
		expiry: time.Now().Add(c.ttl),
	}
	elem := c.lru.PushFront(ent)
	c.entries[key] = elem
}

func hashFloatFeatures(features []float32, numOutputs int) [32]byte {
	h := sha256.New()
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], uint32(numOutputs))
	_, _ = h.Write(buf[:])
	for _, v := range features {
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
		_, _ = h.Write(buf[:])
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

func hashRequestCandidates(r *http.Request, candidates []CandidateSchema) [32]byte {
	h := sha256.New()
	_, _ = h.Write([]byte(r.Method))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(r.URL.Path))
	_, _ = h.Write([]byte{0})
	if r.Header.Get("Authorization") != "" {
		_, _ = h.Write([]byte{1})
	} else {
		_, _ = h.Write([]byte{0})
	}
	var buf [8]byte
	cl := r.ContentLength
	if cl < 0 {
		cl = 0
	}
	// Bucket content length by log2 so similar payload sizes reuse cache safely.
	bucket := uint64(0)
	if cl > 0 {
		bucket = uint64(math.Log2(1 + float64(cl)))
	}
	binary.LittleEndian.PutUint64(buf[:], bucket)
	_, _ = h.Write(buf[:])
	for _, c := range candidates {
		_, _ = h.Write([]byte(c.Name))
		_, _ = h.Write([]byte{0})
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

// ────────────────────────────────────────────────
// Calibrated Softmax
// ────────────────────────────────────────────────

// CalibratedSoftmax applies temperature scaling and softmax over logits.
func CalibratedSoftmax(logits []float32, temperature float64) (probs []float32, topIdx int, topProb float64) {
	n := len(logits)
	if n == 0 {
		return nil, -1, 0
	}
	if temperature <= 0 {
		temperature = 1.0
	}

	probs = make([]float32, n)
	maxLogit := float64(logits[0])
	for i := 1; i < n; i++ {
		if v := float64(logits[i]); v > maxLogit {
			maxLogit = v
		}
	}
	var sumExp float64
	for i := 0; i < n; i++ {
		scaled := (float64(logits[i]) - maxLogit) / temperature
		e := math.Exp(scaled)
		probs[i] = float32(e)
		sumExp += e
	}
	topIdx = 0
	topProb = 0
	for i := 0; i < n; i++ {
		p := float64(probs[i]) / sumExp
		probs[i] = float32(p)
		if p > topProb {
			topProb = p
			topIdx = i
		}
	}
	return probs, topIdx, topProb
}

// ────────────────────────────────────────────────
// Inference Worker Pool & Engine
// ────────────────────────────────────────────────

// InferenceRequest represents one bounded worker-pool job.
type InferenceRequest struct {
	Features   []float32
	Sequence   *LayaSequence
	NumOutputs int
	Result     chan<- InferenceResult
}

// InferenceResult holds the logits produced by a worker.
type InferenceResult struct {
	Logits []float32
	Err    error
}

// LayaEngine wraps the ONNX Runtime session pool (real transformer or legacy 64-float)
// and deterministic mock fallback.
type LayaEngine struct {
	cfg         *config.Config
	numBackends int
	reqCh       chan InferenceRequest
	stopCh      chan struct{}
	wg          sync.WaitGroup
	closeOnce   sync.Once

	ortInitialized bool
	useMock        bool
	schema         schemaMode
	tokenizer      *Tokenizer
	cache          *boundedInferenceCache
	ort            *ortPool
}

// NewLayaEngine initializes the inference engine and starts the bounded worker pool.
func NewLayaEngine(cfg *config.Config, numBackends int) (*LayaEngine, error) {
	if cfg == nil {
		cfg = config.DefaultConfig()
	}
	if numBackends < 1 {
		numBackends = 1
	}

	workers := cfg.InferenceWorkers
	if workers < 1 {
		workers = 1
	}

	e := &LayaEngine{
		cfg:         cfg,
		numBackends: numBackends,
		reqCh:       make(chan InferenceRequest, workers*4),
		stopCh:      make(chan struct{}),
		cache:       newBoundedInferenceCache(cfg.InferenceCacheSize, cfg.InferenceCacheTTL),
	}

	if !cfg.EnableAIRouting {
		e.useMock = true
		e.startWorkers(workers)
		return e, nil
	}

	if err := e.initORT(); err != nil {
		log.Printf("[laya] WARN: ONNX init failed (%v), falling back to mock inference", err)
		e.useMock = true
	} else if e.schema == schemaTransformer {
		tokPath := cfg.TokenizerPath
		if tokPath == "" {
			tokPath = "laya-typed-decisions/tokenizer/tokenizer.json"
		}
		tok, err := LoadTokenizer(tokPath)
		if err != nil {
			log.Printf("[laya] WARN: tokenizer load failed (%v), falling back to mock inference", err)
			e.cleanupORT()
			e.ortInitialized = false
			e.useMock = true
		} else {
			e.tokenizer = tok
		}
	}

	e.startWorkers(workers)
	return e, nil
}

func (e *LayaEngine) startWorkers(workers int) {
	for i := 0; i < workers; i++ {
		e.wg.Add(1)
		go e.worker(i)
	}
}

func (e *LayaEngine) worker(_ int) {
	defer e.wg.Done()
	for {
		select {
		case req := <-e.reqCh:
			var res InferenceResult
			switch {
			case e.useMock:
				res = e.mockInfer(req.Features, req.NumOutputs)
			case e.schema == schemaTransformer && req.Sequence != nil:
				res = e.ortInferTransformer(req.Sequence)
			default:
				res = e.ortInfer(req.Features)
			}
			req.Result <- res
		case <-e.stopCh:
			return
		}
	}
}

func (e *LayaEngine) mockInfer(features []float32, numOutputs int) InferenceResult {
	if numOutputs <= 0 {
		numOutputs = e.numBackends
	}
	logits := make([]float32, numOutputs)
	if len(features) < 2 {
		return InferenceResult{Logits: logits}
	}
	methodCode := features[0]
	contentWeight := features[1]

	switch {
	case methodCode >= 4:
		if numOutputs >= 3 {
			logits[2] = 3.0
		} else if numOutputs >= 1 {
			logits[0] = 3.0
		}
	case contentWeight > 0.5:
		logits[0] = 3.0
	default:
		if numOutputs >= 2 {
			logits[1] = 3.0
		}
	}
	return InferenceResult{Logits: logits}
}

// Infer runs legacy 64-float feature inference through the bounded worker pool.
func (e *LayaEngine) Infer(ctx context.Context, features []float32) ([]float32, error) {
	return e.inferWithCount(ctx, features, e.numBackends)
}

func (e *LayaEngine) inferWithCount(ctx context.Context, features []float32, numOutputs int) ([]float32, error) {
	key := hashFloatFeatures(features, numOutputs)
	if cached, ok := e.cache.get(key); ok {
		return cached, nil
	}

	resultCh := make(chan InferenceResult, 1)
	req := InferenceRequest{Features: features, NumOutputs: numOutputs, Result: resultCh}
	logits, err := e.submitAndWait(ctx, req, resultCh)
	if err == nil && len(logits) == numOutputs {
		e.cache.put(key, logits)
	}
	return logits, err
}

// InferCandidates runs AI inference for a candidate slice (at most 15 backends).
// When the real Laya transformer ONNX model is loaded, it tokenizes the request
// against the candidate schemas; otherwise it uses the 64-float / mock path.
func (e *LayaEngine) InferCandidates(ctx context.Context, r *http.Request, candidates []CandidateSchema) ([]float32, error) {
	if len(candidates) == 0 {
		return nil, fmt.Errorf("no candidate backends provided")
	}

	if !e.useMock && e.schema == schemaTransformer && e.tokenizer != nil {
		key := hashRequestCandidates(r, candidates)
		if cached, ok := e.cache.get(key); ok && len(cached) == len(candidates) {
			return cached, nil
		}

		seq := BuildLayaSequence(e.tokenizer, r, candidates, e.cfg.MaxSeqLen, e.cfg.HeadMaxLen)
		resultCh := make(chan InferenceResult, 1)
		req := InferenceRequest{Sequence: &seq, NumOutputs: len(candidates), Result: resultCh}
		logits, err := e.submitAndWait(ctx, req, resultCh)
		if err == nil && len(logits) == len(candidates) {
			e.cache.put(key, logits)
		}
		return logits, err
	}

	featuresPtr := EncodeRequest(r)
	defer PutFeatureVector(featuresPtr)
	return e.inferWithCount(ctx, *featuresPtr, len(candidates))
}

func (e *LayaEngine) submitAndWait(ctx context.Context, req InferenceRequest, resultCh <-chan InferenceResult) ([]float32, error) {
	timeout := e.cfg.InferenceTimeout
	if timeout <= 0 {
		timeout = 10 * time.Millisecond
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()

	select {
	case e.reqCh <- req:
	case <-e.stopCh:
		return nil, fmt.Errorf("inference engine shut down")
	case <-timer.C:
		return nil, fmt.Errorf("inference worker pool saturated")
	case <-ctx.Done():
		return nil, fmt.Errorf("request context canceled: %w", ctx.Err())
	}

	select {
	case res := <-resultCh:
		if e.cfg.DebugInference && res.Err == nil {
			log.Printf("[laya-debug] logits=%v", res.Logits)
		}
		return res.Logits, res.Err
	case <-e.stopCh:
		return nil, fmt.Errorf("inference engine shut down")
	case <-timer.C:
		return nil, fmt.Errorf("inference result timeout")
	case <-ctx.Done():
		return nil, fmt.Errorf("request context canceled: %w", ctx.Err())
	}
}

// Shutdown stops accepting jobs, waits for workers up to GracefulShutdownTimeout,
// and cleans up ONNX Runtime resources.
func (e *LayaEngine) Shutdown() {
	e.closeOnce.Do(func() {
		close(e.stopCh)

		done := make(chan struct{})
		go func() {
			e.wg.Wait()
			close(done)
		}()

		timeout := e.cfg.GracefulShutdownTimeout
		if timeout <= 0 {
			timeout = 5 * time.Second
		}
		select {
		case <-done:
			e.cleanupORT()
		case <-time.After(timeout):
			log.Printf("[laya] WARN: inference worker shutdown timed out after %s", timeout)
		}
	})
}

// IsMock reports whether the engine is running in deterministic mock mode.
func (e *LayaEngine) IsMock() bool {
	return e.useMock
}
