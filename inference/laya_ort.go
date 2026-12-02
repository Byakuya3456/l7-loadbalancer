//go:build cgo
// +build cgo

package inference

import (
	"fmt"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

var (
	ortEnvMu   sync.Mutex
	ortEnvRefs int
)

func acquireORTEnv(libPath string) error {
	ortEnvMu.Lock()
	defer ortEnvMu.Unlock()
	if ortEnvRefs == 0 {
		if libPath == "" {
			libPath = "onnxruntime.dll"
		}
		ort.SetSharedLibraryPath(libPath)
		if !ort.IsInitialized() {
			if err := ort.InitializeEnvironment(); err != nil {
				return fmt.Errorf("ort env init: %w", err)
			}
		}
	}
	ortEnvRefs++
	return nil
}

func releaseORTEnv() {
	ortEnvMu.Lock()
	defer ortEnvMu.Unlock()
	if ortEnvRefs > 0 {
		ortEnvRefs--
		if ortEnvRefs == 0 && ort.IsInitialized() {
			_ = ort.DestroyEnvironment()
		}
	}
}

type ortPool struct {
	legacyContexts    chan *ortContext
	transformerPool   chan *ort.DynamicAdvancedSession
	transformerInputs []string
	transformerOutput []string
}

type ortContext struct {
	inputTensor  *ort.Tensor[float32]
	outputTensor *ort.Tensor[float32]
	session      *ort.AdvancedSession
}

func (e *LayaEngine) initORT() error {
	if err := acquireORTEnv(e.cfg.ONNXLibPath); err != nil {
		return err
	}

	inputs, _, err := ort.GetInputOutputInfo(e.cfg.ModelPath)
	if err != nil {
		releaseORTEnv()
		return fmt.Errorf("inspect onnx model %q: %w", e.cfg.ModelPath, err)
	}

	isTransformer := false
	for _, info := range inputs {
		if info.Name == "input_ids" {
			isTransformer = true
			break
		}
	}

	workers := e.cfg.InferenceWorkers
	if workers < 1 {
		workers = 1
	}

	pool := &ortPool{}
	if isTransformer {
		e.schema = schemaTransformer
		pool.transformerInputs = []string{"input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"}
		pool.transformerOutput = []string{"logits", "act_logits"}
		pool.transformerPool = make(chan *ort.DynamicAdvancedSession, workers)
		for i := 0; i < workers; i++ {
			sess, err := ort.NewDynamicAdvancedSession(
				e.cfg.ModelPath,
				pool.transformerInputs,
				pool.transformerOutput,
				nil,
			)
			if err != nil {
				e.destroyPool(pool)
				releaseORTEnv()
				return fmt.Errorf("create dynamic ort session: %w", err)
			}
			pool.transformerPool <- sess
		}
	} else {
		e.schema = schemaLegacy64
		pool.legacyContexts = make(chan *ortContext, workers)
		for i := 0; i < workers; i++ {
			ctx, err := createOrtContext(e)
			if err != nil {
				e.destroyPool(pool)
				releaseORTEnv()
				return fmt.Errorf("failed to create ort context: %w", err)
			}
			pool.legacyContexts <- ctx
		}
	}

	e.ort = pool
	e.ortInitialized = true
	return nil
}

func createOrtContext(e *LayaEngine) (*ortContext, error) {
	inputShape := ort.NewShape(1, int64(MaxTokenLen))
	inputData := make([]float32, MaxTokenLen)
	inputTensor, err := ort.NewTensor(inputShape, inputData)
	if err != nil {
		return nil, fmt.Errorf("input tensor: %w", err)
	}

	outputShape := ort.NewShape(1, int64(e.numBackends))
	outputData := make([]float32, e.numBackends)
	outputTensor, err := ort.NewTensor(outputShape, outputData)
	if err != nil {
		_ = inputTensor.Destroy()
		return nil, fmt.Errorf("output tensor: %w", err)
	}

	session, err := ort.NewAdvancedSession(
		e.cfg.ModelPath,
		[]string{"input"},
		[]string{"output"},
		[]ort.ArbitraryTensor{inputTensor},
		[]ort.ArbitraryTensor{outputTensor},
		nil,
	)
	if err != nil {
		_ = inputTensor.Destroy()
		_ = outputTensor.Destroy()
		return nil, fmt.Errorf("session create: %w", err)
	}

	return &ortContext{
		inputTensor:  inputTensor,
		outputTensor: outputTensor,
		session:      session,
	}, nil
}

func (e *LayaEngine) ortInfer(features []float32) InferenceResult {
	if e.ort == nil || e.ort.legacyContexts == nil {
		return InferenceResult{Err: fmt.Errorf("legacy ORT pool not initialized")}
	}
	ctx := <-e.ort.legacyContexts
	defer func() { e.ort.legacyContexts <- ctx }()

	inData := ctx.inputTensor.GetData()
	copy(inData, features)

	if err := ctx.session.Run(); err != nil {
		return InferenceResult{Err: fmt.Errorf("session run: %w", err)}
	}

	logits := make([]float32, e.numBackends)
	copy(logits, ctx.outputTensor.GetData())
	return InferenceResult{Logits: logits}
}

func (e *LayaEngine) ortInferTransformer(seq *LayaSequence) InferenceResult {
	if e.ort == nil || e.ort.transformerPool == nil {
		return InferenceResult{Err: fmt.Errorf("transformer ORT pool not initialized")}
	}
	sess := <-e.ort.transformerPool
	defer func() { e.ort.transformerPool <- sess }()

	seqLen := int64(len(seq.InputIDs))
	numMarkers := int64(len(seq.MarkerPos))

	inIDs, err := ort.NewTensor(ort.NewShape(1, seqLen), seq.InputIDs)
	if err != nil {
		return InferenceResult{Err: fmt.Errorf("input_ids tensor: %w", err)}
	}
	defer func() { _ = inIDs.Destroy() }()

	attMask, err := ort.NewTensor(ort.NewShape(1, seqLen), seq.AttentionMask)
	if err != nil {
		return InferenceResult{Err: fmt.Errorf("attention_mask tensor: %w", err)}
	}
	defer func() { _ = attMask.Destroy() }()

	mPos, err := ort.NewTensor(ort.NewShape(1, numMarkers), seq.MarkerPos)
	if err != nil {
		return InferenceResult{Err: fmt.Errorf("marker_pos tensor: %w", err)}
	}
	defer func() { _ = mPos.Destroy() }()

	mMask, err := ort.NewTensor(ort.NewShape(1, numMarkers), seq.MarkerMask)
	if err != nil {
		return InferenceResult{Err: fmt.Errorf("marker_mask tensor: %w", err)}
	}
	defer func() { _ = mMask.Destroy() }()

	qtype, err := ort.NewTensor(ort.NewShape(1), []int64{0})
	if err != nil {
		return InferenceResult{Err: fmt.Errorf("qtype tensor: %w", err)}
	}
	defer func() { _ = qtype.Destroy() }()

	outLogits, err := ort.NewEmptyTensor[float32](ort.NewShape(1, numMarkers))
	if err != nil {
		return InferenceResult{Err: fmt.Errorf("logits tensor: %w", err)}
	}
	defer func() { _ = outLogits.Destroy() }()

	outAct, err := ort.NewEmptyTensor[float32](ort.NewShape(1, 2))
	if err != nil {
		return InferenceResult{Err: fmt.Errorf("act_logits tensor: %w", err)}
	}
	defer func() { _ = outAct.Destroy() }()

	inputs := []ort.Value{inIDs, attMask, mPos, mMask, qtype}
	outputs := []ort.Value{outLogits, outAct}
	if err := sess.Run(inputs, outputs); err != nil {
		return InferenceResult{Err: fmt.Errorf("transformer session run: %w", err)}
	}

	logits := make([]float32, numMarkers)
	copy(logits, outLogits.GetData())
	return InferenceResult{Logits: logits}
}

func (e *LayaEngine) destroyPool(pool *ortPool) {
	if pool == nil {
		return
	}
	if pool.legacyContexts != nil {
		close(pool.legacyContexts)
		for ctx := range pool.legacyContexts {
			_ = ctx.session.Destroy()
			_ = ctx.inputTensor.Destroy()
			_ = ctx.outputTensor.Destroy()
		}
	}
	if pool.transformerPool != nil {
		close(pool.transformerPool)
		for sess := range pool.transformerPool {
			_ = sess.Destroy()
		}
	}
}

func (e *LayaEngine) cleanupORT() {
	if e.ortInitialized {
		e.destroyPool(e.ort)
		e.ort = nil
		e.ortInitialized = false
		releaseORTEnv()
	}
}
