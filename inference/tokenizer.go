package inference

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"os"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// CandidateSchema describes a backend destination passed to the Laya decision model.
type CandidateSchema struct {
	Name        string
	Description string
}

// Tokenizer implements a pure-Go Byte-Level BPE tokenizer compatible with
// HuggingFace tokenizer.json (used by ModernBERT / laya-typed-decisions).
type Tokenizer struct {
	vocab       map[string]int64
	addedTokens map[string]int64
	merges      map[mergePair]int
	byteToRune  [256]rune

	clsID  int64
	sepID  int64
	padID  int64
	maskID int64
	unkID  int64

	cacheMu sync.RWMutex
	cache   map[string][]int64
}

type mergePair struct {
	a string
	b string
}

type hfTokenizerJSON struct {
	AddedTokens []struct {
		ID      int64  `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	} `json:"added_tokens"`
	Model struct {
		Type   string            `json:"type"`
		Vocab  map[string]int64  `json:"vocab"`
		Merges []json.RawMessage `json:"merges"`
	} `json:"model"`
}

// LoadTokenizer loads a HuggingFace tokenizer.json file.
func LoadTokenizer(path string) (*Tokenizer, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read tokenizer %q: %w", path, err)
	}
	var raw hfTokenizerJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse tokenizer %q: %w", path, err)
	}
	if len(raw.Model.Vocab) == 0 {
		return nil, fmt.Errorf("tokenizer %q has empty vocab", path)
	}

	t := &Tokenizer{
		vocab:       raw.Model.Vocab,
		addedTokens: make(map[string]int64, len(raw.AddedTokens)),
		merges:      make(map[mergePair]int, len(raw.Model.Merges)),
		cache:       make(map[string][]int64, 4096),
	}
	t.initByteToRune()

	for _, at := range raw.AddedTokens {
		t.addedTokens[at.Content] = at.ID
		if _, ok := t.vocab[at.Content]; !ok {
			t.vocab[at.Content] = at.ID
		}
	}

	for rank, m := range raw.Model.Merges {
		var pair []string
		if err := json.Unmarshal(m, &pair); err == nil && len(pair) == 2 {
			t.merges[mergePair{pair[0], pair[1]}] = rank
			continue
		}
		var line string
		if err := json.Unmarshal(m, &line); err == nil {
			parts := strings.SplitN(line, " ", 2)
			if len(parts) == 2 {
				t.merges[mergePair{parts[0], parts[1]}] = rank
			}
		}
	}

	t.clsID = t.lookupSpecial("[CLS]", 50281)
	t.sepID = t.lookupSpecial("[SEP]", 50282)
	t.padID = t.lookupSpecial("[PAD]", 50283)
	t.maskID = t.lookupSpecial("[MASK]", 50284)
	t.unkID = t.lookupSpecial("[UNK]", 50280)

	return t, nil
}

func (t *Tokenizer) lookupSpecial(tok string, fallback int64) int64 {
	if id, ok := t.addedTokens[tok]; ok {
		return id
	}
	if id, ok := t.vocab[tok]; ok {
		return id
	}
	return fallback
}

func (t *Tokenizer) initByteToRune() {
	var bs []int
	for b := 33; b <= 126; b++ {
		bs = append(bs, b)
	}
	for b := 161; b <= 172; b++ {
		bs = append(bs, b)
	}
	for b := 174; b <= 255; b++ {
		bs = append(bs, b)
	}
	present := make([]bool, 256)
	for _, b := range bs {
		present[b] = true
		t.byteToRune[b] = rune(b)
	}
	n := 0
	for b := 0; b < 256; b++ {
		if !present[b] {
			t.byteToRune[b] = rune(256 + n)
			n++
		}
	}
}

// Encode encodes text into BPE token IDs without adding [CLS]/[SEP].
func (t *Tokenizer) Encode(text string) []int64 {
	if text == "" {
		return nil
	}
	pieces := preTokenizeByteLevel(text)
	out := make([]int64, 0, len(pieces)*2)
	for _, p := range pieces {
		out = append(out, t.encodePiece(p)...)
	}
	return out
}

func (t *Tokenizer) encodePiece(piece string) []int64 {
	if id, ok := t.addedTokens[piece]; ok {
		return []int64{id}
	}

	// Convert UTF-8 bytes of piece to GPT-2 byte-level unicode string.
	var sb strings.Builder
	sb.Grow(len(piece) * 2)
	for i := 0; i < len(piece); i++ {
		sb.WriteRune(t.byteToRune[piece[i]])
	}
	token := sb.String()

	t.cacheMu.RLock()
	if cached, ok := t.cache[token]; ok {
		t.cacheMu.RUnlock()
		return cached
	}
	t.cacheMu.RUnlock()

	word := make([]string, 0, len(token))
	for _, r := range token {
		word = append(word, string(r))
	}

	for len(word) > 1 {
		bestRank := math.MaxInt
		bestIdx := -1
		for i := 0; i < len(word)-1; i++ {
			if rank, ok := t.merges[mergePair{word[i], word[i+1]}]; ok && rank < bestRank {
				bestRank = rank
				bestIdx = i
			}
		}
		if bestIdx == -1 {
			break
		}
		merged := word[bestIdx] + word[bestIdx+1]
		next := make([]string, 0, len(word)-1)
		i := 0
		for i < len(word) {
			if i < len(word)-1 && word[i] == word[bestIdx] && word[i+1] == word[bestIdx+1] {
				next = append(next, merged)
				i += 2
			} else {
				next = append(next, word[i])
				i++
			}
		}
		word = next
	}

	ids := make([]int64, 0, len(word))
	for _, sub := range word {
		if id, ok := t.vocab[sub]; ok {
			ids = append(ids, id)
		} else {
			ids = append(ids, t.unkID)
		}
	}

	t.cacheMu.Lock()
	if len(t.cache) >= 8192 {
		// Simple bounded reset to avoid unbounded memory growth.
		t.cache = make(map[string][]int64, 4096)
	}
	t.cache[token] = ids
	t.cacheMu.Unlock()

	return ids
}

// preTokenizeByteLevel approximates HuggingFace GPT-2 ByteLevel regex splitting
// (`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`).
func preTokenizeByteLevel(s string) []string {
	var tokens []string
	i := 0
	for i < len(s) {
		r, w := utf8.DecodeRuneInString(s[i:])
		// Check contractions when preceded or starting at apostrophe
		if r == '\'' && i+1 < len(s) {
			rest := strings.ToLower(s[i+1:])
			matched := 0
			for _, suf := range []string{"re", "ve", "ll", "s", "t", "m", "d"} {
				if strings.HasPrefix(rest, suf) {
					matched = 1 + len(suf)
					break
				}
			}
			if matched > 0 {
				tokens = append(tokens, s[i:i+matched])
				i += matched
				continue
			}
		}

		// Optional single leading space attached to letters/digits/punct
		start := i
		if r == ' ' && i+w < len(s) {
			nextR, _ := utf8.DecodeRuneInString(s[i+w:])
			if !unicode.IsSpace(nextR) {
				i += w
				r = nextR
			}
		}

		if unicode.IsLetter(r) {
			for i < len(s) {
				nr, nw := utf8.DecodeRuneInString(s[i:])
				if !unicode.IsLetter(nr) {
					break
				}
				i += nw
			}
			tokens = append(tokens, s[start:i])
			continue
		}

		if unicode.IsNumber(r) {
			for i < len(s) {
				nr, nw := utf8.DecodeRuneInString(s[i:])
				if !unicode.IsNumber(nr) {
					break
				}
				i += nw
			}
			tokens = append(tokens, s[start:i])
			continue
		}

		if unicode.IsSpace(r) {
			for i < len(s) {
				nr, nw := utf8.DecodeRuneInString(s[i:])
				if !unicode.IsSpace(nr) {
					break
				}
				i += nw
			}
			tokens = append(tokens, s[start:i])
			continue
		}

		for i < len(s) {
			nr, nw := utf8.DecodeRuneInString(s[i:])
			if unicode.IsSpace(nr) || unicode.IsLetter(nr) || unicode.IsNumber(nr) {
				break
			}
			i += nw
		}
		tokens = append(tokens, s[start:i])
	}
	return tokens
}

// LayaSequence holds tokenized inputs formatted for the Laya DecisionModel ONNX graph.
type LayaSequence struct {
	InputIDs      []int64
	AttentionMask []int64
	MarkerPos     []int64
	MarkerMask    []int64
}

// BuildLayaSequence constructs the `[CLS] choice question: ... [SEP] [MASK] opt0 ... [SEP] state [SEP]`
// sequence expected by `laya-typed-decisions`.
func BuildLayaSequence(tok *Tokenizer, req *http.Request, candidates []CandidateSchema, maxLen, headMaxLen int) LayaSequence {
	if maxLen <= 0 {
		maxLen = 512
	}
	if headMaxLen <= 0 {
		headMaxLen = 256
	}

	headIDs := tok.Encode("choice question: Route HTTP request to upstream backend")

	optIDs := make([][]int64, 0, len(candidates))
	totalOptLen := 0
	for _, c := range candidates {
		label := c.Name
		if c.Description != "" {
			label = c.Name + ": " + c.Description
		}
		label = strings.ReplaceAll(label, "[MASK]", " ")
		enc := tok.Encode(" " + label)
		if len(enc) > 48 {
			enc = enc[:48]
		}
		opt := make([]int64, 1+len(enc))
		opt[0] = tok.maskID
		copy(opt[1:], enc)
		optIDs = append(optIDs, opt)
		totalOptLen += len(opt)
	}

	optBudget := headMaxLen - totalOptLen
	if optBudget < 16 && len(optIDs) > 0 {
		per := (headMaxLen - 16) / len(optIDs)
		if per < 4 {
			per = 4
		}
		totalOptLen = 0
		for i := range optIDs {
			if len(optIDs[i]) > per {
				optIDs[i] = optIDs[i][:per]
			}
			totalOptLen += len(optIDs[i])
		}
		optBudget = headMaxLen - totalOptLen
	}
	if optBudget < 8 {
		optBudget = 8
	}
	if len(headIDs) > optBudget {
		headIDs = headIDs[:optBudget]
	}

	ids := make([]int64, 0, maxLen)
	ids = append(ids, tok.clsID)
	ids = append(ids, headIDs...)
	ids = append(ids, tok.sepID)

	markers := make([]int64, 0, len(optIDs))
	for _, o := range optIDs {
		markers = append(markers, int64(len(ids)))
		ids = append(ids, o...)
	}
	ids = append(ids, tok.sepID)

	stateStr := formatHTTPState(req)
	stateStr = strings.ReplaceAll(stateStr, "[MASK]", " ")
	stateIDs := tok.Encode(stateStr)
	room := maxLen - len(ids) - 1
	if room < 0 {
		room = 0
	}
	if len(stateIDs) > room {
		stateIDs = stateIDs[:room]
	}
	ids = append(ids, stateIDs...)
	ids = append(ids, tok.sepID)

	if len(ids) > maxLen {
		ids = ids[:maxLen]
	}

	attMask := make([]int64, len(ids))
	for i := range attMask {
		attMask[i] = 1
	}

	markerMask := make([]int64, len(markers))
	validMarkers := markers[:0]
	for _, m := range markers {
		if int(m) < len(ids) {
			validMarkers = append(validMarkers, m)
		}
	}
	for i := range validMarkers {
		markerMask[i] = 1
	}

	return LayaSequence{
		InputIDs:      ids,
		AttentionMask: attMask,
		MarkerPos:     validMarkers,
		MarkerMask:    markerMask[:len(validMarkers)],
	}
}

func formatHTTPState(r *http.Request) string {
	cl := r.ContentLength
	if cl < 0 {
		cl = 0
	}
	hasAuth := r.Header.Get("Authorization") != ""
	ua := r.Header.Get("User-Agent")
	if len(ua) > 64 {
		ua = ua[:64]
	}
	path := r.URL.Path
	if len(path) > 128 {
		path = path[:128]
	}
	return fmt.Sprintf("method=%s path=%s content_length=%d auth=%t query_count=%d ua=%s",
		r.Method, path, cl, hasAuth, len(r.URL.Query()), ua)
}
