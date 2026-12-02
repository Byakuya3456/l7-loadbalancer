"""Export the real `laya-typed-decisions` ModernBERT-large checkpoint to ONNX
(FP32 + INT8 dynamic quantization), verify numerical parity against PyTorch,
and measure CPU inference latency in ONNX Runtime.
"""

import argparse
import os
import time
from typing import Optional

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer, ModernBertModel


QTYPES = {"choice": 0, "score": 1, "noul": 2}
TRACE_BATCH = 2
INPUT_NAMES = ["input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"]
OUTPUT_NAMES = ["logits", "act_logits"]
DYNAMIC_AXES = {
    "input_ids": {0: "batch_size", 1: "seq_len"},
    "attention_mask": {0: "batch_size", 1: "seq_len"},
    "marker_pos": {0: "batch_size", 1: "num_markers"},
    "marker_mask": {0: "batch_size", 1: "num_markers"},
    "qtype": {0: "batch_size"},
    "logits": {0: "batch_size", 1: "num_markers"},
    "act_logits": {0: "batch_size"},
}


class DynamicMultiheadAttention(nn.MultiheadAttention):
    """MultiheadAttention avoiding static traced sequence-length constants."""

    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None,
        average_attn_weights=True,
        is_causal=False,
    ):
        if (
            need_weights
            or self.in_proj_weight is None
            or self.bias_k is not None
            or self.bias_v is not None
            or (attn_mask is not None and attn_mask.dtype != torch.bool)
        ):
            return super().forward(
                query,
                key,
                value,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                average_attn_weights=average_attn_weights,
                is_causal=is_causal,
            )

        if self.batch_first:
            query, key, value = (
                query.transpose(0, 1),
                key.transpose(0, 1),
                value.transpose(0, 1),
            )

        if query is key is value:
            q, k, v = (
                part.unflatten(-1, (self.num_heads, self.head_dim)).permute(1, 2, 0, 3)
                for part in F.linear(query, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)
            )
        else:
            embed_dim = query.shape[-1]
            wq, wk, wv = self.in_proj_weight.split(embed_dim, dim=0)
            bq, bk, bv = (
                (None, None, None)
                if self.in_proj_bias is None
                else self.in_proj_bias.split(embed_dim, dim=0)
            )
            q, k, v = (
                F.linear(t, w, b).unflatten(-1, (self.num_heads, self.head_dim)).permute(1, 2, 0, 3)
                for t, w, b in ((query, wq, bq), (key, wk, bk), (value, wv, bv))
            )

        mask = None
        if attn_mask is not None:
            mask = ~attn_mask
        if key_padding_mask is not None:
            keep = key_padding_mask[:, None, None, :] == 0
            mask = keep if mask is None else mask & keep

        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=is_causal and mask is None,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn = attn.permute(2, 0, 1, 3).flatten(-2)
        if self.batch_first:
            attn = attn.transpose(0, 1)
        return self.out_proj(attn), None


class LayaDecisionModel(nn.Module):
    """Laya ModernBERT-large encoder + 2-layer typed decision head."""

    def __init__(self, encoder: nn.Module, head_layers: int = 2, n_act: int = 2, dropout: float = 0.0):
        super().__init__()
        self.encoder = encoder
        d = encoder.config.hidden_size
        nhead = max(1, d // 64)
        layer = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True, norm_first=True)
        layer.self_attn = DynamicMultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.head = nn.TransformerEncoder(layer, head_layers, enable_nested_tensor=False) if head_layers > 0 else None
        self.type_emb = nn.Embedding(3, d)
        self.scorer = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.act_head = nn.Sequential(nn.Linear(d + 4, 256), nn.GELU(), nn.Linear(256, n_act))
        self.register_buffer("temperature", torch.ones(3))

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
        marker_mask_bool = marker_mask != 0
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = h + self.type_emb(qtype)[:, None, :]
        if self.head is not None:
            pad = ~attention_mask.bool()
            for layer in self.head.layers:
                h = layer(h, src_key_padding_mask=pad)

        idx = marker_pos.clamp(min=0)[:, :, None].expand(-1, -1, h.size(-1))
        m = torch.gather(h, 1, idx)
        logits = self.scorer(m).squeeze(-1).float()
        logits = logits.masked_fill(~marker_mask_bool, -1e4)

        p = torch.softmax(logits.detach(), -1)
        k = marker_mask_bool.sum(-1).clamp(min=2).float()
        ent = -(p * torch.log(p.clamp_min(1e-9))).sum(-1) / torch.log(k)
        top2 = p.topk(2, -1).values
        feats = torch.stack([top2[:, 0], top2[:, 0] - top2[:, 1], ent, k / 255.0], -1)
        pooled = h[:, 0].float()
        act_input = torch.cat([pooled, feats], -1).to(self.act_head[0].weight.dtype)
        act_logits = self.act_head(act_input).float()
        return logits, act_logits


def load_laya_model(checkpoint_dir: str) -> LayaDecisionModel:
    enc_dir = os.path.join(checkpoint_dir, "encoder")
    cfg = AutoConfig.from_pretrained(enc_dir)
    encoder = ModernBertModel(cfg)
    model = LayaDecisionModel(encoder, head_layers=2, n_act=2, dropout=0.0)

    sd = load_file(os.path.join(checkpoint_dir, "model.safetensors"))
    # Convert fp16/bf16 checkpoint weights to fp32 for CPU ONNX export.
    sd_fp32 = {k: v.float() for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd_fp32, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")
    model.eval()
    return model


def example_inputs(batch: int = TRACE_BATCH, seq_len: int = 32, num_markers: int = 3):
    gen = torch.Generator().manual_seed(0)
    input_ids = torch.randint(100, 1000, (batch, seq_len), generator=gen, dtype=torch.long)
    attention_mask = torch.ones((batch, seq_len), dtype=torch.long)
    marker_pos = torch.arange(1, num_markers + 1, dtype=torch.long).repeat(batch, 1)
    marker_mask = torch.ones((batch, num_markers), dtype=torch.long)
    for row in range(1, batch):
        attention_mask[row, max(1, seq_len - row) :] = 0
        marker_mask[row, -1] = 0
    qtype = torch.arange(batch, dtype=torch.long) % len(QTYPES)
    return input_ids, attention_mask, marker_pos, marker_mask, qtype


def probabilities(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def verify_onnx(model: nn.Module, onnx_path: str, batches=(1, 2, 3), atol: float = 1e-3):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    for b in batches:
        inputs = example_inputs(batch=b, seq_len=48, num_markers=3)
        with torch.no_grad():
            pt_logits, pt_act = model(*inputs)
        feed = {name: t.numpy() for name, t in zip(INPUT_NAMES, inputs)}
        ort_logits, ort_act = sess.run(OUTPUT_NAMES, feed)

        for name, actual, want in (
            ("logits", ort_logits, pt_logits.numpy()),
            ("act_logits", ort_act, pt_act.numpy()),
        ):
            diff = float(np.max(np.abs(probabilities(actual) - probabilities(want))))
            print(f"  [verify] batch={b} {name:10s} max_prob_diff={diff:.2e} (tol={atol:.0e})")
            if diff > atol:
                raise SystemExit(f"Verification failed for {name} at batch={b}: diff={diff} > {atol}")


def benchmark_onnx(onnx_path: str, checkpoint_dir: str, runs: int = 10):
    tok = AutoTokenizer.from_pretrained(os.path.join(checkpoint_dir, "tokenizer"))
    text = (
        "choice question: Route incoming HTTP request to the best upstream backend\n"
        f"{tok.mask_token} gpu_cluster: High-compute nodes for ML APIs\n"
        f"{tok.mask_token} standard_nodes: Standard CRUD instances\n"
        f"{tok.mask_token} quarantine: Block malicious or suspicious requests\n"
        "method=POST path=/api/upload content_length=1048576 auth=true"
    )
    enc = tok(text, return_tensors="np")
    input_ids = enc["input_ids"].astype(np.int64)
    attention_mask = enc["attention_mask"].astype(np.int64)
    markers = np.where(input_ids[0] == tok.mask_token_id)[0].astype(np.int64)[None, :]
    marker_mask = np.ones_like(markers, dtype=np.int64)
    qtype = np.array([0], dtype=np.int64)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    feed = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "marker_pos": markers,
        "marker_mask": marker_mask,
        "qtype": qtype,
    }
    # Warmup
    out_logits, _ = sess.run(OUTPUT_NAMES, feed)
    latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out_logits, _ = sess.run(OUTPUT_NAMES, feed)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    probs = probabilities(out_logits[0])
    print(
        f"  [bench] {os.path.basename(onnx_path)} seq_len={input_ids.shape[1]} "
        f"mean={np.mean(latencies):.1f}ms p50={np.median(latencies):.1f}ms "
        f"probs={np.round(probs, 4).tolist()}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="laya-typed-decisions")
    parser.add_argument("--output", default="models/laya_typed_decisions.onnx")
    parser.add_argument("--quantize", action="store_true", default=True)
    parser.add_argument("--bench-runs", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    print(f"[*] Loading real Laya checkpoint from {args.checkpoint}...")
    model = load_laya_model(args.checkpoint)

    print(f"[*] Exporting FP32 ONNX model to {args.output}...")
    with torch.no_grad():
        torch.onnx.export(
            model,
            example_inputs(),
            args.output,
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            dynamic_axes=DYNAMIC_AXES,
        )
    print("[OK] FP32 export complete. Verifying...")
    verify_onnx(model, args.output, atol=1e-3)

    if args.quantize:
        root, ext = os.path.splitext(args.output)
        int8_path = f"{root}.int8{ext}"
        print(f"[*] Quantizing MatMul weights to INT8 -> {int8_path}...")
        m = onnx.load(args.output, load_external_data=True)
        del m.graph.value_info[:]
        # Save inline/external safely via path when model > 2GB or external data exists
        temp_model = f"{root}.tmp_clean{ext}"
        onnx.save_model(m, temp_model, save_as_external_data=True, location=os.path.basename(temp_model) + ".data")
        quantize_dynamic(
            model_input=temp_model,
            model_output=int8_path,
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
            per_channel=False,
            use_external_data_format=True,
        )
        for p in (temp_model, temp_model + ".data"):
            if os.path.exists(p):
                os.remove(p)
        print("[OK] INT8 quantization complete. Verifying...")
        verify_onnx(model, int8_path, atol=1e-1)
        benchmark_onnx(int8_path, args.checkpoint, runs=args.bench_runs)

    benchmark_onnx(args.output, args.checkpoint, runs=args.bench_runs)


if __name__ == "__main__":
    main()
