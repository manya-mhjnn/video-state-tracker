"""
Comprehensive Backend Test Suite for the CCTV Surveillance Video-SLM Application.
Tests all modules EXCEPT training scripts.

NOTE: transformers/peft/bitsandbytes are NOT installed in this venv,
so we test those modules at the syntax/import level only and focus
integration testing on the components that CAN run:
  - SpatialPatchMerger, TemporalModules, MemoryCell
  - CCTVStreamBuffer, CCTVSurveillanceAgent (heuristic mode)
  - VideoQACollator, PromptFormatter
  - MockStream generator
  - Config files
"""
import os
import sys
import time
import tempfile
import traceback
import importlib
import ast

import numpy as np

# ─── Path setup ────────────────────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "cctv_agent_app"))

import torch

# ════════════════════════════════════════════════════════════════════════════
#  TEST TRACKER
# ════════════════════════════════════════════════════════════════════════════
passed, failed, errors, skipped = [], [], [], []

def run_test(name, fn):
    try:
        fn()
        passed.append(name)
        print(f"  ✅  {name}")
    except AssertionError as e:
        failed.append((name, str(e)))
        print(f"  ❌  {name}  →  {e}")
    except Exception as e:
        errors.append((name, traceback.format_exc()))
        print(f"  💥  {name}  →  {type(e).__name__}: {e}")

def skip_test(name, reason):
    skipped.append((name, reason))
    print(f"  ⏭️   {name}  →  SKIPPED: {reason}")


# ════════════════════════════════════════════════════════════════════════════
#  1. SpatialPatchMerger  (src/models/patch_merger.py)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  1 ·  SpatialPatchMerger")
print("═" * 70)

# Import directly to avoid __init__.py chain that pulls in transformers
spec = importlib.util.spec_from_file_location(
    "patch_merger", os.path.join(ROOT, "src", "models", "patch_merger.py"))
patch_merger_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch_merger_mod)
SpatialPatchMerger = patch_merger_mod.SpatialPatchMerger

def test_patch_merger_even_grid():
    pm = SpatialPatchMerger(dim=64)
    x = torch.randn(2, 28, 28, 64)
    out = pm(x)
    assert out.shape == (2, 14, 14, 64), f"Expected (2,14,14,64) got {out.shape}"

def test_patch_merger_odd_grid():
    pm = SpatialPatchMerger(dim=64)
    x = torch.randn(2, 27, 27, 64)   # SigLIP-384 produces 27×27
    out = pm(x)
    assert out.shape == (2, 14, 14, 64), f"Expected (2,14,14,64) got {out.shape}"

def test_patch_merger_single_batch():
    pm = SpatialPatchMerger(dim=128)
    x = torch.randn(1, 6, 6, 128)
    out = pm(x)
    assert out.shape == (1, 3, 3, 128), f"Expected (1,3,3,128) got {out.shape}"

def test_patch_merger_gradient_flow():
    pm = SpatialPatchMerger(dim=64)
    x = torch.randn(1, 4, 4, 64, requires_grad=True)
    out = pm(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None, "Gradient did not flow back through PatchMerger"

def test_patch_merger_param_count():
    pm = SpatialPatchMerger(dim=64)
    # reduction: 64*4 -> 64 (no bias) = 16384, norm: 64 + 64 = 128
    total = sum(p.numel() for p in pm.parameters())
    assert total == 64 * 4 * 64 + 64 + 64, f"Unexpected param count: {total}"

run_test("PatchMerger - even grid (28×28)", test_patch_merger_even_grid)
run_test("PatchMerger - odd grid (27×27, SigLIP-384)", test_patch_merger_odd_grid)
run_test("PatchMerger - single batch", test_patch_merger_single_batch)
run_test("PatchMerger - gradient flow", test_patch_merger_gradient_flow)
run_test("PatchMerger - parameter count", test_patch_merger_param_count)


# ════════════════════════════════════════════════════════════════════════════
#  2. TemporalModules  (src/models/temporal_modules.py)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  2 ·  Temporal Modules")
print("═" * 70)

spec2 = importlib.util.spec_from_file_location(
    "temporal_modules", os.path.join(ROOT, "src", "models", "temporal_modules.py"))
temporal_mod = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(temporal_mod)
ContinuousTimestampEmbedding = temporal_mod.ContinuousTimestampEmbedding
TemporalSelfAttention = temporal_mod.TemporalSelfAttention
MotionTokenFilterStrategyB = temporal_mod.MotionTokenFilterStrategyB

# -- ContinuousTimestampEmbedding --
def test_timestamp_embed_shape():
    te = ContinuousTimestampEmbedding(embed_dim=128, num_frequencies=32)
    ts = torch.linspace(0, 1, 8).unsqueeze(0)
    out = te(ts)
    assert out.shape == (1, 8, 1, 128), f"Expected (1,8,1,128) got {out.shape}"

def test_timestamp_embed_batch():
    te = ContinuousTimestampEmbedding(embed_dim=64)
    ts = torch.rand(4, 10)
    out = te(ts)
    assert out.shape == (4, 10, 1, 64), f"Expected (4,10,1,64) got {out.shape}"

def test_timestamp_embed_different_values():
    te = ContinuousTimestampEmbedding(embed_dim=64)
    ts1 = torch.tensor([[0.0, 0.5, 1.0]])
    ts2 = torch.tensor([[0.1, 0.3, 0.9]])
    out1 = te(ts1)
    out2 = te(ts2)
    assert not torch.allclose(out1, out2), "Different timestamps should produce different embeddings"

def test_timestamp_embed_gradient():
    te = ContinuousTimestampEmbedding(embed_dim=64)
    ts = torch.tensor([[0.0, 0.5, 1.0]], requires_grad=True)
    out = te(ts)
    out.sum().backward()
    assert ts.grad is not None

run_test("TimestampEmbed - output shape", test_timestamp_embed_shape)
run_test("TimestampEmbed - batched input", test_timestamp_embed_batch)
run_test("TimestampEmbed - distinct values", test_timestamp_embed_different_values)
run_test("TimestampEmbed - gradient flow", test_timestamp_embed_gradient)

# -- TemporalSelfAttention --
def test_temporal_attn_shape():
    tsa = TemporalSelfAttention(dim=64, num_heads=4)
    x = torch.randn(2, 8, 49, 64)
    out = tsa(x)
    assert out.shape == x.shape, f"Expected {x.shape} got {out.shape}"

def test_temporal_attn_single_frame():
    tsa = TemporalSelfAttention(dim=64, num_heads=4)
    x = torch.randn(1, 1, 49, 64)
    out = tsa(x)
    assert out.shape == x.shape

def test_temporal_attn_gradient():
    tsa = TemporalSelfAttention(dim=64, num_heads=4)
    x = torch.randn(1, 4, 16, 64, requires_grad=True)
    out = tsa(x)
    out.sum().backward()
    assert x.grad is not None

run_test("TemporalAttn - shape preservation", test_temporal_attn_shape)
run_test("TemporalAttn - single frame edge case", test_temporal_attn_single_frame)
run_test("TemporalAttn - gradient flow", test_temporal_attn_gradient)

# -- MotionTokenFilterStrategyB --
def test_motion_filter_shape():
    mf = MotionTokenFilterStrategyB(motion_keep_ratio=0.25, add_background_summary=True)
    x = torch.randn(2, 8, 196, 64)
    out = mf(x)
    k = max(int(196 * 0.25), 16)
    expected_tokens = 196 + 7 * (k + 1)
    assert out.shape == (2, expected_tokens, 64), f"Expected (2,{expected_tokens},64) got {out.shape}"

def test_motion_filter_no_bg_summary():
    mf = MotionTokenFilterStrategyB(motion_keep_ratio=0.5, add_background_summary=False)
    x = torch.randn(1, 4, 100, 32)
    out = mf(x)
    k = max(int(100 * 0.5), 16)
    expected_tokens = 100 + 3 * k
    assert out.shape == (1, expected_tokens, 32), f"Expected (1,{expected_tokens},32) got {out.shape}"

def test_motion_filter_single_frame():
    mf = MotionTokenFilterStrategyB(motion_keep_ratio=0.25)
    x = torch.randn(1, 1, 50, 64)
    out = mf(x)
    assert out.shape == (1, 50, 64), f"Single frame should return all patches, got {out.shape}"

def test_motion_filter_top_k_correctness():
    mf = MotionTokenFilterStrategyB(motion_keep_ratio=0.5, add_background_summary=False, min_tokens=1)
    B, T, N, D = 1, 2, 4, 8
    x = torch.zeros(B, T, N, D)
    x[0, 1, 2, :] = 10.0  # patch 2 has high motion
    out = mf(x)
    assert out.shape[1] == 4 + 2, f"Expected 6 tokens, got {out.shape[1]}"

def test_motion_filter_min_tokens():
    """When keep_ratio would yield fewer than min_tokens, min_tokens should be used."""
    mf = MotionTokenFilterStrategyB(motion_keep_ratio=0.01, min_tokens=16, add_background_summary=False)
    x = torch.randn(1, 3, 32, 64)
    out = mf(x)
    expected = 32 + 2 * 16  # anchor + 2 × min_tokens
    assert out.shape == (1, expected, 64), f"Expected (1,{expected},64) got {out.shape}"

run_test("MotionFilter - output token count (with bg summary)", test_motion_filter_shape)
run_test("MotionFilter - no background summary", test_motion_filter_no_bg_summary)
run_test("MotionFilter - single frame edge case", test_motion_filter_single_frame)
run_test("MotionFilter - top-K correctness", test_motion_filter_top_k_correctness)
run_test("MotionFilter - min_tokens floor", test_motion_filter_min_tokens)


# ════════════════════════════════════════════════════════════════════════════
#  3. ContinuousVisualMemoryCell  (src/models/memory_cell.py)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  3 ·  ContinuousVisualMemoryCell")
print("═" * 70)

spec3 = importlib.util.spec_from_file_location(
    "memory_cell", os.path.join(ROOT, "src", "models", "memory_cell.py"))
memory_cell_mod = importlib.util.module_from_spec(spec3)
spec3.loader.exec_module(memory_cell_mod)
ContinuousVisualMemoryCell = memory_cell_mod.ContinuousVisualMemoryCell

def test_memory_cell_4d_input():
    mc = ContinuousVisualMemoryCell(hidden_dim=64, num_slots=16, num_heads=4)
    visual = torch.randn(2, 4, 50, 64)
    ts = torch.linspace(0, 1, 4).unsqueeze(0).expand(2, -1)
    out = mc(visual, ts)
    assert out.shape == (2, 16, 64), f"Expected (2,16,64) got {out.shape}"

def test_memory_cell_3d_input():
    mc = ContinuousVisualMemoryCell(hidden_dim=64, num_slots=16, num_heads=4)
    visual = torch.randn(1, 50 + 3 * 20, 64)
    ts = torch.linspace(0, 1, 4).unsqueeze(0)
    out = mc(visual, ts, anchor_tokens=50)
    assert out.shape == (1, 16, 64), f"Expected (1,16,64) got {out.shape}"

def test_memory_cell_gradient_flow():
    mc = ContinuousVisualMemoryCell(hidden_dim=64, num_slots=8, num_heads=4)
    visual = torch.randn(1, 2, 20, 64, requires_grad=True)
    ts = torch.tensor([[0.0, 1.0]])
    out = mc(visual, ts)
    loss = out.sum()
    loss.backward()
    assert visual.grad is not None, "Gradients must flow back through the memory cell"

def test_memory_cell_init_memory_learnable():
    mc = ContinuousVisualMemoryCell(hidden_dim=32, num_slots=8)
    assert mc.init_memory.requires_grad, "init_memory M_0 should be learnable"
    assert mc.init_memory.shape == (1, 8, 32)

def test_memory_cell_write_step():
    mc = ContinuousVisualMemoryCell(hidden_dim=64, num_slots=8, num_heads=4)
    memory = torch.randn(2, 8, 64)
    frame_tokens = torch.randn(2, 20, 64)
    delta_tau = torch.tensor([0.5, 0.3])
    out = mc.write_step(memory, frame_tokens, delta_tau)
    assert out.shape == (2, 8, 64), f"write_step output shape mismatch: {out.shape}"

def test_memory_cell_deterministic():
    mc = ContinuousVisualMemoryCell(hidden_dim=64, num_slots=8, num_heads=4)
    mc.eval()
    visual = torch.randn(1, 3, 10, 64)
    ts = torch.tensor([[0.0, 0.5, 1.0]])
    out1 = mc(visual, ts)
    out2 = mc(visual, ts)
    assert torch.allclose(out1, out2, atol=1e-5), "Eval-mode MemoryCell should be deterministic"

run_test("MemoryCell - 4D input (B,T,N,D)", test_memory_cell_4d_input)
run_test("MemoryCell - 3D input (B,L,D) with anchor", test_memory_cell_3d_input)
run_test("MemoryCell - gradient flow", test_memory_cell_gradient_flow)
run_test("MemoryCell - init_memory is learnable", test_memory_cell_init_memory_learnable)
run_test("MemoryCell - write_step shape", test_memory_cell_write_step)
run_test("MemoryCell - deterministic in eval mode", test_memory_cell_deterministic)


# ════════════════════════════════════════════════════════════════════════════
#  4. OrthoLoss (from RecurrentVideoSLM, tested standalone)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  4 ·  OrthoLoss (standalone function test)")
print("═" * 70)

import torch.nn.functional as F

def compute_ortho_loss(memory):
    B, K, D = memory.shape
    m_norm = F.normalize(memory, p=2, dim=-1)
    sim_matrix = torch.bmm(m_norm, m_norm.transpose(1, 2))
    identity = torch.eye(K, device=memory.device).unsqueeze(0)
    diff = sim_matrix - identity
    ortho_loss = diff.pow(2).sum(dim=(-1, -2)).mean() / (K * (K - 1))
    return ortho_loss

def test_ortho_loss_identity():
    K, D = 8, 32
    q, _ = torch.linalg.qr(torch.randn(D, K))
    mem = q.T.unsqueeze(0)
    loss = compute_ortho_loss(mem)
    assert loss.item() < 0.01, f"Ortho loss for orthogonal memory should be ~0, got {loss.item():.4f}"

def test_ortho_loss_collapsed():
    K, D = 8, 32
    vec = torch.randn(1, 1, D)
    mem = vec.expand(1, K, D)
    loss = compute_ortho_loss(mem)
    assert loss.item() > 0.5, f"Ortho loss for collapsed memory should be large, got {loss.item():.4f}"

def test_ortho_loss_batched():
    mem = torch.randn(4, 16, 64)
    loss = compute_ortho_loss(mem)
    assert loss.shape == (), "Loss should be a scalar"
    assert loss.item() >= 0.0

run_test("OrthoLoss - near zero for orthogonal memory", test_ortho_loss_identity)
run_test("OrthoLoss - large for collapsed memory", test_ortho_loss_collapsed)
run_test("OrthoLoss - batched computation", test_ortho_loss_batched)


# ════════════════════════════════════════════════════════════════════════════
#  5. PromptFormatter  (src/data/prompt_formatter.py)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  5 ·  Prompt Formatter")
print("═" * 70)

spec5 = importlib.util.spec_from_file_location(
    "prompt_formatter", os.path.join(ROOT, "src", "data", "prompt_formatter.py"))
pf_mod = importlib.util.module_from_spec(spec5)
spec5.loader.exec_module(pf_mod)
format_chatml_prompt = pf_mod.format_chatml_prompt

def test_chatml_contains_markers():
    out = format_chatml_prompt("What happened?")
    assert "<|im_start|>system" in out
    assert "<|im_start|>user" in out
    assert "<|im_start|>assistant" in out
    assert "<|im_end|>" in out

def test_chatml_includes_question():
    q = "Did a vehicle turn right?"
    out = format_chatml_prompt(q)
    assert q in out

def test_chatml_whitespace_strip():
    out = format_chatml_prompt("   spaced question   ")
    assert "spaced question" in out

def test_chatml_ends_with_assistant():
    out = format_chatml_prompt("Test?")
    assert out.strip().endswith("assistant\n") or out.strip().endswith("assistant")

run_test("PromptFormatter - ChatML markers present", test_chatml_contains_markers)
run_test("PromptFormatter - question text included", test_chatml_includes_question)
run_test("PromptFormatter - whitespace stripping", test_chatml_whitespace_strip)
run_test("PromptFormatter - ends with assistant turn", test_chatml_ends_with_assistant)


# ════════════════════════════════════════════════════════════════════════════
#  6. VideoQACollator  (src/data/collator.py)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  6 ·  VideoQACollator")
print("═" * 70)

spec6 = importlib.util.spec_from_file_location(
    "collator", os.path.join(ROOT, "src", "data", "collator.py"))
collator_mod = importlib.util.module_from_spec(spec6)
spec6.loader.exec_module(collator_mod)
VideoQACollator = collator_mod.VideoQACollator

def test_collator_basic():
    collator = VideoQACollator(pad_token_id=0)
    batch = [
        {"video": torch.randn(8, 3, 384, 384), "timestamps": torch.linspace(0, 1, 8),
         "is_valid": True, "prompt": "Q1", "target": "A1", "video_file": "v1.mp4"},
        {"video": torch.randn(8, 3, 384, 384), "timestamps": torch.linspace(0, 1, 8),
         "is_valid": True, "prompt": "Q2", "target": "A2", "video_file": "v2.mp4"},
    ]
    out = collator(batch)
    assert out["video"].shape == (2, 8, 3, 384, 384)
    assert out["timestamps"].shape == (2, 8)
    assert len(out["prompts"]) == 2

def test_collator_with_tokens():
    collator = VideoQACollator(pad_token_id=0)
    batch = [
        {"video": torch.randn(4, 3, 64, 64), "timestamps": torch.linspace(0, 1, 4),
         "is_valid": True, "prompt": "Q", "target": "A", "video_file": "v.mp4",
         "input_ids": torch.tensor([1, 2, 3]),
         "labels": torch.tensor([-100, 2, 3]),
         "attention_mask": torch.tensor([1, 1, 1])},
        {"video": torch.randn(4, 3, 64, 64), "timestamps": torch.linspace(0, 1, 4),
         "is_valid": False, "prompt": "Q2", "target": "A2", "video_file": "v2.mp4",
         "input_ids": torch.tensor([4, 5, 6, 7, 8]),
         "labels": torch.tensor([-100, -100, 6, 7, 8]),
         "attention_mask": torch.tensor([1, 1, 1, 1, 1])},
    ]
    out = collator(batch)
    assert out["input_ids"].shape == (2, 5)
    assert out["labels"].shape == (2, 5)
    # First sample should be padded: last 2 positions should be pad_token_id=0
    assert out["input_ids"][0, -1].item() == 0

def test_collator_empty_batch():
    collator = VideoQACollator(pad_token_id=0)
    out = collator([])
    assert out is None

def test_collator_filters_none():
    collator = VideoQACollator(pad_token_id=0)
    batch = [
        None,
        {"video": torch.randn(4, 3, 64, 64), "timestamps": torch.linspace(0, 1, 4),
         "is_valid": True, "prompt": "Q", "target": "A", "video_file": "v.mp4"},
        None
    ]
    out = collator(batch)
    assert out["video"].shape[0] == 1

run_test("Collator - basic batch stacking", test_collator_basic)
run_test("Collator - token padding", test_collator_with_tokens)
run_test("Collator - empty batch returns None", test_collator_empty_batch)
run_test("Collator - filters out None entries", test_collator_filters_none)


# ════════════════════════════════════════════════════════════════════════════
#  7. CCTVStreamBuffer  (cctv_agent_app/stream_buffer.py)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  7 ·  CCTVStreamBuffer")
print("═" * 70)

from stream_buffer import CCTVStreamBuffer

def test_stream_buffer_init():
    buf = CCTVStreamBuffer(source=0, buffer_duration_sec=10, sample_fps=2.0, image_size=384)
    assert buf.buffer_duration_sec == 10
    assert buf.sample_fps == 2.0
    assert buf.image_size == 384
    assert not buf.is_connected
    assert buf.total_frames_received == 0

def test_stream_buffer_stats_empty():
    buf = CCTVStreamBuffer(source=0)
    stats = buf.get_stats()
    assert stats["is_connected"] == False
    assert stats["buffered_frames"] == 0
    assert stats["buffered_seconds"] == 0.0

def test_stream_buffer_manual_insert():
    buf = CCTVStreamBuffer(source=0, buffer_duration_sec=10, sample_fps=2.0, image_size=64)
    now = time.time()
    for i in range(10):
        t = now - 5.0 + i * 0.5
        tensor_frame = torch.randn(3, 64, 64)
        display_frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        buf.buffer.append((t, tensor_frame, display_frame))

    video_tensor, timestamps, display_frames, (t_start, t_end) = buf.get_sampled_window(
        start_sec_ago=5.0, end_sec_ago=0.0, num_frames=4
    )
    assert video_tensor is not None, "Should return a valid tensor"
    assert video_tensor.shape[0] == 1
    assert video_tensor.shape[1] == 4
    assert timestamps.shape == (1, 4)
    assert len(display_frames) == 4

def test_stream_buffer_sampled_window_insufficient():
    buf = CCTVStreamBuffer(source=0)
    video_tensor, ts, frames, (t0, t1) = buf.get_sampled_window(num_frames=4)
    assert video_tensor is None

def test_stream_buffer_preview_frame():
    buf = CCTVStreamBuffer(source=0)
    assert buf.get_latest_preview_frame() is None
    buf.latest_display_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame = buf.get_latest_preview_frame()
    assert frame is not None
    assert frame.shape == (100, 100, 3)
    # Verify it's a copy (not the same object)
    buf.latest_display_frame[0, 0, 0] = 255
    assert frame[0, 0, 0] == 0, "get_latest_preview_frame should return a copy"

def test_stream_buffer_stats_with_data():
    buf = CCTVStreamBuffer(source=0, buffer_duration_sec=10)
    now = time.time()
    for i in range(5):
        t = now - 2.0 + i * 0.5
        buf.buffer.append((t, torch.zeros(3, 64, 64), np.zeros((64, 64, 3), dtype=np.uint8)))
    stats = buf.get_stats()
    assert stats["buffered_frames"] == 5
    assert abs(stats["buffered_seconds"] - 2.0) < 0.1

def test_stream_buffer_maxlen():
    buf = CCTVStreamBuffer(source=0, buffer_duration_sec=2, sample_fps=2.0)
    # maxlen = 2 * 2 + 10 = 14
    now = time.time()
    for i in range(20):
        buf.buffer.append((now + i, torch.zeros(3, 64, 64), np.zeros((64, 64, 3), dtype=np.uint8)))
    assert len(buf.buffer) <= 14, f"Buffer exceeded maxlen: {len(buf.buffer)}"

def test_stream_buffer_start_stop():
    buf = CCTVStreamBuffer(source="nonexistent_file_12345.mp4", buffer_duration_sec=5)
    buf.start()
    time.sleep(0.5)
    buf.stop()
    assert not buf.running

def test_stream_buffer_timestamp_normalization():
    """Verify that returned timestamps are normalized in [0, 1]."""
    buf = CCTVStreamBuffer(source=0, buffer_duration_sec=10)
    now = time.time()
    for i in range(10):
        t = now - 5.0 + i * 0.5
        buf.buffer.append((t, torch.randn(3, 64, 64), np.zeros((64, 64, 3), dtype=np.uint8)))
    _, timestamps, _, _ = buf.get_sampled_window(num_frames=4)
    assert timestamps is not None
    assert timestamps.min() >= 0.0 and timestamps.max() <= 1.0 + 1e-6

run_test("StreamBuffer - init defaults", test_stream_buffer_init)
run_test("StreamBuffer - empty stats", test_stream_buffer_stats_empty)
run_test("StreamBuffer - manual frame insert + sampled window", test_stream_buffer_manual_insert)
run_test("StreamBuffer - insufficient frames returns None", test_stream_buffer_sampled_window_insufficient)
run_test("StreamBuffer - preview frame (copy semantics)", test_stream_buffer_preview_frame)
run_test("StreamBuffer - stats with data", test_stream_buffer_stats_with_data)
run_test("StreamBuffer - maxlen enforcement", test_stream_buffer_maxlen)
run_test("StreamBuffer - start/stop lifecycle", test_stream_buffer_start_stop)
run_test("StreamBuffer - timestamp normalization [0,1]", test_stream_buffer_timestamp_normalization)


# ════════════════════════════════════════════════════════════════════════════
#  8. CCTVStreamBuffer with real test video
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  8 ·  CCTVStreamBuffer — Real Video File Integration")
print("═" * 70)

TEST_VIDEO = os.path.join(ROOT, "cctv_agent_app", "test_cctv.mp4")

def test_stream_real_video():
    if not os.path.exists(TEST_VIDEO):
        raise AssertionError(f"Test video not found at {TEST_VIDEO}")
    # Verify the video can at least be opened and read with OpenCV
    import cv2
    cap = cv2.VideoCapture(TEST_VIDEO)
    assert cap.isOpened(), f"Cannot open test video: {TEST_VIDEO}"
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert total > 0, "Video has 0 frames"
    ret, frame = cap.read()
    assert ret and frame is not None, "Cannot read first frame"
    assert frame.ndim == 3 and frame.shape[2] == 3
    cap.release()

    # Test buffer integration: manually feed frames from the video
    cap = cv2.VideoCapture(TEST_VIDEO)
    buf = CCTVStreamBuffer(source=TEST_VIDEO, buffer_duration_sec=10, sample_fps=2.0, image_size=64)
    now = time.time()
    for i in range(10):
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor_frame = torch.randn(3, 64, 64)  # simulate transform
        buf.buffer.append((now - 5.0 + i * 0.5, tensor_frame, frame_rgb))
    cap.release()
    buf.is_connected = True

    stats = buf.get_stats()
    assert stats["buffered_frames"] > 0, f"No frames in buffer"
    video_tensor, timestamps, display_frames, _ = buf.get_sampled_window(
        start_sec_ago=5.0, end_sec_ago=0.0, num_frames=4
    )
    assert video_tensor is not None
    assert video_tensor.shape[0] == 1 and video_tensor.shape[1] == 4

run_test("StreamBuffer - real video file ingestion", test_stream_real_video)


# ════════════════════════════════════════════════════════════════════════════
#  9. CCTVSurveillanceAgent  (cctv_agent_app/agent.py)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print("  9 ·  CCTVSurveillanceAgent (Heuristic / Simulation Mode)")
print("═" * 70)

# Patch the agent module to avoid importing from src.inference (needs transformers)
import types
# Create a fake module for the agent's import
agent_path = os.path.join(ROOT, "cctv_agent_app", "agent.py")
with open(agent_path) as f:
    agent_source = f.read()

# We need to mock the src.inference import that happens inside _init_predictor
# The agent already catches the ImportError/Exception gracefully in _init_predictor
# So we can just import it - the import of stream_buffer works, and the src.inference
# import will fail gracefully in _init_predictor.
# But the top-level `from .stream_buffer import CCTVStreamBuffer` uses relative import.
# We already have stream_buffer in sys.path. Let's load agent.py directly.

# Create a module that mimics the agent but with absolute imports
agent_code = agent_source.replace("from .stream_buffer import CCTVStreamBuffer",
                                   "from stream_buffer import CCTVStreamBuffer")
agent_module = types.ModuleType("agent_test")
agent_module.__file__ = agent_path
agent_module.__name__ = "agent_test"
exec(compile(agent_code, agent_path, "exec"), agent_module.__dict__)
CCTVSurveillanceAgent = agent_module.CCTVSurveillanceAgent

def _make_agent_with_buffer():
    buf = CCTVStreamBuffer(source=0, buffer_duration_sec=10, sample_fps=2.0, image_size=64)
    buf.is_connected = True
    now = time.time()
    for i in range(20):
        t = now - 10.0 + i * 0.5
        tensor_frame = torch.randn(3, 64, 64)
        display_frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        buf.buffer.append((t, tensor_frame, display_frame))
    agent = CCTVSurveillanceAgent(stream_buffer=buf, checkpoint_dir=None)
    return agent

def test_agent_init_no_model():
    agent = _make_agent_with_buffer()
    assert not agent.is_model_loaded

def test_agent_camera_telemetry():
    agent = _make_agent_with_buffer()
    res = agent.tool_camera_telemetry()
    assert res["success"]
    assert "ONLINE" in res["summary"]
    assert "Buffer" in res["summary"]

def test_agent_query_recent_window():
    agent = _make_agent_with_buffer()
    res = agent.tool_query_recent_window("Did a car pass?", window_seconds=5.0, num_frames=4)
    assert res["success"], f"Failed: {res.get('error')}"
    assert len(res["frames"]) == 4
    assert isinstance(res["answer"], str) and len(res["answer"]) > 0

def test_agent_temporal_drill_down():
    agent = _make_agent_with_buffer()
    res = agent.tool_temporal_drill_down("What happened?", start_sec_ago=8.0, end_sec_ago=2.0, num_frames=4)
    assert res["success"], f"Failed: {res.get('error')}"

def test_agent_scan_incidents():
    agent = _make_agent_with_buffer()
    res = agent.tool_scan_incidents(incident_type="traffic safety")
    assert res["success"]
    assert isinstance(res["answer"], str)

def test_agent_answer_query_vehicle():
    agent = _make_agent_with_buffer()
    resp = agent.answer_query("Did any vehicle drive by in the last 10 seconds?")
    assert resp["tool_used"] == "tool_query_recent_window"
    assert len(resp["response"]) > 0
    assert isinstance(resp["thought_steps"], list) and len(resp["thought_steps"]) > 0

def test_agent_answer_query_status():
    agent = _make_agent_with_buffer()
    resp = agent.answer_query("Check camera status and health")
    assert resp["tool_used"] == "tool_camera_telemetry"
    assert "ONLINE" in resp["response"]

def test_agent_answer_query_temporal_range():
    agent = _make_agent_with_buffer()
    resp = agent.answer_query("What happened between 2 and 8 seconds ago?")
    assert resp["tool_used"] == "tool_temporal_drill_down"

def test_agent_answer_query_default_window():
    """When no time is specified, default to 15 seconds."""
    agent = _make_agent_with_buffer()
    resp = agent.answer_query("What do you see?")
    assert resp["tool_used"] == "tool_query_recent_window"
    # Thought steps should mention 15 seconds
    assert any("15" in s for s in resp["thought_steps"])

def test_agent_heuristic_car():
    agent = _make_agent_with_buffer()
    frames = [np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(4)]
    result = agent._heuristic_surveillance_analysis("Did a car turn right?", frames)
    assert "vehicle" in result.lower() or "motion" in result.lower()

def test_agent_heuristic_pedestrian():
    agent = _make_agent_with_buffer()
    frames = [np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(4)]
    result = agent._heuristic_surveillance_analysis("Are there any pedestrians?", frames)
    assert "pedestrian" in result.lower() or "scene" in result.lower()

def test_agent_heuristic_incident():
    agent = _make_agent_with_buffer()
    frames = [np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(4)]
    result = agent._heuristic_surveillance_analysis("Any accident or hazard?", frames)
    assert "collision" in result.lower() or "hazard" in result.lower() or "detected" in result.lower()

def test_agent_heuristic_single_frame():
    agent = _make_agent_with_buffer()
    frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
    result = agent._heuristic_surveillance_analysis("What do you see?", frames)
    assert "static" in result.lower()

def test_agent_heuristic_high_motion():
    agent = _make_agent_with_buffer()
    # Create frames with very different pixel values → high motion
    frames = [np.full((64, 64, 3), i * 50, dtype=np.uint8) for i in range(5)]
    result = agent._heuristic_surveillance_analysis("What do you see?", frames)
    assert "activity" in result.lower() or "motion" in result.lower() or "movement" in result.lower()

def test_agent_no_stream_data():
    buf = CCTVStreamBuffer(source=0, buffer_duration_sec=10)
    buf.is_connected = True
    agent = CCTVSurveillanceAgent(stream_buffer=buf, checkpoint_dir=None)
    resp = agent.answer_query("What just happened?")
    assert "⚠️" in resp["response"] or "insufficient" in resp["response"].lower() or "error" in resp.get("response", "").lower()

run_test("Agent - init without model checkpoint", test_agent_init_no_model)
run_test("Agent - camera telemetry tool", test_agent_camera_telemetry)
run_test("Agent - query recent window", test_agent_query_recent_window)
run_test("Agent - temporal drill-down", test_agent_temporal_drill_down)
run_test("Agent - scan incidents", test_agent_scan_incidents)
run_test("Agent - answer_query (vehicle)", test_agent_answer_query_vehicle)
run_test("Agent - answer_query (status/health)", test_agent_answer_query_status)
run_test("Agent - answer_query (temporal range)", test_agent_answer_query_temporal_range)
run_test("Agent - answer_query (default 15s window)", test_agent_answer_query_default_window)
run_test("Agent - heuristic (car keyword)", test_agent_heuristic_car)
run_test("Agent - heuristic (pedestrian keyword)", test_agent_heuristic_pedestrian)
run_test("Agent - heuristic (incident keyword)", test_agent_heuristic_incident)
run_test("Agent - heuristic (single frame)", test_agent_heuristic_single_frame)
run_test("Agent - heuristic (high motion)", test_agent_heuristic_high_motion)
run_test("Agent - empty buffer error handling", test_agent_no_stream_data)


# ════════════════════════════════════════════════════════════════════════════
#  10. mock_stream.py (Synthetic video generation)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print(" 10 ·  Mock Stream Video Generator")
print("═" * 70)

from mock_stream import generate_synthetic_cctv_video
import cv2

def test_mock_stream_generates_video():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "test_gen.mp4")
        generate_synthetic_cctv_video(output_path=out_path, duration_sec=3, fps=10)
        assert os.path.exists(out_path)
        cap = cv2.VideoCapture(out_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        assert total >= 25, f"Expected ~30 frames, got {total}"
        assert w == 640 and h == 480, f"Expected 640×480, got {w}×{h}"

def test_mock_stream_readable_frames():
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "test_read.mp4")
        generate_synthetic_cctv_video(output_path=out_path, duration_sec=2, fps=5)
        cap = cv2.VideoCapture(out_path)
        ret, frame = cap.read()
        cap.release()
        assert ret, "Should be able to read frames"
        assert frame.shape == (480, 640, 3)

run_test("MockStream - generates valid MP4 video", test_mock_stream_generates_video)
run_test("MockStream - frames are readable", test_mock_stream_readable_frames)


# ════════════════════════════════════════════════════════════════════════════
#  11. Config Files Validation
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print(" 11 ·  Configuration Files")
print("═" * 70)

import yaml

def test_config_yaml_valid():
    with open(os.path.join(ROOT, "cctv_agent_app", "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    assert "stream" in cfg and "model" in cfg and "agent" in cfg
    assert cfg["stream"]["sample_fps"] > 0
    assert cfg["stream"]["buffer_duration_sec"] > 0
    assert cfg["model"]["num_slots"] == 64
    assert isinstance(cfg["agent"]["system_prompt"], str)

def test_model_config_yaml():
    with open(os.path.join(ROOT, "configs", "model_config.yaml")) as f:
        cfg = yaml.safe_load(f)
    assert "model" in cfg
    assert "Qwen" in cfg["model"]["slm_model_name"]
    assert "siglip" in cfg["model"]["vision_model_name"]
    assert "lora" in cfg
    assert cfg["lora"]["r"] == 16

def test_train_config_yaml():
    with open(os.path.join(ROOT, "configs", "train_config.yaml")) as f:
        cfg = yaml.safe_load(f)
    assert "data" in cfg and "training" in cfg
    assert cfg["training"]["epochs"] > 0
    assert cfg["training"]["micro_batch_size"] > 0
    assert cfg["data"]["num_frames"] == 8

run_test("Config - cctv_agent_app/config.yaml", test_config_yaml_valid)
run_test("Config - configs/model_config.yaml", test_model_config_yaml)
run_test("Config - configs/train_config.yaml", test_train_config_yaml)


# ════════════════════════════════════════════════════════════════════════════
#  12. Source File Syntax Validation (all .py files parse without errors)
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print(" 12 ·  Source File Syntax Validation")
print("═" * 70)

def _make_syntax_test(filepath):
    def test():
        with open(filepath, "r") as f:
            source = f.read()
        ast.parse(source, filename=filepath)
    return test

src_files = [
    ("src/models/video_slm.py",       "VideoSLM model"),
    ("src/models/vision_encoder.py",   "VisionEncoder"),
    ("src/models/temporal_modules.py", "TemporalModules"),
    ("src/models/memory_cell.py",      "MemoryCell"),
    ("src/models/patch_merger.py",     "PatchMerger"),
    ("src/data/dataset.py",            "Dataset"),
    ("src/data/collator.py",           "Collator"),
    ("src/data/prompt_formatter.py",   "PromptFormatter"),
    ("src/inference/predictor.py",     "Predictor"),
    ("src/training/trainer.py",        "Trainer"),
    ("scripts/train.py",              "train script"),
    ("scripts/eval.py",               "eval script"),
    ("scripts/demo_inference.py",     "demo_inference script"),
    ("cctv_agent_app/app.py",         "Streamlit app"),
    ("cctv_agent_app/agent.py",       "Agent"),
    ("cctv_agent_app/stream_buffer.py","StreamBuffer"),
    ("cctv_agent_app/mock_stream.py", "MockStream"),
]

for rel_path, label in src_files:
    full_path = os.path.join(ROOT, rel_path)
    run_test(f"Syntax - {label} ({rel_path})", _make_syntax_test(full_path))


# ════════════════════════════════════════════════════════════════════════════
#  13. Weights & Checkpoint Integration Tests
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print(" 13 ·  Weights & Checkpoint Integration")
print("═" * 70)

PT_WEIGHTS_FILE = os.path.join(ROOT, "recurrent_vlm_final_weights.pt")
DIR_WEIGHTS_FOLDER = os.path.join(ROOT, "recurrent_vlm_final_weights")

def test_weights_pt_file_exists():
    assert os.path.exists(PT_WEIGHTS_FILE), f"Missing {PT_WEIGHTS_FILE}"
    size_mb = os.path.getsize(PT_WEIGHTS_FILE) / 1024 / 1024
    assert size_mb > 1000, f"Weights file unexpectedly small: {size_mb:.1f} MB"

def test_weights_directory_exists():
    assert os.path.isdir(DIR_WEIGHTS_FOLDER), f"Missing folder {DIR_WEIGHTS_FOLDER}"
    assert os.path.exists(os.path.join(DIR_WEIGHTS_FOLDER, "data.pkl")), "data.pkl missing in weights folder"

def test_weights_config_metadata():
    import zipfile
    assert zipfile.is_zipfile(PT_WEIGHTS_FILE), f"{PT_WEIGHTS_FILE} is not a valid zip archive"
    with zipfile.ZipFile(PT_WEIGHTS_FILE, "r") as zf:
        names = zf.namelist()
        assert any("data.pkl" in n for n in names), "data.pkl not in pt zip archive"
        assert any("data/" in n for n in names), "data/ shards not in pt zip archive"

def test_resolve_checkpoint_path():
    app_py_path = os.path.join(ROOT, "cctv_agent_app", "app.py")
    with open(app_py_path) as f:
        tree = ast.parse(f.read())
    # Verify resolve_checkpoint_path function is defined in app.py
    func_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    assert "resolve_checkpoint_path" in func_names, "resolve_checkpoint_path function missing in app.py"

def test_config_points_to_weights():
    with open(os.path.join(ROOT, "cctv_agent_app", "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    ckpt = cfg["model"].get("checkpoint_dir", "")
    assert "recurrent_vlm_final_weights" in ckpt, f"config.yaml checkpoint_dir should point to recurrent_vlm_final_weights, got {ckpt}"

run_test("Weights - .pt package exists (>1GB)", test_weights_pt_file_exists)
run_test("Weights - directory structure verified", test_weights_directory_exists)
run_test("Weights - valid zip container with tensors", test_weights_config_metadata)
run_test("Weights - app.py resolve_checkpoint_path exists", test_resolve_checkpoint_path)
run_test("Weights - config.yaml points to recurrent_vlm_final_weights", test_config_points_to_weights)


# ════════════════════════════════════════════════════════════════════════════
#  14. End-to-End Live Stream Pipeline & Surveillance Queries
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 70)
print(" 14 ·  End-to-End Live Stream & Surveillance Reasoning")
print("═" * 70)

def test_e2e_video_stream_and_agent_queries():
    test_video = os.path.join(ROOT, "cctv_agent_app", "test_cctv.mp4")
    assert os.path.exists(test_video), f"Missing {test_video}"

    # 1. Initialize and start stream buffer
    buf = CCTVStreamBuffer(source=test_video, buffer_duration_sec=20, sample_fps=2.0)
    buf.start()
    time.sleep(3.5)

    stats = buf.get_stats()
    assert stats["is_connected"], "Buffer failed to connect to test video"
    assert stats["buffered_frames"] >= 4, f"Too few frames buffered: {stats['buffered_frames']}"

    # 2. Initialize Agent
    agent = CCTVSurveillanceAgent(stream_buffer=buf, checkpoint_dir=PT_WEIGHTS_FILE)

    # 3. Test telemetry query
    q1 = agent.answer_query("Check camera status and buffer health")
    assert q1["tool_used"] == "tool_camera_telemetry"
    assert "ONLINE" in q1["response"]

    # 4. Test vehicle query
    q2 = agent.answer_query("Did a vehicle pass in the last 15 seconds?")
    assert q2["tool_used"] == "tool_query_recent_window"
    assert len(q2["thought_steps"]) >= 2
    assert "vehicle" in q2["response"].lower() or "motion" in q2["response"].lower()
    assert len(q2["frames"]) > 0, "Visual evidence frames missing"

    # 5. Test temporal drill-down query
    q3 = agent.answer_query("What happened between 2 and 8 seconds ago?")
    assert q3["tool_used"] == "tool_temporal_drill_down"
    assert len(q3["frames"]) > 0

    # 6. Test safety incident scan
    q4 = agent.answer_query("Scan for traffic anomalies or safety hazards")
    assert "hazard" in q4["response"].lower() or "collision" in q4["response"].lower() or "status" in q4["response"].lower() or "incident" in q4["response"].lower()

    buf.stop()

run_test("E2E - Stream ingestion + multi-tool reasoning pipeline", test_e2e_video_stream_and_agent_queries)
print("\n")
print("╔" + "═" * 68 + "╗")
print("║" + "  BACKEND TEST RESULTS".center(68) + "║")
print("╠" + "═" * 68 + "╣")
print(f"║  ✅ Passed  : {len(passed):>3}".ljust(69) + "║")
print(f"║  ❌ Failed  : {len(failed):>3}".ljust(69) + "║")
print(f"║  💥 Errors  : {len(errors):>3}".ljust(69) + "║")
print(f"║  ⏭️  Skipped : {len(skipped):>3}".ljust(69) + "║")
total = len(passed) + len(failed) + len(errors)
rate = (len(passed) / total * 100) if total else 0
print(f"║  📊 Pass Rate : {rate:.1f}%  ({len(passed)}/{total})".ljust(69) + "║")
print("╚" + "═" * 68 + "╝")

if failed:
    print("\n── Failed Tests ──")
    for name, msg in failed:
        print(f"  ❌ {name}: {msg}")
if errors:
    print("\n── Error Tests ──")
    for name, tb in errors:
        print(f"  💥 {name}:")
        for line in tb.strip().split("\n")[-3:]:
            print(f"      {line}")

sys.exit(1 if (failed or errors) else 0)
