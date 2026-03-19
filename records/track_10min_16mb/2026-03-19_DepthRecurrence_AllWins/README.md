# Depth Recurrence + All Proven Wins

## Summary

This submission combines **depth recurrence** — reusing middle transformer layers for multiple forward passes — with every proven technique from the leaderboard: sliding window evaluation, FP16 tied embeddings, Muon weight decay, overtone spectral initialization, long-context training (seq_len=4096), and aggressive optimizer tuning.

**Key insight:** Depth recurrence gives effectively 14 layers of processing from only 10 physical layers, with zero additional parameters. The middle layers (3-6) are the most general-purpose and benefit most from repeated application. Combined with weight decay that keeps weights quantization-friendly, this should fit within 16MB.

## Techniques

### Novel: Depth Recurrence
- Physical layers 3, 4, 5, 6 each execute **twice** during a forward pass
- This gives 14 effective layers from 10 physical layers (10 + 4 extra passes)
- No additional parameters — the same weights are reused
- Skip connections are computed over the effective layer schedule
- Phase-transition `resid_mix` initialization adapts to the longer effective depth
- Configurable via `RECUR_LAYERS` and `RECUR_PASSES` env vars

### From Current SOTA (notapplica, 1.1748 bpb)
- **Sliding window eval**: stride=64, each token scored with near-full context
- **FP16 tied embeddings**: Avoids int8 quantization of the dual-role embedding matrix
- **10 physical layers** (14 effective with recurrence)
- **Muon weight decay**: 0.02 decoupled WD for better generalization + quantization
- **Overtone spectral init**: SVD power-law spectrum shaping of embeddings
- **Phase-transition resid_mix**: Sigmoid-scheduled initialization across effective depth
- **NTK-aware RoPE**: Dynamic scaling for eval at longer sequence lengths
- **AdamW** for embedding and scalar params (vs Adam in baseline)

### From Seq4096 submission (Spokane Way, 1.2014 bpb)
- **TRAIN_SEQ_LEN=4096**: 4x more context per token, vastly better signal quality
- **TRAIN_BATCH_TOKENS=393,216**: 3/4 batch for more optimizer steps per wall-clock second
- **MUON_MOMENTUM=0.99**: Higher momentum with extended warmup (1500 steps from 0.92)
- **Lower LRs**: MATRIX_LR=0.025, SCALAR_LR=0.025 (tuned for depth recurrence)
- **WARMDOWN_ITERS=3000**: Aggressive warmdown for tighter weight distributions
- **GRAD_CLIP_NORM=1.0**: Stability with deep recurrent forward pass

## Architecture

```
Physical layers: 10 (blocks[0] through blocks[9])
Recurrent layers: 3, 4, 5, 6 (each runs 2x)
Effective depth: 14 layers

Execution schedule: [0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 8, 9]
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                     encoder (7 effective)    decoder (7 effective)

Skip connections bridge encoder ↔ decoder over effective positions.
```

## Hyperparameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| NUM_LAYERS | 10 | Physical layers |
| RECUR_LAYERS | 3,4,5,6 | Middle layers are most general-purpose |
| RECUR_PASSES | 2 | 2x recurrence per recur layer |
| TRAIN_SEQ_LEN | 4096 | 4x context = better signal/token |
| TRAIN_BATCH_TOKENS | 393,216 | More optimizer steps per second |
| MATRIX_LR | 0.025 | Slightly higher than seq4096 (0.020) for recurrence |
| SCALAR_LR | 0.025 | Matched to matrix_lr |
| TIED_EMBED_LR | 0.08 | Between SOTA (0.10) and seq4096 (0.030) |
| MUON_MOMENTUM | 0.99 | High momentum for long-context convergence |
| MUON_WD | 0.02 | Decoupled weight decay |
| WARMDOWN_ITERS | 3000 | Aggressive warmdown for quantization |
| GRAD_CLIP_NORM | 1.0 | Stability with recurrent gradients |
| EVAL_STRIDE | 64 | Sliding window evaluation |

## Expected Performance

- Same physical parameter count as SOTA (10 layers, 512 dim) → fits in 16MB
- Depth recurrence adds ~30% more computation per step (4 extra layer passes)
- But the 14-layer effective depth should improve representational capacity
- Combined with seq4096 training and sliding window eval, targeting sub-1.17 bpb

## Running

```bash
# On 8xH100 (submission track)
RUN_ID=depth_recur_seed1337 SEED=1337 \
torchrun --standalone --nproc_per_node=8 train_gpt.py

# On 1xH100 (testing, will be slower)
RUN_ID=depth_recur_test SEED=1337 MAX_WALLCLOCK_SECONDS=0 \
torchrun --standalone --nproc_per_node=1 train_gpt.py

# Ablation: disable recurrence (baseline comparison)
RECUR_LAYERS="" RECUR_PASSES=1 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```
