# kda-bt16: Two-Stage Triton Kernels for Kimi Delta Attention (KDA) Forward

A compact, two-stage Triton implementation of the KDA (Kimi Delta Attention)
forward pass with `BT=16` chunks, written and tuned for Ascend NPU (910B) but
portable to any Triton backend (CUDA included). It reproduces the numerics of
FLA's production `chunk_kda` path while fusing the pipeline into two kernels.

> Research prototype: forward only, fixed-length sequences, bf16, `K=V=128`,
> MHA (`HV == H`). See [Limitations](#limitations).

## Why two stages at BT=16

The production FLA path serializes 9+ kernels per forward (gate pre-pass,
intra-chunk QK^T / forward-substitution solve / W-U recompute, then a separate
state-propagation kernel), with every intermediate dumped to HBM.

With `BT=16`:

- the intra-chunk solve `A = (I + Akk_lo)^{-1}` is a **16x16 forward
  substitution that fits inside a single kernel** — no inter-kernel
  communication is needed (`NC == 1`), and 16 is the Cube matrix-unit size on
  Ascend;
- the gate/chunk-cumsum, QK^T, solve, and W/U recompute collapse into **K1**
  (one program per `(batch, head, chunk)`);
- the delta-rule state recurrence and output collapse into **K2** with the
  state **resident on-chip** across the whole sequence (no per-chunk state
  round-trips), following the FlashKDA idea.

### Math (mirrors `fla/ops/kda/chunk_fwd.py`)

```
g      = cumsum(lower_bound * sigmoid(exp(A_log) * (g_raw + dt_bias))) * RCP_LN2   # log2 domain
Aqk    = scale * masked_lower(q*exp2(g-mid) @ (k*exp2(mid-g))^T)                  # fp32
A      = (I + Akk_lo)^-1,   Akk_lo = masked_strict_lower(kk^T * beta * exp2(g_s - g_t))
w      = A @ (k * beta * exp2(g)),    u = A @ (v * beta)                          # K1 output
v_new  = u - w @ h                       # h: pre-chunk state
o      = scale * (q*exp2(g)) @ h + Aqk @ v_new
h      = h * exp2(g_last) + (k*exp2(g_last - g))^T @ v_new                        # K2
```

Numerics follow the production path exactly: `Aqk`/`Akk` and the 16x16 solve
are fp32 (`allow_tf32=False`); the K2 state/output dots are bf16 with fp32
accumulation, matching `chunk_gated_delta_rule_fwd_h` / `chunk_gla_fwd_o_gk`.
The l2-norm of q/k and the beta sigmoid are fused into both kernels (in-kernel
`rsqrt`, `eps=1e-6`).

## Results (Ascend 910B3, bf16, min latency across reps)

| shape | proto (BT=16) | FLA chunk64 | FLA chunk32 | speedup vs chunk64 |
|---|---|---|---|---|
| B=2 T=1024 H=4 | **1.19 ms** | 3.85 ms | 3.88 ms | 3.2x |
| B=2 T=4096 H=8 | **5.69 ms** | 9.31 ms | — | 1.6x |
| B=1 T=8192 H=32 | **20.5 ms** | 28.4 ms | — | 1.4x |

Precision (max-abs-diff vs fp32 recurrent gold, B=2 T=1024): `o` and `ht` diffs
are **bit-identical to FLA chunk_kda@64** (`o` 4.9e-04, `ht` 1.8e-03), and the
proto-vs-chunk64 cross-diff is 1.2e-04.

Implementation notes from tuning on 910B:

- K2 keeps `BV = V = 128` (full state resident). V-splitting doubles the
  duplicated `w/q/k/g` loads per head and measured ~2x slower despite more
  programs.
- `tl.range(num_stages=2/4)` gave no benefit; `NUM_STAGES=1` is fixed.
- Intermediates use `torch.empty` (never `torch.zeros`).
- K2's state/output dots were moved from fp32 to bf16 operand dots, which cut
  the K2 kernel alone from ~11.8 ms to ~10.0 ms at T=8192 with **no** precision
  change (it matches the official kernels' numerics).

## Requirements

- Python >= 3.10, PyTorch >= 2.1
- A Triton backend: `triton` (CUDA) or `triton-ascend` (NPU, with `torch-npu` +
  CANN). The kernels themselves are plain Triton and backend-agnostic.
- Optional, for the correctness tests / benchmark gold references: a checkout
  of [flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
  (main). `tests/` are skipped when it is unavailable.

## Install

```bash
pip install -e .            # package only (no NPU deps)
pip install -e ".[npu]"     # with triton-ascend / torch-npu
git clone https://github.com/fla-org/flash-linear-attention.git ../fla   # optional
```

## Usage

```python
import torch
from kda_bt16 import kda_bt16_fwd

q = torch.randn(B, T, H, 128, dtype=torch.bfloat16, device="npu")
k = torch.randn(B, T, H, 128, dtype=torch.bfloat16, device="npu")
v = torch.randn(B, T, H, 128, dtype=torch.bfloat16, device="npu")
g = torch.randn(B, T, H, 128, dtype=torch.float32, device="npu")   # raw gate
beta = torch.randn(B, T, H, dtype=torch.float32, device="npu")     # raw logits
A_log = torch.randn(H, dtype=torch.float32, device="npu")
dt_bias = torch.randn(H * 128, dtype=torch.float32, device="npu") * 0.1

o, ht = kda_bt16_fwd(
    q, k, v, g, beta,
    output_final_state=True,
    use_qk_l2norm_in_kernel=True,
    use_gate_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    lower_bound=-5.0, A_log=A_log, dt_bias=dt_bias, state_v_first=True,
)
```

With `use_gate_in_kernel=False`, `g` must already be the chunk-local cumsum in
the log2 domain (e.g. produced by `kda_gate_chunk_cumsum`).

### Tests (requires FLA checkout; skipped otherwise)

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest tests/ -x -q      # 7 tests
```

`tests/conftest.py` resolves the FLA root from `FLA_ROOT` (defaults to
`../fla` next to the repo).

### Benchmark + precision comparison

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python benchmarks/bench_bt16.py            # full
ASCEND_RT_VISIBLE_DEVICES=0 python benchmarks/bench_bt16.py --quick    # timing only
python benchmarks/bench_bt16.py --device cuda                           # on GPU
```

### Per-stage debug scripts

```bash
ASCEND_RT_VISIBLE_DEVICES=0 python scripts/debug_k1.py   # K1 intermediates vs fp64 reference
ASCEND_RT_VISIBLE_DEVICES=0 python scripts/debug_k2.py   # K2 recurrence vs fp64 reference
```

## Repository layout

```
src/kda_bt16/
  kernels.py        # kda_bt16_kernel_k1 / kda_bt16_kernel_k2 + python driver
  __init__.py       # kda_bt16_fwd, kda_bt16_debug
tests/              # correctness vs fused_recurrent_kda (gold) + chunk_kda
benchmarks/         # latency + precision comparison vs FLA
scripts/            # per-stage numerical debug (uses kda_bt16_debug intermediates)
docs/KDA_ANALYSIS.md  # deep-dive analysis of FLA's KDA backends that motivated this design
```

## Limitations

- Forward only (no backward), fixed-length sequences (no varlen / chunk
  continuation offset), bf16, `K=V=128`, `HV==H`, `state_v_first` layouts.
- Not yet integrated with FLA's dispatch registry (call `kda_bt16_fwd`
  directly).

## Roadmap

- varlen / `bc` continuation support, backward pass
- Ascend C port of the two-stage design (see `docs/KDA_ANALYSIS.md` §7)
- Wrapping as a FLA backend for drop-in `chunk_kda` use

## License

MIT (see `LICENSE`). Reference implementations used only by `tests/` and
`benchmarks/` come from [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT).