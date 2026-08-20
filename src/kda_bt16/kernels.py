# KDA forward two-stage Triton kernels (BT=16), Ascend NPU / CUDA portable.
#
# Stage K1: fused (gate + chunk-cumsum) + intra QK^T + forward-substitution solve + W/U.
# Stage K2: fused state propagation (delta rule) + output, state resident on-chip.
#
# Target bucket (matches FlashKDA verifier): bf16, K=V=128, HV==H, safe_gate,
# use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
# state_v_first. Fixed-length sequences only.
#
# Reference math (mirrors fla/ops/kda/chunk_fwd.py):
#   g      = cumsum(lower_bound * sigmoid(exp(A_log) * (g_raw + dt_bias))) * RCP_LN2
#   Aqk    = scale * masked_lower(q*exp2(g-mid) @ (k*exp2(mid-g))^T)
#   A      = (I + Akk_lo)^-1,  Akk_lo = masked_strict_lower(kk^T * beta * exp2(g_s - g_t))
#   w      = A @ (k * beta * exp2(g))
#   u      = A @ (v * beta)
#   v_new  = u - w @ h                      (h: pre-chunk state)
#   o      = scale * (q*exp2(g)) @ h + Aqk @ v_new
#   h      = h * exp2(g_last) + (k*exp2(g_last - g))^T @ v_new
#
# Numerics follow the production path: Aqk/Akk and the 16x16 solve are fp32
# (allow_tf32=False), while the K2 state/output dots are bf16 with fp32
# accumulation, matching chunk_gated_delta_rule_fwd_h / chunk_gla_fwd_o_gk.

import torch
import triton
import triton.language as tl

# RCP_LN2 = 1 / ln(2): gate cumsum is carried in the log2 domain.
_RCP_LN2: tl.constexpr = 1.4426950216
_EPS: tl.constexpr = 1e-6
_BT = 16


@triton.jit
def _exp(x):
    return tl.exp(x.to(tl.float32))


@triton.jit
def _exp2(x):
    return tl.math.exp2(x.to(tl.float32))


@triton.jit(do_not_specialize=["T", "NT", "BH"])
def kda_bt16_kernel_k1(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    Aqk,
    Akk,
    Akkd,
    w,
    u,
    g_out,
    scale,
    lower_bound,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    NT,
    BH,
    USE_GATE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    USE_BETA_SIGMOID: tl.constexpr,
):
    i_task = tl.program_id(0)
    i_t = i_task % NT
    i_bh = i_task // NT
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    bos = tl.cast(i_b * T, tl.int64)
    i_ti = i_t * BT
    o_c = i_ti + tl.arange(0, BT)
    m_c = o_c < T
    o_i = tl.arange(0, BT)
    o_k = tl.arange(0, BK)
    m_k = o_k < K

    b_beta = tl.load(beta + (bos * HV + i_hv) + o_c * HV, mask=m_c, other=0.0).to(tl.float32)
    if USE_BETA_SIGMOID:
        b_beta = tl.sigmoid(b_beta)

    p_q = tl.make_block_ptr(q + (bos * H + i_h) * K, (T, K), (H * K, 1), (i_ti, 0), (BT, BK), (1, 0))
    p_k = tl.make_block_ptr(k + (bos * H + i_h) * K, (T, K), (H * K, 1), (i_ti, 0), (BT, BK), (1, 0))
    p_v = tl.make_block_ptr(v + (bos * HV + i_hv) * V, (T, V), (HV * V, 1), (i_ti, 0), (BT, BK), (1, 0))
    p_g = tl.make_block_ptr(g + (bos * HV + i_hv) * K, (T, K), (HV * K, 1), (i_ti, 0), (BT, BK), (1, 0))
    b_q = tl.load(p_q, boundary_check=(0, 1))
    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_v = tl.load(p_v, boundary_check=(0, 1))
    b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)

    if USE_QK_L2NORM:
        b_qf = b_q.to(tl.float32)
        b_q = (b_qf * (1 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + _EPS))[:, None]).to(b_q.dtype)
        b_kf = b_k.to(tl.float32)
        b_k = (b_kf * (1 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + _EPS))[:, None]).to(b_k.dtype)

    if USE_GATE:
        b_A = tl.load(A_log + i_hv).to(tl.float32)
        b_s = b_g
        if HAS_BIAS:
            b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=m_k, other=0.0).to(tl.float32)
            b_s += b_bias[None, :]
        b_gate = lower_bound * tl.sigmoid(_exp(b_A) * b_s)
        b_gate = tl.where(m_c[:, None], b_gate, 0.0)
        b_g = tl.cumsum(b_gate, axis=0) * _RCP_LN2

    p_g_out = tl.make_block_ptr(g_out + (bos * HV + i_hv) * K, (T, K), (HV * K, 1), (i_ti, 0), (BT, BK), (1, 0))
    tl.store(p_g_out, b_g, boundary_check=(0, 1))

    # numerical reference: token mid = BT//2 (matches the BC=16 sub-chunk kernel)
    mid = min(BT // 2, T - i_ti - 1)
    b_gn = tl.sum(tl.where(o_c[:, None] == mid, b_g, 0.0), 0)
    b_gm = b_g - b_gn[None, :]

    b_gq = tl.where(m_c[:, None], _exp2(b_gm), 0.0)
    b_gk = tl.where(m_c[:, None], _exp2(-b_gm), 0.0)

    b_kgt = tl.trans(b_k * b_gk)
    b_Aqk = tl.dot(b_q * b_gq, b_kgt, allow_tf32=False) * scale
    b_Akk = tl.dot(b_k * b_gq, b_kgt, allow_tf32=False) * b_beta[:, None]

    m_Aqk = o_i[:, None] >= o_i[None, :]
    m_Akk = o_i[:, None] > o_i[None, :]
    b_Aqk = tl.where(m_Aqk, b_Aqk, 0.0)
    b_Akk = tl.where(m_Akk, b_Akk, 0.0)

    base_bt = (bos * HV + i_hv) * BT
    p_Aqk = tl.make_block_ptr(Aqk + base_bt, (T, BT), (HV * BT, 1), (i_ti, 0), (BT, BT), (1, 0))
    p_Akkd = tl.make_block_ptr(Akkd + base_bt, (T, BT), (HV * BT, 1), (i_ti, 0), (BT, BT), (1, 0))
    tl.store(p_Aqk, b_Aqk.to(p_Aqk.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_Akkd, b_Akk, boundary_check=(0, 1))
    tl.debug_barrier()

    # forward substitution solve; BC == BT == 16 -> NC == 1, no inter kernel needed
    b_Ai = -tl.where(m_Akk, b_Akk, 0.0)
    for i in range(2, min(BT, T - i_ti)):
        b_a = -tl.load(Akkd + ((bos + i_ti + i) * HV + i_hv) * BT + o_i, mask=o_i < BT, other=0.0)
        b_a = tl.where(o_i < i, b_a, 0.0)
        b_a += tl.sum(b_a[:, None] * b_Ai, 0)
        b_Ai = tl.where(o_i[:, None] == i, b_a, b_Ai)
    b_Ai += tl.where(o_i[:, None] == o_i[None, :], 1.0, 0.0)

    # w/u (mirror recompute_w_u_fwd_kda_npu)
    b_A = b_Ai.to(b_q.dtype)
    b_kb = (b_k * b_beta[:, None]).to(b_q.dtype)
    b_kb = (b_kb * _exp2(b_g)).to(b_q.dtype)
    b_w = tl.dot(b_A + 0.0, b_kb, allow_tf32=False)
    b_vb = (b_v * b_beta[:, None]).to(b_q.dtype)
    b_u = tl.dot(b_A + 0.0, b_vb, allow_tf32=False)

    p_w = tl.make_block_ptr(w + (bos * HV + i_hv) * K, (T, K), (HV * K, 1), (i_ti, 0), (BT, BK), (1, 0))
    p_u = tl.make_block_ptr(u + (bos * HV + i_hv) * V, (T, V), (HV * V, 1), (i_ti, 0), (BT, BK), (1, 0))
    tl.store(p_w, b_w.to(p_w.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_u, b_u.to(p_u.dtype.element_ty), boundary_check=(0, 1))

    p_Akk = tl.make_block_ptr(Akk + base_bt, (T, BT), (HV * BT, 1), (i_ti, 0), (BT, BT), (1, 0))
    tl.store(p_Akk, b_Ai.to(p_Akk.dtype.element_ty), boundary_check=(0, 1))


@triton.jit(do_not_specialize=["T", "NT"])
def kda_bt16_kernel_k2(
    q,
    k,
    w,
    u,
    g,
    Aqk,
    o,
    h0,
    ht,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    NT,
    NV,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    i_task = tl.program_id(0)
    i_nh = i_task // NV
    i_v = i_task % NV
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.cast(i_n * T, tl.int64)

    o_i = tl.arange(0, BT)
    o_v = i_v * BV + tl.arange(0, BV)
    o_k = tl.arange(0, K)
    m_v = o_v < V
    m_k = o_k < K
    v_off = i_v * BV

    if STATE_V_FIRST:
        b_h = tl.zeros([BV, K], dtype=tl.float32)
        if USE_INITIAL_STATE:
            p_h0 = tl.make_block_ptr(h0 + i_nh * K * V, (V, K), (K, 1), (v_off, 0), (BV, K), (1, 0))
            b_h += tl.load(p_h0, boundary_check=(0, 1)).to(tl.float32)
    else:
        b_h = tl.zeros([K, BV], dtype=tl.float32)
        if USE_INITIAL_STATE:
            p_h0 = tl.make_block_ptr(h0 + i_nh * K * V, (K, V), (V, 1), (0, v_off), (K, BV), (1, 0))
            b_h += tl.load(p_h0, boundary_check=(0, 1)).to(tl.float32)

    for i_t in tl.range(0, NT, num_stages=NUM_STAGES):
        i_ti = i_t * BT
        m_c = (i_ti + o_i) < T

        p_w = tl.make_block_ptr(w + (bos * HV + i_hv) * K, (T, K), (HV * K, 1), (i_ti, 0), (BT, K), (1, 0))
        p_u = tl.make_block_ptr(u + (bos * HV + i_hv) * V, (T, V), (HV * V, 1), (i_ti, v_off), (BT, BV), (1, 0))
        p_q = tl.make_block_ptr(q + (bos * H + i_h) * K, (T, K), (H * K, 1), (i_ti, 0), (BT, K), (1, 0))
        p_k = tl.make_block_ptr(k + (bos * H + i_h) * K, (T, K), (H * K, 1), (i_ti, 0), (BT, K), (1, 0))
        p_g = tl.make_block_ptr(g + (bos * HV + i_hv) * K, (T, K), (HV * K, 1), (i_ti, 0), (BT, K), (1, 0))
        p_A = tl.make_block_ptr(
            Aqk + (bos * HV + i_hv) * BT, (T, BT), (HV * BT, 1), (i_ti, 0), (BT, BT), (1, 0)
        )

        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_u = tl.load(p_u, boundary_check=(0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_g = tl.load(p_g, boundary_check=(0, 1)).to(tl.float32)
        b_A = tl.load(p_A, boundary_check=(0, 1))

        if USE_QK_L2NORM:
            b_qf = b_q.to(tl.float32)
            b_q = (b_qf * (1 / tl.sqrt(tl.sum(b_qf * b_qf, 1) + _EPS))[:, None]).to(b_q.dtype)
            b_kf = b_k.to(tl.float32)
            b_k = (b_kf * (1 / tl.sqrt(tl.sum(b_kf * b_kf, 1) + _EPS))[:, None]).to(b_k.dtype)

        # v_new = u - w @ h (h: pre-chunk state, bf16 dot, fp32 acc)
        b_hc = b_h.to(b_w.dtype)
        if STATE_V_FIRST:
            b_v = b_u.to(tl.float32) - tl.dot(b_w, tl.trans(b_hc), allow_tf32=False)
        else:
            b_v = b_u.to(tl.float32) - tl.dot(b_w, b_hc, allow_tf32=False)
        b_vb = b_v.to(b_q.dtype)

        # o = scale * (q*exp2(g)) @ h + Aqk @ v_new (bf16 dots)
        b_qg = (b_q.to(tl.float32) * _exp2(b_g)).to(b_q.dtype)
        if STATE_V_FIRST:
            b_o = tl.dot(b_qg, tl.trans(b_hc), allow_tf32=False) * scale
        else:
            b_o = tl.dot(b_qg, b_hc, allow_tf32=False) * scale
        b_o += tl.dot(b_A, b_vb, allow_tf32=False)

        p_o = tl.make_block_ptr(o + (bos * HV + i_hv) * V, (T, V), (HV * V, 1), (i_ti, v_off), (BT, BV), (1, 0))
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))

        # state update: h = h*exp2(g_last) + (k*exp2(g_last - g))^T @ v_new (bf16 dot)
        last_idx = min(i_ti + BT, T) - 1
        b_g_last = tl.load(
            g + ((bos + last_idx) * HV + i_hv) * K + o_k, mask=m_k, other=0.0
        ).to(tl.float32)
        b_d = _exp2(b_g_last[None, :] - b_g)
        b_kg = (b_k.to(tl.float32) * b_d).to(b_q.dtype)
        if STATE_V_FIRST:
            b_h = b_h * _exp2(b_g_last)[None, :]
            b_h += tl.trans(tl.dot(tl.trans(b_kg), b_vb, allow_tf32=False))
        else:
            b_h = b_h * _exp2(b_g_last)[:, None]
            b_h += tl.dot(tl.trans(b_kg), b_vb, allow_tf32=False)

    if STORE_FINAL_STATE:
        if STATE_V_FIRST:
            p_ht = tl.make_block_ptr(ht + i_nh * K * V, (V, K), (K, 1), (v_off, 0), (BV, K), (1, 0))
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), boundary_check=(0, 1))
        else:
            p_ht = tl.make_block_ptr(ht + i_nh * K * V, (K, V), (V, 1), (0, v_off), (K, BV), (1, 0))
            tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), boundary_check=(0, 1))


def _run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    use_gate_in_kernel: bool,
    use_beta_sigmoid_in_kernel: bool,
    lower_bound: float,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    state_v_first: bool,
    return_intermediates: bool,
):
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = _BT
    # full-state resident: V-splitting (BV<V) doubles the duplicated w/q/k/g loads per
    # head and is slower on 910B despite the extra programs; BV=V wins at D=128.
    BV = V
    NV = triton.cdiv(V, BV)

    NT = triton.cdiv(T, BT)
    BH = B * HV

    Aqk = torch.empty(B, T, HV, BT, dtype=k.dtype, device=q.device)
    Akk = torch.empty(B, T, HV, BT, dtype=k.dtype, device=q.device)
    Akkd = torch.empty(B, T, HV, BT, dtype=torch.float32, device=q.device)
    w = torch.empty(B, T, HV, K, dtype=k.dtype, device=q.device)
    u = torch.empty(B, T, HV, V, dtype=k.dtype, device=q.device)
    g_cumsum = torch.empty(B, T, HV, K, dtype=torch.float32, device=q.device)

    kda_bt16_kernel_k1[(NT * BH,)](
        q, k, v, g, beta, A_log, dt_bias,
        Aqk, Akk, Akkd, w, u, g_cumsum,
        scale, lower_bound, T,
        H=H, HV=HV, K=K, V=V, BT=BT, BK=K,
        NT=NT, BH=BH,
        USE_GATE=use_gate_in_kernel,
        HAS_BIAS=dt_bias is not None,
        USE_QK_L2NORM=use_qk_l2norm_in_kernel,
        USE_BETA_SIGMOID=use_beta_sigmoid_in_kernel,
    )

    o = torch.empty(B, T, HV, V, dtype=k.dtype, device=q.device)
    if output_final_state:
        if state_v_first:
            ht = torch.empty(B, HV, V, K, dtype=torch.float32, device=q.device)
        else:
            ht = torch.empty(B, HV, K, V, dtype=torch.float32, device=q.device)
    else:
        ht = None

    kda_bt16_kernel_k2[(B * HV * NV,)](
        q, k, w, u, g_cumsum, Aqk, o, initial_state, ht, scale, T,
        H=H, HV=HV, K=K, V=V, BT=BT, BV=BV,
        NT=NT, NV=NV,
        USE_INITIAL_STATE=initial_state is not None,
        STORE_FINAL_STATE=output_final_state,
        STATE_V_FIRST=state_v_first,
        USE_QK_L2NORM=use_qk_l2norm_in_kernel,
        NUM_STAGES=1,
    )
    if return_intermediates:
        return o, ht, {"Aqk": Aqk, "Akk": Akk, "w": w, "u": u, "g": g_cumsum, "Akkd": Akkd}
    return o, ht


def kda_bt16_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    safe_gate: bool = True,
    lower_bound: float = -5.0,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    state_v_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Two-stage KDA forward.

    Args:
        q/k: ``[B, T, H, K]``, bf16, ``K == 128``.
        v: ``[B, T, HV, V]``, bf16, ``HV == H``, ``V == 128``.
        g: raw gate ``[B, T, HV, K]`` fp32 if ``use_gate_in_kernel``, else the
            pre-computed chunk-local cumsum in the log2 domain.
        beta: ``[B, T, HV]``; raw logits if ``use_beta_sigmoid_in_kernel``.
        initial_state: fp32 ``[B, HV, V, K]`` (``state_v_first=True``) or
            ``[B, HV, K, V]``.

    Returns:
        ``o`` of shape ``[B, T, HV, V]`` and, if ``output_final_state``,
        the fp32 final state.
    """
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = _BT
    assert q.dtype == torch.bfloat16, "prototype targets bf16"
    assert K == V == 128, "prototype targets K=V=128"
    assert HV == H, "prototype targets MHA (HV == H)"
    if scale is None:
        scale = K ** -0.5

    if use_gate_in_kernel:
        assert safe_gate and lower_bound is not None and A_log is not None, \
            "use_gate_in_kernel requires safe_gate, lower_bound, A_log"

    return _run(
        q, k, v, g, beta, scale, initial_state, output_final_state,
        use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
        lower_bound, A_log, dt_bias, state_v_first,
        return_intermediates=False,
    )


def kda_bt16_debug(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    safe_gate: bool = True,
    lower_bound: float = -5.0,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    state_v_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, dict]:
    """Like :func:`kda_bt16_fwd`, but also returns K1 intermediates
    ``{Aqk, Akk, Akkd, w, u, g}`` for per-stage validation."""
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    if scale is None:
        scale = K ** -0.5
    return _run(
        q, k, v, g, beta, scale, initial_state, output_final_state,
        use_qk_l2norm_in_kernel, use_gate_in_kernel, use_beta_sigmoid_in_kernel,
        lower_bound, A_log, dt_bias, state_v_first,
        return_intermediates=True,
    )