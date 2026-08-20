# Correctness test for the two-stage BT=16 KDA kernels vs:
#   1) fused_recurrent_kda (mathematical gold)
#   2) FLA chunk_kda (production Triton path, chunk_size=64)
#
# Requires a checkout of flash-linear-attention (main) for the reference
# implementations; tests are skipped when it is unavailable.
# Run on NPU:  ASCEND_RT_VISIBLE_DEVICES=0 python -m pytest tests/ -x -q

import pytest

fla = pytest.importorskip("fla", reason="flash-linear-attention (main) required for gold references")

import torch
import torch.nn.functional as F  # noqa: F401

from fla.ops.kda import chunk_kda, fused_recurrent_kda
from fla.ops.kda.gate import kda_gate_chunk_cumsum
from fla.ops.utils.constant import RCP_LN2
from fla.utils import assert_close

from kda_bt16 import kda_bt16_fwd

LOWER_BOUND = -5.0


def _gold(q, k, v, g, beta, scale, A_log, dt_bias, h0, state_v_first):
    return fused_recurrent_kda(
        q, k, v, g, beta,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        lower_bound=LOWER_BOUND,
        state_v_first=state_v_first,
    )


def _run_case(B, T, H, HV, D, scale, state_v_first, with_initial_state):
    torch.manual_seed(42)
    dev = "npu"

    q = torch.randn(B, T, H, D, dtype=torch.float32, device=dev)
    k = torch.randn(B, T, H, D, dtype=torch.float32, device=dev)
    v = torch.randn(B, T, HV, D, dtype=torch.float32, device=dev)
    g = torch.randn(B, T, HV, D, dtype=torch.float32, device=dev)
    beta = torch.randn(B, T, HV, dtype=torch.float32, device=dev)
    A_log = torch.randn(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.randn(HV * D, dtype=torch.float32, device=dev) * 0.1

    h0 = None
    if with_initial_state:
        h0 = torch.randn(B, HV, D, D, dtype=torch.float32, device=dev)

    # gold: fp32 recurrent
    o_gold, ht_gold = _gold(q, k, v, g, beta, scale, A_log, dt_bias, h0, state_v_first)

    # prototype: bf16, fused gate in K1
    o_p, ht_p = kda_bt16_fwd(
        q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
        g, beta,  # g raw + beta logits stay fp32 for gate/sigmoid path
        scale=scale,
        initial_state=h0,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        lower_bound=LOWER_BOUND,
        A_log=A_log,
        dt_bias=dt_bias,
        state_v_first=state_v_first,
    )

    assert_close("o", o_gold, o_p.float(), 0.006)
    assert_close("ht", ht_gold, ht_p, 0.006)

    # cross-check vs FLA chunk_kda (production path, chunk_size=64)
    if T >= 64:
        o_c, ht_c = chunk_kda(
            q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
            g, beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=h0,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=LOWER_BOUND,
            state_v_first=state_v_first,
            chunk_size=64,
        )
        assert_close("o_c", o_c.float(), o_p.float(), 0.01)
        assert_close("ht_c", ht_c, ht_p, 0.01)


def test_bt16_basic():
    _run_case(B=2, T=64, H=4, HV=4, D=128, scale=0.1, state_v_first=True, with_initial_state=False)


def test_bt16_with_state():
    _run_case(B=2, T=64, H=4, HV=4, D=128, scale=0.1, state_v_first=True, with_initial_state=True)


def test_bt16_partial_last_chunk():
    _run_case(B=2, T=1037, H=4, HV=4, D=128, scale=0.1, state_v_first=True, with_initial_state=True)


def test_bt16_more_heads():
    _run_case(B=1, T=512, H=8, HV=8, D=128, scale=0.05, state_v_first=True, with_initial_state=True)


def test_bt16_default_scale():
    _run_case(B=2, T=128, H=4, HV=4, D=128, scale=None, state_v_first=True, with_initial_state=False)


def test_bt16_state_kv_layout():
    _run_case(B=2, T=256, H=4, HV=4, D=128, scale=0.1, state_v_first=False, with_initial_state=True)


def test_bt16_precomputed_g():
    torch.manual_seed(42)
    dev = "npu"
    B, T, H, HV, D = 2, 128, 4, 4, 128
    q = torch.randn(B, T, H, D, dtype=torch.float32, device=dev)
    k = torch.randn(B, T, H, D, dtype=torch.float32, device=dev)
    v = torch.randn(B, T, HV, D, dtype=torch.float32, device=dev)
    g = torch.randn(B, T, HV, D, dtype=torch.float32, device=dev)
    beta = torch.randn(B, T, HV, dtype=torch.float32, device=dev)
    A_log = torch.randn(HV, dtype=torch.float32, device=dev)
    dt_bias = torch.randn(HV * D, dtype=torch.float32, device=dev) * 0.1
    scale = 0.1

    g_cum = kda_gate_chunk_cumsum(
        g, A_log, chunk_size=16, scale=RCP_LN2, dt_bias=dt_bias, lower_bound=LOWER_BOUND
    )

    o_gold, ht_gold = _gold(q, k, v, g, beta, scale, A_log, dt_bias, None, True)

    o_p, ht_p = kda_bt16_fwd(
        q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
        g_cum, beta,
        scale=scale,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=True,
        lower_bound=LOWER_BOUND,
        A_log=A_log,
        dt_bias=dt_bias,
        state_v_first=True,
    )

    assert_close("o", o_gold, o_p.float(), 0.006)
    assert_close("ht", ht_gold, ht_p, 0.006)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-x", "-q"]))