import os
from contextvars import ContextVar
from functools import lru_cache, partial
from types import MethodType

import torch

from hcu_sglang.config import (
    subblock_sage_compute_enabled,
    subblock_sage_fallback_enabled,
)
from hcu_sglang.utils.detection import is_hcu, is_hcu_native_fp8_supported


_compact_route_ready = ContextVar("hcu_subblock_compact_route_ready", default=None)


def _sorted_active_indices(index, block_counts, num_blocks):
    if block_counts is None:
        return index.sort(dim=-1).values
    order = torch.arange(index.shape[-1], device=index.device)
    active = order < block_counts.unsqueeze(-1)
    ordered = index.masked_fill(~active, num_blocks).sort(dim=-1).values
    return torch.where(active, ordered, index)


def hcu_sparse_attention(
    q, k, v, index, topk, softmax_scale, block_counts=None, *, use_sage=False
):
    from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
        _cached_block_sizes,
    )

    sizes = _cached_block_sizes(k.shape[1], k.device)
    if not _compact_route_ready.get():
        index = _sorted_active_indices(index, block_counts, sizes.numel())
    if (
        use_sage
        and q.ndim == 4
        and q.shape == k.shape == v.shape
        and q.shape[0] == 1
        and q.shape[-1] == 128
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    ):
        try:
            from sageattention import sageattn_subblock
        except ImportError as exc:
            raise RuntimeError(
                "HCU_SUBBLOCK_SAGE_COMPUTE requires a gfx938 sageattention-das "
                "build with sageattn_subblock"
            ) from exc
        if block_counts is None:
            block_counts = index.new_full(index.shape[:-1], topk)
        return sageattn_subblock(q, k, v, index, block_counts, sm_scale=softmax_scale)

    from dcu_bsa import bsa_attn_blk64_fwd

    out, _ = bsa_attn_blk64_fwd(
        q,
        k,
        v,
        index,
        topk,
        block_sizes=sizes,
        q2k_block_nums=block_counts,
        softmax_scale=softmax_scale,
    )
    return out


def around_sparse_attention_heads(
    original, impl, q, k, v, *, sparse_query_block_mask=None
):
    if (
        os.getenv("HCU_SUBBLOCK_COMPACT_SORT", "0") != "1"
        or q.device.type != "cuda"
        or not is_hcu()
    ):
        return original(impl, q, k, v, sparse_query_block_mask=sparse_query_block_mask)

    token = _compact_route_ready.set(False)
    try:
        return original(impl, q, k, v, sparse_query_block_mask=sparse_query_block_mask)
    finally:
        _compact_route_ready.reset(token)


def around_route(original, router, q, k, sparsity, softmax_scale):
    plan = original(router, q, k, sparsity=sparsity, softmax_scale=softmax_scale)
    if _compact_route_ready.get() is None:
        return plan

    if k.shape[1] % router.block_size_k:
        from msgspec.structs import replace

        plan = replace(plan, index=plan.index.sort(dim=-1).values)
    _compact_route_ready.set(True)
    return plan


@lru_cache(maxsize=None)
def _resolve_hcu_runner(device, compute_mode, use_sage):
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    if arch not in ("gfx936", "gfx938") or compute_mode != "bf16":
        raise ValueError(
            f"DCU SubBlock requires gfx936/gfx938 and bf16, got {arch}/{compute_mode}"
        )
    if arch == "gfx938" and use_sage:
        return partial(hcu_sparse_attention, use_sage=True)
    return hcu_sparse_attention


def around_get_runner(original, device, compute_mode="bf16"):
    if device.type == "cuda" and is_hcu():
        return _resolve_hcu_runner(device, compute_mode, subblock_sage_compute_enabled())
    return original(device, compute_mode)


def _hcu_fa2_forward_varlen(
    dense_impl, query, key, value, *, cu_seqlens, max_seqlen, cu_seqlens_host=None
):
    from flash_attn import flash_attn_varlen_func

    cu_seqlens = cu_seqlens.to(device=query.device, dtype=torch.int32).contiguous()
    output = flash_attn_varlen_func(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        cu_seqlens,
        cu_seqlens,
        max_seqlen,
        max_seqlen,
        dropout_p=getattr(dense_impl, "dropout_p", 0.0),
        softmax_scale=dense_impl.softmax_scale,
        causal=dense_impl.causal,
    )
    return output[0] if isinstance(output, tuple) else output


def _wrap_h3_dense_fallback(dense_impl, schedule):
    from sglang.multimodal_gen.runtime.server_args import get_global_server_args

    args = get_global_server_args()
    if args.enable_torch_compile or args.enable_breakable_cuda_graph:
        return

    from hcu_sglang.multimodal_gen.attention import (
        _hcu_sage_backend,
        _sage_forward_varlen,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context_or_none,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
        minimax_h3_plan_from_batch,
    )

    if _hcu_sage_backend() is None:
        return
    original = dense_impl.forward_varlen
    sage = MethodType(_sage_forward_varlen, dense_impl)

    def forward_varlen(
        query, key, value, *, cu_seqlens, max_seqlen, cu_seqlens_host=None
    ):
        context = get_forward_context_or_none()
        attention = original
        if (
            context is not None
            and 0 <= context.current_timestep < schedule.skip_first_steps
            and cu_seqlens_host is not None
            and max_seqlen >= schedule.min_seq_len
            and query.is_cuda
            and query.dtype == key.dtype == value.dtype == torch.bfloat16
            and query.shape[-1] == 128
        ):
            plan = minimax_h3_plan_from_batch(context.forward_batch)
            if plan is not None and plan.task in {"fl2va", "ref2va"}:
                attention = sage
        return attention(
            query,
            key,
            value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
        )

    dense_impl.forward_varlen = forward_varlen


def around_build_dense_impl(original, impl, *, causal):
    if not is_hcu():
        return original(impl, causal=causal)

    from sglang.multimodal_gen.runtime.layers.attention.selector import (
        component_attn_backend_context_manager,
    )

    with component_attn_backend_context_manager(None, "subblock_sparse_attn.dense"):
        dense_impl = original(impl, causal=causal)

    from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
        AttentionImpl,
    )

    if type(dense_impl).forward_varlen is AttentionImpl.forward_varlen:
        from sglang.multimodal_gen.runtime.layers.attention.backends.flash_attn_2 import (
            FlashAttention2Impl,
        )

        if isinstance(dense_impl, FlashAttention2Impl):
            dense_impl.forward_varlen = MethodType(_hcu_fa2_forward_varlen, dense_impl)
    if (
        not causal
        and impl.layer_enabled
        and impl.schedule.skip_first_steps > 0
        and subblock_sage_fallback_enabled()
        and is_hcu_native_fp8_supported()
    ):
        _wrap_h3_dense_fallback(dense_impl, impl.schedule)
    return dense_impl
