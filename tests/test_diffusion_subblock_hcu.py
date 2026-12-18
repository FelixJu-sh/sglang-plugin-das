from contextlib import nullcontext
import os
import sys
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import msgspec
import torch

from hcu_sglang.config import SUBBLOCK_SAGE_COMPUTE_ENV, SUBBLOCK_SAGE_FALLBACK_ENV
from hcu_sglang.multimodal_gen import attention, subblock_sparse as bsa


class SubBlockHcuTests(unittest.TestCase):
    def test_only_active_prefix_is_sorted(self):
        index = torch.tensor([[[[4, 2, 0, 1, 3], [4, 1, 3, 0, 2]]]], dtype=torch.int32)
        original = index.clone()
        counts = torch.tensor([[[2, 5]]], dtype=torch.int32)
        ordered = bsa._sorted_active_indices(index, counts, 5)
        self.assertEqual(ordered.tolist(), [[[[2, 4, 0, 1, 3], [0, 1, 2, 3, 4]]]])
        self.assertTrue(torch.equal(index, original))

    def test_compact_sort_before_mixed_rows_reach_kernel(self):
        class Plan(msgspec.Struct, frozen=True):
            index: torch.Tensor

        q = SimpleNamespace(device=torch.device("cuda"))
        k = torch.empty(1, 257, 1, 1)
        counts = torch.tensor([[[2, 5]]], dtype=torch.int32)
        plan = Plan(torch.tensor([[[[4, 1], [3, 2]]]], dtype=torch.int32))
        full = torch.arange(5, dtype=torch.int32).expand(1, 1, 2, 5)
        route = Mock(return_value=plan)
        kernel = Mock(return_value=(object(), None))
        kernel_module = SimpleNamespace(bsa_attn_blk64_fwd=kernel)
        backend_module = SimpleNamespace(_cached_block_sizes=lambda *_: torch.ones(5))
        modules = {
            "dcu_bsa": kernel_module,
            "sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn": backend_module,
        }

        def original(impl, query, key, value, *, sparse_query_block_mask):
            selected = bsa.around_route(route, SimpleNamespace(block_size_k=64), query, key, 0.75, 1)
            index = full.clone()
            index[..., :1, :2] = selected.index[..., :1, :]
            return bsa.hcu_sparse_attention(query, key, value, index, 5, 1, counts)

        with patch.dict(sys.modules, modules), patch.object(bsa, "is_hcu", return_value=True):
            with patch.dict(os.environ, {"HCU_SUBBLOCK_COMPACT_SORT": "0"}):
                bsa.around_sparse_attention_heads(original, None, q, k, k)
                baseline = kernel.call_args.args[3]
            with (
                patch.dict(os.environ, {"HCU_SUBBLOCK_COMPACT_SORT": "1"}),
                patch.object(bsa, "_sorted_active_indices", side_effect=AssertionError),
            ):
                bsa.around_sparse_attention_heads(original, None, q, k, k)
                compact = kernel.call_args.args[3]

        self.assertTrue(torch.equal(compact, baseline))
        self.assertEqual(compact[..., 0, :2].tolist(), [[[1, 4]]])
        self.assertEqual(plan.index[..., 0, :].tolist(), [[[4, 1]]])
        self.assertIsNone(bsa._compact_route_ready.get())

    def test_aligned_compact_plan_keeps_order(self):
        q = SimpleNamespace(device=torch.device("cuda"))
        k = torch.empty(1, 256, 1, 1)
        plan = object()

        def original(impl, query, key, value, *, sparse_query_block_mask):
            result = bsa.around_route(
                Mock(return_value=plan), SimpleNamespace(block_size_k=64), query, key, 0.75, 1
            )
            self.assertTrue(bsa._compact_route_ready.get())
            return result

        with (
            patch.dict(os.environ, {"HCU_SUBBLOCK_COMPACT_SORT": "1"}),
            patch.object(bsa, "is_hcu", return_value=True),
        ):
            self.assertIs(bsa.around_sparse_attention_heads(original, None, q, k, k), plan)
        self.assertIsNone(bsa._compact_route_ready.get())

    def test_other_platform_uses_original_runner(self):
        original = Mock()
        device = torch.device("cuda")
        with patch.object(bsa, "is_hcu", return_value=False):
            runner = bsa.around_get_runner(original, device, "sage_fp8")
        self.assertIs(runner, original.return_value)
        original.assert_called_once_with(device, "sage_fp8")

    def test_sparse_sage_preserves_router_metadata(self):
        q = torch.empty(1, 129, 1, 128, dtype=torch.bfloat16)
        route = torch.tensor([[[[2, 1, 0], [0, 1, 2], [2, 0, 1]]]], dtype=torch.int32)
        mixed = torch.tensor([[[2, 3, 0]]], dtype=torch.int32)
        sage = Mock(return_value=object())
        kernel = Mock(return_value=(object(), None))
        modules = {
            "sageattention": SimpleNamespace(sageattn_subblock=sage),
            "dcu_bsa": SimpleNamespace(bsa_attn_blk64_fwd=kernel),
            "sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn":
                SimpleNamespace(_cached_block_sizes=lambda *_: torch.tensor([64, 64, 1])),
        }
        device = torch.device("cuda")
        properties = SimpleNamespace(gcnArchName="gfx938:sramecc+")
        bsa._resolve_hcu_runner.cache_clear()
        self.addCleanup(bsa._resolve_hcu_runner.cache_clear)
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, {SUBBLOCK_SAGE_COMPUTE_ENV: "1"}),
            patch.object(bsa, "is_hcu", return_value=True),
            patch.object(torch.cuda, "get_device_properties", return_value=properties),
        ):
            runner = bsa.around_get_runner(Mock(), device)
            self.assertIs(runner(q, q, q, route, 3, 0.125, mixed), sage.return_value)
            self.assertIs(sage.call_args.args[4], mixed)
            self.assertEqual(sage.call_args.args[3].tolist(), [[[[1, 2, 0], [0, 1, 2], [2, 0, 1]]]])
            self.assertEqual(sage.call_args.kwargs, {"sm_scale": 0.125})

            self.assertIs(runner(q, q, q, route, 3, 0.125), sage.return_value)
            self.assertEqual(sage.call_args.args[4].tolist(), [[[3, 3, 3]]])
            self.assertEqual(sage.call_args.args[4].dtype, torch.int32)
            kernel.assert_not_called()

            wider_batch = q.expand(2, -1, -1, -1)
            self.assertIs(
                runner(wider_batch, wider_batch, wider_batch, route.expand(2, -1, -1, -1), 3, 0.125),
                kernel.return_value[0],
            )
            os.environ[SUBBLOCK_SAGE_COMPUTE_ENV] = "0"
            self.assertIs(bsa.around_get_runner(Mock(), device), bsa.hcu_sparse_attention)
            os.environ[SUBBLOCK_SAGE_COMPUTE_ENV] = "1"
            properties.gcnArchName = "gfx936"
            self.assertIs(
                bsa.around_get_runner(Mock(), torch.device("cuda", 1)),
                bsa.hcu_sparse_attention,
            )

    def test_sage_fallback_is_opt_in(self):
        base = "sglang.multimodal_gen.runtime.layers.attention"
        modules = {
            f"{base}.selector": SimpleNamespace(
                component_attn_backend_context_manager=lambda *_: nullcontext(),
            ),
            f"{base}.backends.attention_backend": SimpleNamespace(
                AttentionImpl=type("AttentionImpl", (), {"forward_varlen": object()}),
            ),
        }
        dense = type("Dense", (), {"forward_varlen": Mock()})()
        original = Mock(return_value=dense)
        impl = SimpleNamespace(layer_enabled=True, schedule=SimpleNamespace(skip_first_steps=10))
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, {SUBBLOCK_SAGE_FALLBACK_ENV: "0"}),
            patch.object(bsa, "is_hcu", return_value=True),
            patch.object(bsa, "is_hcu_native_fp8_supported", return_value=True),
            patch.object(bsa, "_wrap_h3_dense_fallback") as wrap,
        ):
            self.assertIs(bsa.around_build_dense_impl(original, impl, causal=False), dense)
            wrap.assert_not_called()
            os.environ[SUBBLOCK_SAGE_FALLBACK_ENV] = "1"
            self.assertIs(bsa.around_build_dense_impl(original, impl, causal=False), dense)
            wrap.assert_called_once_with(dense, impl.schedule)

    def test_sage_fallback_uses_current_request_and_early_step(self):
        root = "sglang.multimodal_gen.runtime"
        context = SimpleNamespace(forward_batch=None, current_timestep=0)
        modules = {
            f"{root}.server_args": SimpleNamespace(
                get_global_server_args=lambda: SimpleNamespace(
                    enable_torch_compile=False, enable_breakable_cuda_graph=False,
                ),
            ),
            f"{root}.managers.forward_context": SimpleNamespace(
                get_forward_context_or_none=lambda: context,
            ),
            f"{root}.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan":
                SimpleNamespace(minimax_h3_plan_from_batch=lambda batch: batch),
        }
        fa2 = Mock(return_value=object())
        dense = SimpleNamespace(forward_varlen=fa2)
        qkv = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(4096, 7, 128))
        cu = torch.tensor([0, 4096], dtype=torch.int32)
        with (
            patch.dict(sys.modules, modules),
            patch.object(attention, "_hcu_sage_backend", return_value="SAGE_ATTN"),
            patch.object(attention, "_sage_forward_varlen", return_value=object()) as sage,
        ):
            bsa._wrap_h3_dense_fallback(
                dense, SimpleNamespace(skip_first_steps=10, min_seq_len=4096)
            )
            for task, step, bounds, expected in (
                ("t2va", 0, (0, 4096), fa2),
                ("fl2va", 9, (0, 4096), sage),
                ("ref2va", 0, (0, 4096), sage),
                ("t2va", 9, (0, 4096), fa2),
                ("fl2va", 10, (0, 4096), fa2),
                ("fl2va", 0, None, fa2),
                (None, 0, (0, 4096), fa2),
            ):
                with self.subTest(task=task, step=step, bounds=bounds):
                    context.forward_batch = SimpleNamespace(task=task) if task else None
                    context.current_timestep = step
                    out = dense.forward_varlen(
                        qkv, qkv, qkv, cu_seqlens=cu, max_seqlen=4096,
                        cu_seqlens_host=bounds,
                    )
                    self.assertIs(out, expected.return_value)
            sage.assert_called_with(
                dense, qkv, qkv, qkv, cu_seqlens=cu, max_seqlen=4096,
                cu_seqlens_host=(0, 4096),
            )

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "requires HIP")
    def test_partial_key_block_and_heterogeneous_counts(self):
        if find_spec("dcu_bsa") is None:
            self.skipTest("requires the optional dcu_bsa wheel")
        from dcu_bsa.reference import bsa_attn_blk64_fwd

        torch.manual_seed(1101)
        q = torch.randn(1, 129, 2, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 257, 2, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        row = torch.tensor([4, 1, 3, 2, 0], device=q.device, dtype=torch.int32)
        index = row.expand(1, 2, 3, 5).contiguous()
        counts = torch.tensor([2, 5, 1], device=q.device, dtype=torch.int32).expand(1, 2, 3)
        sizes = torch.tensor([64, 64, 64, 64, 1], device=q.device, dtype=torch.int32)
        expected, _ = bsa_attn_blk64_fwd(
            q, k, v, index, 5, block_sizes=sizes, q2k_block_nums=counts, softmax_scale=0.125
        )
        actual = bsa.hcu_sparse_attention(q, k, v, index, 5, 0.125, counts)
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
