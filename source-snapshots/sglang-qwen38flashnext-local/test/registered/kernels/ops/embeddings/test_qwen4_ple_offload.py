from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.quantization.unquant import (
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbeddingShardIndices,
)
from sglang.srt.models import qwen3_5 as qwen3_5_module
from sglang.srt.models import qwen4_exp as qwen4_exp_module
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
from sglang.srt.models.qwen4_exp import (
    Qwen4ExpPinnedHostEmbedding,
    Qwen4ExpPLELayer,
)
from sglang.srt.utils import set_weight_attrs
from sglang.srt.utils.offloader import OffloaderV1
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for this test."
)


def _make_source_embedding(
    *,
    dtype=torch.bfloat16,
    embedding_dim=7,
    vocab_start=0,
    vocab_end=8,
    org_vocab_size=8,
    tp_size=1,
    num_added_embeddings=0,
):
    local_rows = vocab_end - vocab_start
    weight = nn.Parameter(
        torch.empty((local_rows, embedding_dim), dtype=dtype, device="cuda"),
        requires_grad=False,
    )
    set_weight_attrs(
        weight,
        {
            "input_dim": 1,
            "output_dim": 0,
            "weight_loader": lambda *_args, **_kwargs: None,
        },
    )
    shard_indices = VocabParallelEmbeddingShardIndices(
        padded_org_vocab_start_index=vocab_start,
        padded_org_vocab_end_index=vocab_end,
        padded_added_vocab_start_index=org_vocab_size,
        padded_added_vocab_end_index=org_vocab_size,
        org_vocab_start_index=vocab_start,
        org_vocab_end_index=vocab_end,
        added_vocab_start_index=org_vocab_size,
        added_vocab_end_index=org_vocab_size,
    )
    return SimpleNamespace(
        weight=weight,
        quant_config=None,
        enable_tp=True,
        use_attn_tp_group=False,
        tp_size=tp_size,
        num_embeddings=org_vocab_size + num_added_embeddings,
        org_vocab_size=org_vocab_size,
        padding_size=1,
        num_added_embeddings=num_added_embeddings,
        use_presharded_weights=False,
        org_vocab_size_padded=org_vocab_size,
        num_embeddings_padded=org_vocab_size + num_added_embeddings,
        shard_indices=shard_indices,
        embedding_dim=embedding_dim,
        weight_scale=torch.ones(1, dtype=torch.bfloat16, device="cuda"),
        quant_method=UnquantizedEmbeddingMethod(),
        num_embeddings_per_partition=local_rows,
        num_org_embeddings_per_partition=local_rows,
        num_added_embeddings_per_partition=0,
    )


def _load_rows(offloaded, rows):
    pointer = offloaded.weight.data_ptr()
    offloaded.weight_loader(offloaded.weight, rows)
    assert offloaded.weight.data_ptr() == pointer
    assert offloaded.weight.is_pinned()
    assert offloaded.weight.weight_loader.__self__ is offloaded
    assert offloaded.quant_method is None


@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("embedding_dim", [7, 64, 257])
def test_qwen4_ple_pinned_gather_tp1(input_dtype, embedding_dim):
    source = _make_source_embedding(embedding_dim=embedding_dim)
    offloaded = Qwen4ExpPinnedHostEmbedding(source)
    rows = torch.arange(8 * embedding_dim, dtype=torch.bfloat16, device="cuda").reshape(
        8, embedding_dim
    )
    _load_rows(offloaded, rows)

    ids = torch.tensor([[0, 7, 3], [4, 1, 6]], dtype=input_dtype, device="cuda")
    expected = rows.index_select(0, ids.long().flatten()).reshape(
        *ids.shape, embedding_dim
    )
    actual = offloaded(ids)

    assert actual.shape == expected.shape
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qwen4_ple_pinned_gather_shard_boundaries_and_out_buffer():
    embedding_dim = 13
    source = _make_source_embedding(
        embedding_dim=embedding_dim,
        vocab_start=4,
        vocab_end=8,
        org_vocab_size=8,
        tp_size=2,
    )
    offloaded = Qwen4ExpPinnedHostEmbedding(source)
    rows = torch.arange(8 * embedding_dim, dtype=torch.bfloat16, device="cuda").reshape(
        8, embedding_dim
    )
    _load_rows(offloaded, rows)

    ids = torch.tensor([[-1, 3, 4], [7, 8, 100]], device="cuda")
    output = torch.full(
        (*ids.shape, embedding_dim),
        torch.nan,
        dtype=torch.bfloat16,
        device="cuda",
    )
    actual = offloaded.gather(ids, out=output)
    expected = torch.zeros_like(output)
    expected[0, 2] = rows[4]
    expected[1, 0] = rows[7]

    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qwen4_ple_pinned_gather_empty_input():
    offloaded = Qwen4ExpPinnedHostEmbedding(_make_source_embedding())
    _load_rows(offloaded, torch.zeros((8, 7), dtype=torch.bfloat16, device="cuda"))
    ids = torch.empty((0, 3), dtype=torch.int64, device="cuda")
    actual = offloaded.gather(ids)
    assert actual.shape == (0, 3, 7)
    assert actual.numel() == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qwen4_ple_pageable_host_gather(monkeypatch, dtype):
    monkeypatch.setenv("SGLANG_QWEN4_PLE_PAGEABLE_HOST", "1")
    embedding_dim = 13
    offloaded = Qwen4ExpPinnedHostEmbedding(
        _make_source_embedding(dtype=dtype, embedding_dim=embedding_dim)
    )
    rows = (
        torch.arange(8 * embedding_dim, dtype=torch.float32, device="cuda")
        .reshape(8, embedding_dim)
        .to(dtype)
    )
    offloaded.weight_loader(offloaded.weight, rows)

    ids = torch.tensor([[0, 7, 3], [4, 1, 6]], device="cuda")
    expected = rows.index_select(0, ids.flatten()).reshape(
        *ids.shape, embedding_dim
    ).to(torch.bfloat16)
    actual = offloaded(ids)

    assert not offloaded.weight.is_pinned()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_qwen4_ple_pinned_embedding_rejects_unsupported_weights():
    with pytest.raises(TypeError, match="requires bfloat16"):
        Qwen4ExpPinnedHostEmbedding(_make_source_embedding(dtype=torch.float16))
    with pytest.raises(NotImplementedError, match="added vocabulary"):
        Qwen4ExpPinnedHostEmbedding(_make_source_embedding(num_added_embeddings=1))


def test_generic_cpu_offload_preserves_pinned_ple_parameter():
    class MixedHostModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.gpu_weight = nn.Parameter(
                torch.tensor([2.0], device="cuda"), requires_grad=False
            )
            self.host_weight = nn.Parameter(
                torch.tensor([3.0], device="cpu", pin_memory=True),
                requires_grad=False,
            )
            self.host_weight._sglang_keep_cpu_resident = True

        def forward(self, x):
            assert self.host_weight.device.type == "cpu"
            return x * self.gpu_weight + self.host_weight.to(x.device)

    module = MixedHostModule()
    host_pointer = module.host_weight.data_ptr()
    wrapped = OffloaderV1(cpu_offload_max_bytes=1024).maybe_offload_to_cpu(module)

    assert wrapped.gpu_weight.device.type == "cpu"
    assert wrapped.host_weight.device.type == "cpu"
    assert wrapped.host_weight.is_pinned()
    assert wrapped.host_weight.data_ptr() == host_pointer
    torch.testing.assert_close(
        wrapped(torch.tensor([4.0], device="cuda")),
        torch.tensor([11.0], device="cuda"),
    )


def test_generic_cpu_offload_preserves_tied_parameter_aliases():
    class TiedParameterModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(
                torch.tensor([2.0], device="cuda"), requires_grad=False
            )
            self.alias = nn.Module()
            self.alias.weight = self.weight

        def forward(self, x):
            return x * self.weight + x * self.alias.weight

    module = TiedParameterModule()
    wrapped = OffloaderV1(cpu_offload_max_bytes=1024).maybe_offload_to_cpu(module)

    assert wrapped.weight is wrapped.alias.weight
    assert wrapped.weight.device.type == "cpu"
    torch.testing.assert_close(
        wrapped(torch.tensor([3.0], device="cuda")),
        torch.tensor([12.0], device="cuda"),
    )


def test_gemma_rmsnorm_weight_loader_with_generic_cpu_offload():
    layer = GemmaRMSNorm(16).to(device="cuda", dtype=torch.bfloat16)
    wrapped = OffloaderV1(
        cpu_offload_max_bytes=layer.weight.numel() * layer.weight.element_size()
    ).maybe_offload_to_cpu(layer)

    assert wrapped.weight.device.type == "cpu"
    assert wrapped.gemma_weight.device.type == "cuda"

    loaded_weight = torch.linspace(
        -0.5, 0.5, wrapped.weight.numel(), dtype=wrapped.weight.dtype
    )
    wrapped.weight.weight_loader(wrapped.weight, loaded_weight)

    torch.testing.assert_close(wrapped.weight, loaded_weight, rtol=0, atol=0)
    torch.testing.assert_close(
        wrapped.gemma_weight,
        loaded_weight.to("cuda") + 1,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    ("qkvz_device", "ba_device"),
    [("cpu", "cuda"), ("cuda", "cpu"), ("cpu", "cpu")],
)
def test_gated_delta_fused_in_proj_skips_cpu_offloaded_weights(
    monkeypatch, qkvz_device, ba_device
):
    def make_proj(device):
        return SimpleNamespace(
            weight=nn.Parameter(
                torch.arange(12, dtype=torch.bfloat16, device=device).reshape(3, 4),
                requires_grad=False,
            ),
            bias=None,
            quant_method=UnquantizedLinearMethod(),
        )

    layer = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
    nn.Module.__init__(layer)
    layer.in_proj_qkvz = make_proj(qkvz_device)
    layer.in_proj_ba = make_proj(ba_device)
    layer._fused_in_proj_weight = None
    layer._fused_in_proj_qkvz_width = 0
    qkvz_pointer = layer.in_proj_qkvz.weight.data_ptr()
    ba_pointer = layer.in_proj_ba.weight.data_ptr()
    monkeypatch.setattr(
        qwen3_5_module,
        "get_lora",
        lambda: SimpleNamespace(enable_lora=False, lora_paths=[]),
    )

    layer.finalize_fused_in_proj()

    assert layer._fused_in_proj_weight is None
    assert layer.in_proj_qkvz.weight.data_ptr() == qkvz_pointer
    assert layer.in_proj_ba.weight.data_ptr() == ba_pointer


def test_gated_delta_fused_in_proj_still_fuses_cuda_weights(monkeypatch):
    def make_proj(offset):
        return SimpleNamespace(
            weight=nn.Parameter(
                torch.arange(
                    offset, offset + 12, dtype=torch.bfloat16, device="cuda"
                ).reshape(3, 4),
                requires_grad=False,
            ),
            bias=None,
            quant_method=UnquantizedLinearMethod(),
        )

    layer = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
    nn.Module.__init__(layer)
    layer.in_proj_qkvz = make_proj(0)
    layer.in_proj_ba = make_proj(12)
    layer._fused_in_proj_weight = None
    layer._fused_in_proj_qkvz_width = 0
    monkeypatch.setattr(
        qwen3_5_module,
        "get_lora",
        lambda: SimpleNamespace(enable_lora=False, lora_paths=[]),
    )

    layer.finalize_fused_in_proj()

    assert layer._fused_in_proj_weight.shape == (6, 4)
    assert layer.in_proj_qkvz.weight.data_ptr() == layer._fused_in_proj_weight.data_ptr()
    assert (
        layer.in_proj_ba.weight.data_ptr()
        == layer._fused_in_proj_weight[3:].data_ptr()
    )


def test_qwen4_ple_prefetch_buffer_lifecycle(monkeypatch):
    layer = Qwen4ExpPLELayer.__new__(Qwen4ExpPLELayer)
    nn.Module.__init__(layer)
    layer.ple_embed_dim = 7
    layer.ple_embedding = SimpleNamespace(
        ngram_embedding=Qwen4ExpPinnedHostEmbedding(
            _make_source_embedding(embedding_dim=layer.ple_embed_dim)
        )
    )
    layer._graph_prefetch_buffers = {}
    layer._eager_prefetch_buffer = None
    lookup_ids = torch.empty((0,), dtype=torch.int64, device="cuda")

    monkeypatch.setattr(qwen4_exp_module, "get_is_capture_mode", lambda: False)
    eager_large = layer._get_prefetch_buffer(8, lookup_ids)
    eager_small = layer._get_prefetch_buffer(3, lookup_ids)
    assert eager_small.data_ptr() == eager_large.data_ptr()
    assert layer._eager_prefetch_buffer.shape == (8, layer.ple_embed_dim)

    eager_grown = layer._get_prefetch_buffer(12, lookup_ids)
    eager_grown_small = layer._get_prefetch_buffer(4, lookup_ids)
    assert eager_grown_small.data_ptr() == eager_grown.data_ptr()
    assert layer._eager_prefetch_buffer.shape == (12, layer.ple_embed_dim)

    monkeypatch.setattr(qwen4_exp_module, "get_is_capture_mode", lambda: True)
    graph_three = layer._get_prefetch_buffer(3, lookup_ids)
    graph_five = layer._get_prefetch_buffer(5, lookup_ids)
    graph_three_reused = layer._get_prefetch_buffer(3, lookup_ids)
    assert graph_three_reused.data_ptr() == graph_three.data_ptr()
    assert graph_five.data_ptr() != graph_three.data_ptr()
    assert set(layer._graph_prefetch_buffers) == {3, 5}


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
