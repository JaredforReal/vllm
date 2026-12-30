# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Generic KVP: layers see every rank's pages; only new writes persist."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm.v1.worker.gpu.generic_kvp as kvp
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import CUDAGraphMode, ParallelConfig
from vllm.config.parallel import ParallelGroup
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.utils import AttentionGroup

SIZE = 2
RANK = 1
NUM_BLOCKS = 8
PAGE_TOKENS = 4
NAMES = ["model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"]
SPEC = MLAAttentionSpec(
    block_size=PAGE_TOKENS, num_kv_heads=1, head_size=8, dtype=torch.uint8
)
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


class _Builder(SimpleNamespace):
    requires_block_table_width = False

    def __init__(self, *args) -> None: ...


class _Layer(SimpleNamespace):
    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = kv_cache


def _build(monkeypatch, layers: dict[str, _Layer]):
    """A rank-RANK runtime over a 2-layer cache whose page (b, r) holds
    [r, layer, b]. Requests 2 and 0 share block 3 (a full prefix block) and
    append to blocks 5 and 6."""
    # Like the real KV cache: every layer's cache is a view into one allocation.
    backing = torch.zeros(NUM_BLOCKS, len(NAMES), 4, 8, dtype=torch.uint8).cuda()
    kv_caches = {name: backing[:, i] for i, name in enumerate(NAMES)}
    for i, name in enumerate(NAMES):
        kv_caches[name][:, 0, 1] = i
        kv_caches[name][:, 0, 2] = torch.arange(NUM_BLOCKS, device="cuda")
    # Peers hold copies of this rank's allocation, tagged by their rank.
    peers = [backing if r == RANK else backing.clone() for r in range(SIZE)]
    for r, peer in enumerate(peers):
        peer[:, :, 0, 0] = r
    handle = SimpleNamespace(
        buffer_ptrs=[p.data_ptr() for p in peers],
        buffer_size=backing.nbytes,
        rank=RANK,
        barrier=lambda: None,
    )
    monkeypatch.setattr(kvp.torch.distributed, "get_rank", lambda: RANK)
    monkeypatch.setattr(kvp.torch.distributed, "new_group", lambda *a, **k: None)
    monkeypatch.setattr(kvp.symm_mem, "rendezvous", lambda *a: handle)
    group = SimpleNamespace(
        layer_names=NAMES, dcp_sharded=True, kv_cache_specs=dict.fromkeys(NAMES, SPEC)
    )
    config = SimpleNamespace(kv_cache_groups=[group], num_blocks=NUM_BLOCKS)
    tables = torch.zeros(4, 8, dtype=torch.int32, device="cuda")
    num_blocks = np.zeros((1, 4), dtype=np.int32)
    for req, blocks in {2: [3, 5], 0: [3, 6]}.items():
        tables[req, : len(blocks)] = torch.tensor(blocks)
        num_blocks[0, req] = len(blocks)
    block_tables = SimpleNamespace(
        block_tables=[SimpleNamespace(gpu=tables)],
        num_blocks=SimpleNamespace(np=num_blocks),
        block_sizes=[PAGE_TOKENS * SIZE],
    )
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(dcp_gather_size=SIZE),
        compilation_config=SimpleNamespace(static_forward_context=layers),
        speculative_config=None,
        num_speculative_tokens=0,
    )
    runtime = kvp.GenericKVP(vllm_config, config, kv_caches, block_tables)
    num_computed = np.zeros(4, dtype=np.int32)
    num_computed[[2, 0]] = PAGE_TOKENS * SIZE
    batch = SimpleNamespace(
        idx_mapping_np=np.array([2, 0]), num_scheduled_tokens=np.array([3, 2])
    )
    runtime.prepare(batch, SimpleNamespace(num_computed_tokens_np=num_computed))
    return runtime, kv_caches


def _assert_pages(
    cache: torch.Tensor, layer: int, blocks: tuple[int, ...] = (3, 5, 6)
) -> None:
    for block in blocks:
        for rank in range(SIZE):
            assert cache[block * SIZE + rank, 0, :3].tolist() == [rank, layer, block]


@requires_cuda
@pytest.mark.parametrize("copy_ctas", [1, 64])
def test_layers_see_all_pages_and_persist_new_writes(monkeypatch, copy_ctas):
    monkeypatch.setattr(kvp, "_COPY_CTAS", copy_ctas)
    layers = {name: _Layer() for name in NAMES}
    runtime, kv_caches = _build(monkeypatch, layers)
    scratch = layers[NAMES[0]].kv_cache
    assert scratch is layers[NAMES[1]].kv_cache
    assert scratch.shape == (NUM_BLOCKS * SIZE, 4, 8)
    for index, name in enumerate(NAMES):
        runtime.acquire(name)
        # Only already-computed block 3 is pulled; uncomputed blocks 5 and 6 are
        # written by this step before attention reads them.
        _assert_pages(scratch, index, blocks=(3,))
        # The layer writes every page of its new blocks; only new blocks' own
        # pages persist.
        for block in (3, 5, 6):
            if block != 3:
                for rank in range(SIZE):
                    scratch[block * SIZE + rank, 0, :3] = torch.tensor(
                        [rank, index, block], dtype=torch.uint8, device="cuda"
                    )
            scratch[block * SIZE : (block + 1) * SIZE, 1] = 7
        runtime.release(name)
        # Releasing a layer starts pulling the next; the last ends the forward.
        assert runtime.index == (1 if index == 0 else None)
        assert kvp.get_generic_kvp() is (runtime if index == 0 else None)
    torch.accelerator.synchronize()
    for name in NAMES:
        persistent = kv_caches[name]
        assert (persistent[[5, 6], 1] == 7).all()
        assert (persistent[3, 1] == 0).all()
        assert (persistent[:, 0, 0] == RANK).all()


def test_attention_splits_gathered_blocks_into_every_ranks_shard() -> None:
    """Block-table entries of a sharded group cover every rank's tokens;
    replicated caches (e.g. a sliding window) keep their blocks."""
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1024),
        parallel_config=ParallelConfig(),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
    )
    vllm_config.parallel_config.dcp_gather_size = SIZE
    backend = SimpleNamespace(
        get_builder_cls=lambda: _Builder,
        get_supported_kernel_block_sizes_for_layers=lambda *_: [PAGE_TOKENS],
    )
    blocks = torch.tensor([[3, 5]], dtype=torch.int32)
    for spec, block_size, kernel_blocks in (
        (SPEC, PAGE_TOKENS * SIZE, [6, 7, 10, 11]),
        (replace(SPEC, dcp_sharded=False), PAGE_TOKENS, [3, 5]),
    ):
        kv_cache_group = new_kv_cache_group(["attn"], spec)
        block_sizes = kvp.gathered_block_sizes(
            [kv_cache_group], vllm_config.parallel_config
        )
        assert block_sizes == [block_size]
        group = AttentionGroup(backend, ["attn"], spec, 0)
        group.create_metadata_builders(
            vllm_config, "cpu", PAGE_TOKENS, kv_cache_group=kv_cache_group
        )
        assert group.map_to_kernel_block_table(blocks).tolist() == [kernel_blocks]


def test_scratch_bytes_count_each_sharded_cache_shape_once() -> None:
    """Groups that share storage and a cache shape share one scratch cache of `N`
    pages per block; replicated caches (e.g. a sliding window) need none."""
    page = kvp._page_stride(SPEC)
    replicated = replace(SPEC, dcp_sharded=False)
    groups = [
        SimpleNamespace(dcp_sharded=True, kv_cache_specs={NAMES[0]: SPEC}),
        SimpleNamespace(dcp_sharded=True, kv_cache_specs={NAMES[1]: SPEC}),
        SimpleNamespace(dcp_sharded=False, kv_cache_specs={"swa": replicated}),
    ]
    assert kvp.generic_kvp_scratch_bytes_per_block(groups, SIZE) == SIZE * page


def test_scratch_pages_keep_the_padded_page_stride() -> None:
    """DeepSeek-V4's compressed cache pads pages to 576 B for FlashMLA; a block
    alignment of whole kernel blocks must not pad the scratch page further."""
    spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=584,
        dtype=torch.uint8,
        tokens_per_state=4,
        alignment=576,
        block_stride_alignment=MultipleOf(256),
    )
    assert kvp._page_stride(spec) == spec.page_size_bytes == 37440


def test_gather_runs_layers_as_dcp_1_on_the_original_tp() -> None:
    """The gather keeps DCP's sharded KV cache layout only: per-group DCP sizes
    and queries replicated across the DCP group must not survive."""
    parallel = ParallelConfig(
        tensor_parallel_size=2,
        decode_context_parallel_size=2,
        decode_context_parallel_group_sizes={ParallelGroup.INDEXER: 2},
        tensor_parallel_group_sizes={ParallelGroup.Q_PROJ: 1},
        dcp_gather=True,
    )
    config = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(enable_sleep_mode=False),
        speculative_config=None,
        kv_transfer_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.PIECEWISE),
    )
    kvp.maybe_enter_generic_kvp_mode(config)
    assert parallel.dcp_gather_size == parallel.kv_cache_dcp_size == 2
    assert parallel.max_dcp_size == 1
    for group in ParallelGroup:
        sizes = parallel.for_group(group)
        assert sizes.tensor_parallel_size == 2
        assert sizes.decode_context_parallel_size == 1
