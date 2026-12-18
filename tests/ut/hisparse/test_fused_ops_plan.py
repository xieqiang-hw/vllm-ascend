# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for AscendHiSparseFusedOps plan_for_batch.

The v2 fused LIM takes ``is_first_fill`` instead of the old ``request_state``:
1 when the kernel's per-request history cannot be extended, 0 when it can, and
no "no bookkeeping" state (-3) at all. A request shows its state through its
block tables: an offloaded page is a null ``resident_block_table`` entry and
means the request holds a hot region, whose pages give the hot budget. These
tests pin the content-based readiness checks (first use, hot region
head, sequence monotonicity), the table alignment (stale hot rows, HMA
page stride, unbound and padded rows, one width for the three tables), the
pool rows and the valid-row count, on CPU, without the fused kernels.

The kernel-call tests replace ``torch.ops._C_ascend`` with a recording
stand-in and pin what the glue hands the delivered LIM / Copy-SFA kernels.
"""

from copy import copy
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.hisparse.fused_ops import LIM_UNION_ROWS, AscendHiSparseFusedOps, LimValidation

BLOCK = 128
RESIDENT_NULL_BLOCK = 0


def _make_ops(max_num_reqs=8, max_rows=64):
    return AscendHiSparseFusedOps(
        device=torch.device("cpu"),
        max_num_reqs=max_num_reqs,
        max_rows=max_rows,
    )


def _make_handles(max_num_reqs=8, resident_pages=8, hot_width=6, page_stride=1):
    """A single-handle fake index group: the cache is its own leader.

    ``block_table`` rows start fully resident with non-null page ids; a test
    offloads a page by nulling its entry. ``hot_block_table`` rows are
    pre-filled with plausible stale page ids to mimic what the block-table
    gather leaves behind for requests without a hot region.
    ``page_stride`` is the number of dense HMA pages per block.
    """
    runtime = SimpleNamespace(
        _swap_step=0,
        max_swap_rows=64,
        request_state_indices=torch.full((max_num_reqs,), -1, dtype=torch.int32),
        is_group_leader=True,
        hot_block_table=torch.arange(100, 100 + max_num_reqs * hot_width, dtype=torch.int32).view(
            max_num_reqs, hot_width
        ),
        hot=SimpleNamespace(
            block_size=BLOCK,
            attention_block_stride=page_stride * BLOCK,
            attention_cache=torch.zeros(2, BLOCK, 8, dtype=torch.bfloat16),
        ),
    )
    cache = SimpleNamespace(
        dummy_batch=False,
        draft_layer=False,
        block_table=torch.arange(1, max_num_reqs * resident_pages + 1, dtype=torch.int32).view(
            max_num_reqs, resident_pages
        ),
        source_block_table=torch.zeros(max_num_reqs, 16, dtype=torch.int32),
        runtime=runtime,
    )
    return cache, cache


def _offload_page(cache, request_row, page):
    """Core unpins one resident page of a request: its entry becomes null."""
    cache.block_table[request_row, page] = RESIDENT_NULL_BLOCK


def _make_metadata(query_lens, seq_lens, block_size=BLOCK, num_padded_tokens=0):
    """Decode-only metadata, padded the way the model runner does.

    A zero query length marks a padded request: query_start_loc stays
    non-decreasing (its start equals the valid token count) and its sequence
    length is 0. ``num_decode_tokens`` counts the valid tokens, while
    ``req_id_per_token`` spans ``num_padded_tokens`` more rows that map to the
    last request.
    """
    num_decodes = len(query_lens)
    query_start_loc = torch.zeros(num_decodes + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.cumsum(torch.tensor(query_lens, dtype=torch.int32), 0)
    num_tokens = int(query_start_loc[-1])
    req_id_per_token = torch.repeat_interleave(
        torch.arange(num_decodes, dtype=torch.int32),
        torch.tensor(query_lens, dtype=torch.int32),
    )
    if num_padded_tokens:
        req_id_per_token = torch.cat(
            (req_id_per_token, torch.full((num_padded_tokens,), num_decodes - 1, dtype=torch.int32))
        )
    return SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_decode_tokens=num_tokens,
        num_decodes=num_decodes,
        num_prefills=0,
        num_reqs=num_decodes,
        block_size=block_size,
        req_id_per_token=req_id_per_token,
        query_start_loc=query_start_loc,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        uses_pcp_sharded_layout=False,
        pcp_has_global_prefill=False,
    )


def test_lim_validation_distinguishes_partial_offload_from_padding_and_unbound_rows():
    ops = _make_ops()
    cache, leader = _make_handles(resident_pages=512, hot_width=80, page_stride=5)
    cache.runtime.request_state_indices[:2] = torch.tensor([0, 1])
    cache.block_table[1, :32] = 0
    plan = ops.plan_for_batch(cache, leader, _make_metadata([4, 4, 1, 0], [65536, 65536, 256, 0]))
    check = LimValidation(ops.device, ops.max_num_reqs, ops.max_rows, 5)
    topk = ops.topk_src[:9]
    topk[:8].fill_(0)
    topk[6].fill_(-1)
    check.record(plan, topk, ops.resident_null_block)
    data = check.data.tolist()
    assert data[6:12] == [8, 1, 65536, 4096, 10240, 1]
    assert data[6 * ops.max_num_reqs + 4 : 6 * ops.max_num_reqs + 8] == [2048, 2048, 0, 2048]
    check.report("leader", data)
    assert check.reported == {"ok", "empty_topk"}
    data[11] = 0  # An incremental fill also permits a partial region.
    check.reported.clear()
    check.report("leader", data)
    assert check.reported == {"ok", "empty_topk"}
    data[10] = 128  # Insufficient capacity in the normal TopK path.
    check.reported.clear()
    check.report("leader", data)
    assert check.reported == {"ok", "empty_topk_invalid_budget"}


@pytest.mark.parametrize("crossing", [80, 81])
def test_incremental_fill_and_reset_at_capacity(crossing):
    ops = _make_ops()
    cache, leader = _make_handles(resident_pages=512, hot_width=80, page_stride=5)
    cache.runtime.request_state_indices[:2] = torch.tensor([1, 0])
    for step, pages in enumerate([0, 4, 4, 32, 79, crossing, 87]):
        cache.block_table[1, : 2 * pages : 2] = 0
        plan = ops.plan_for_batch(cache, leader, _make_metadata([4, 4], [65536, 65536]))
        assert plan.is_first_fill.tolist() == [int(step in (0, 1, 5)), int(step == 0)]
        assert plan.copy_is_first_fill.tolist() == [int(step < 6), int(step == 0)]
        if pages:
            assert (plan.hot_table[0] != 0).sum() == 80


def test_offload_shrink_and_same_step_row_reuse_reset_only_affected_request():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[:2] = torch.tensor([1, 0])
    cache.block_table[:2, :2] = RESIDENT_NULL_BLOCK

    def flags(length):
        plan = ops.plan_for_batch(cache, leader, _make_metadata([1, 1], [length, length]))
        assert plan.copy_is_first_fill.tolist() == [1, 1]
        return plan.is_first_fill.tolist()

    assert flags(512) == [1, 1]
    assert flags(513) == [0, 0]
    cache.block_table[0, 1] = 2
    assert flags(514) == [0, 1]
    # New owner or resumed request with identical Hot IDs and a longer sequence.
    ops.invalidate_request_rows(torch.tensor([1]))
    assert flags(515) == [1, 0]
    assert flags(516) == [0, 0]


def test_reappearing_state_row_cannot_reuse_history_after_gap():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[:2] = torch.tensor([0, 1])
    metadata = _make_metadata([1, 1], [512, 512])
    ops.plan_for_batch(cache, leader, metadata)
    ops.plan_for_batch(cache, leader, _make_metadata([1], [512]))
    assert ops.plan_for_batch(cache, leader, metadata).is_first_fill.tolist() == [0, 1]


def test_first_call_fills_from_scratch_and_masks_stale_hot_row():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert plan is not None
    assert plan.is_first_fill[0] == 1
    assert plan.num_valid_rows.tolist() == [1]
    assert plan.pool_entries.tolist() == [0]
    # Every page is resident: no hot region, so the stale gather row is masked
    # to the null marker (the resident table's) over the whole padded width,
    # i.e. no hot budget.
    assert torch.all(plan.hot_table[0] == RESIDENT_NULL_BLOCK)
    # Masking must be out-of-place: the shared input table keeps its ids.
    assert int(cache.runtime.hot_block_table[0, 0]) == 100


def test_steady_state_is_incremental():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [257]))
    assert plan.is_first_fill[0] == 0


def test_follower_reuses_leader_fill_flag():
    ops = _make_ops()
    _, leader = _make_handles()
    leader.runtime.request_state_indices[0] = 0
    _offload_page(leader, 0, 0)
    follower = copy(leader)
    follower.runtime = copy(leader.runtime)
    follower.runtime.is_group_leader = False
    for length, fill in [(256, 1), (260, 0)]:
        metadata = _make_metadata([4], [length])
        ops.plan_for_batch(leader, leader, metadata)
        plan = ops.plan_for_batch(follower, leader, metadata)
        assert plan.is_first_fill.tolist() == [fill]
        assert plan.copy_is_first_fill.tolist() == [1]


def test_sequence_rewind_fills_from_scratch():
    # A recycled state row (new, shorter request) or a preempted request
    # rewinds the sequence: the kernel history belongs to the old request.
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops.plan_for_batch(cache, leader, _make_metadata([1], [2000]))
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [100]))
    assert plan.is_first_fill[0] == 1


def test_first_offload_exposes_hot_region_then_settles():
    ops = _make_ops()
    cache, leader = _make_handles(resident_pages=32, hot_width=16)
    cache.runtime.request_state_indices[0] = 0
    ops.plan_for_batch(cache, leader, _make_metadata([1], [2304]))
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [2305])).is_first_fill[0] == 0
    # Core releases 16 pages: the request now holds a hot region, gathered whole.
    cache.block_table[0, :16] = RESIDENT_NULL_BLOCK
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [2306]))
    assert plan.is_first_fill[0] == 1
    hot_width = cache.runtime.hot_block_table.shape[1]
    assert torch.equal(plan.hot_table[0, :hot_width], cache.runtime.hot_block_table[0])
    assert plan.hot_table.shape[1] == plan.resident_table.shape[1] == plan.source_table.shape[1]
    assert torch.all(plan.hot_table[0, hot_width:] == RESIDENT_NULL_BLOCK)
    assert plan.resident_table[0, 0] == RESIDENT_NULL_BLOCK
    # The next steps see the same region: incremental again.
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [2307])).is_first_fill[0] == 0


def test_hot_region_reallocation_fills_again():
    ops = _make_ops()
    cache, leader = _make_handles(resident_pages=32, hot_width=16)
    cache.runtime.request_state_indices[0] = 0
    cache.block_table[0, :16] = RESIDENT_NULL_BLOCK
    ops.plan_for_batch(cache, leader, _make_metadata([1], [2304]))
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [2305])).is_first_fill[0] == 0
    # Core hands the request a different hot region (or frees and re-admits
    # it): the kernel's page set is stale.
    cache.runtime.hot_block_table[0, 0] += 50
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [2306]))
    assert plan.is_first_fill[0] == 1
    assert int(plan.hot_table[0, 0]) == 150


def test_fully_resident_request_publishes_without_budget():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    # No -3 any more: the first LIM call fills from scratch and publishes.
    assert plan.is_first_fill[0] == 1
    assert int(ops._last_hot_head[0]) == 0
    assert torch.all(plan.hot_table[0] == RESIDENT_NULL_BLOCK)
    assert torch.equal(plan.resident_table[0, : cache.block_table.shape[1]], cache.block_table[0])
    assert torch.all(plan.resident_table[0, cache.block_table.shape[1] :] == RESIDENT_NULL_BLOCK)
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [257])).is_first_fill[0] == 0


def test_unbound_row_carries_no_residency():
    ops = _make_ops()
    cache, leader = _make_handles()
    # request_state_indices[0] == -1: before the connector's first bind. The
    # clamped gather would read state row 0's pages; they must be nulled and
    # the pool entry must not be state row 0.
    cache.source_block_table[0, :2] = 3
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert plan.is_first_fill[0] == 0
    assert torch.all(plan.resident_table[0] == RESIDENT_NULL_BLOCK)
    assert torch.all(plan.source_table[0] == RESIDENT_NULL_BLOCK)
    assert torch.all(plan.hot_table[0] == RESIDENT_NULL_BLOCK)
    assert plan.pool_entries.tolist() == [ops.max_num_reqs]
    assert int(ops._last_hot_head[0]) == -1


def test_padded_rows_follow_num_valid_rows():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[:2] = torch.tensor([0, 1], dtype=torch.int32)
    # Graph padding: the second request owns no valid token and one padded
    # token row follows.
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1, 0], [256, 0], num_padded_tokens=1))
    assert plan.num_valid_rows.tolist() == [1]
    assert plan.is_first_fill.tolist() == [1, 0]
    assert plan.pool_entries.tolist() == [0, ops.max_num_reqs]
    assert torch.all(plan.resident_table[1] == RESIDENT_NULL_BLOCK)
    assert torch.all(plan.hot_table[1] == RESIDENT_NULL_BLOCK)


def test_rows_are_independent():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[:2] = torch.tensor([0, 1], dtype=torch.int32)
    assert ops.plan_for_batch(cache, leader, _make_metadata([1, 1], [256, 256])).is_first_fill.tolist() == [1, 1]
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1, 1], [257, 257]))
    assert plan.is_first_fill.tolist() == [0, 0]
    assert plan.num_valid_rows.tolist() == [2]
    assert plan.pool_entries.tolist() == [0, 1]
    # Only the second request offloads a page and shows a hot region.
    _offload_page(cache, 1, 1)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1, 1], [258, 258]))
    assert plan.is_first_fill.tolist() == [0, 1]
    assert int(plan.hot_table[1, 0]) == 100 + 6
    assert torch.all(plan.hot_table[0] == RESIDENT_NULL_BLOCK)


def test_hma_page_stride_scales_device_tables():
    # Two dense pages per block: resident and hot ids address the dense alias,
    # the host source table keeps raw block ids.
    ops = _make_ops()
    cache, leader = _make_handles(page_stride=2)
    cache.runtime.request_state_indices[0] = 0
    cache.block_table[0] = torch.tensor([0, 5, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    cache.source_block_table[0, :2] = torch.tensor([3, 4], dtype=torch.int32)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    assert plan.resident_table[0, :4].tolist() == [RESIDENT_NULL_BLOCK, 10, 0, 0]
    assert plan.source_table[0, :2].tolist() == [3, 4]
    assert int(plan.hot_table[0, 0]) == (100 + 0) * 2


class _KernelStub:
    """Stands in for ``torch.ops._C_ascend`` and records what the glue passes."""

    def __init__(self):
        self.lim = None
        self.host_view = None
        self.copy_sfa = None
        self.host_tensor = torch.empty(0, dtype=torch.int8)

    def hisparse_fused_quant_lightning_indexer_manage(self, **kwargs):
        self.lim = kwargs

    def hisparse_c8_host_view(self, host, address, device):
        self.host_view = (host, address, device)
        return self.host_tensor

    def hisparse_fused_scatter_copy_quant_sparse_flash_attention(self, **kwargs):
        self.copy_sfa = kwargs


def _make_c8_indexer(heads, scale_dtype=torch.float16, dtype=torch.int8):
    """Two 128-token index blocks with padding between the scale pages."""
    return SimpleNamespace(
        n_head=heads,
        enable_sparse_li_c8=True,
        k_cache=SimpleNamespace(
            kv_cache=[
                torch.zeros(2 * BLOCK, 1, 128, dtype=torch.uint8).view(dtype),
                torch.zeros(2, BLOCK + 16, 1, 1, dtype=scale_dtype)[:, :BLOCK],
            ]
        ),
    )


def _use_c8_caches(cache):
    cache.runtime.hot.attention_cache = torch.zeros(4, BLOCK, 656, dtype=torch.int8)
    cache.runtime.host_cache = torch.zeros(2 * BLOCK, 656, dtype=torch.int8)
    cache.runtime.cache_ops = SimpleNamespace(host_mapping=SimpleNamespace(address_of=lambda view: view.data_ptr()))


def _call_lim(ops, cache, leader, scale_dtype=torch.float16, dtype=torch.int8):
    heads = 64 if dtype == torch.float8_e4m3fn else 32
    plan = ops.plan_for_batch(cache, leader, _make_metadata([2], [256]))
    ops._lim_decode(
        plan,
        cache,
        torch.zeros(2, heads, 128, dtype=torch.uint8).view(dtype),
        torch.zeros(2, heads, dtype=torch.bfloat16),
        _make_c8_indexer(heads, scale_dtype, dtype),
        # Wider than every KV-side table: the pool must follow this width.
        SimpleNamespace(block_table=torch.zeros(ops.max_num_reqs, 20, dtype=torch.int32)),
        # The indexer may hand over an FP32 query scale.
        torch.zeros(2, heads, dtype=torch.float32),
    )
    return plan


@pytest.mark.parametrize("dtype,scale_dtype", [(torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32)])
def test_lim_call_passes_the_kernel_contract(dtype, scale_dtype):
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    stub = ops._native = _KernelStub()
    _call_lim(ops, cache, leader, scale_dtype, dtype)
    call = stub.lim
    assert call["is_first_fill"].data_ptr() == ops.is_first_fill.data_ptr()
    assert call["resident_hot_block_null_value"] == RESIDENT_NULL_BLOCK
    assert call["kv_block_size"] == BLOCK
    assert call["query_dequant_scale"].dtype == scale_dtype
    assert call["index_key_dequant_scale"].dtype == scale_dtype
    assert call["index_key_dequant_scale"].stride(0) == BLOCK + 16
    assert call["index_key_dequant_scale"].shape == (2, BLOCK, 1)
    # LIM writes the union lists two-dimensional, out of the [B, 1, 32768] buffer.
    assert call["miss_src_ids"].shape == (1, LIM_UNION_ROWS)
    assert call["miss_dst_slots"].shape == (1, LIM_UNION_ROWS)
    assert call["miss_src_ids"].data_ptr() == ops.miss_src.data_ptr()
    # One row per state row plus the scratch row; one entry per source token of
    # the index table's extent, all holding the kernel's empty entry (INT32_MIN).
    assert call["cache_slots_pool"] is ops.cache_slots
    assert ops.cache_slots.shape == (ops.max_num_reqs + 1, 20 * BLOCK)
    assert int(ops.cache_slots[0, 0]) == -(2**31)


@pytest.mark.parametrize(
    "dtype,scale_dtype,expected", [(torch.int8, torch.float32, "FP16"), (torch.float8_e4m3fn, torch.float16, "FP32")]
)
def test_lim_rejects_mismatched_key_scales(dtype, scale_dtype, expected):
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    ops._native = _KernelStub()
    with pytest.raises(ValueError, match=f"{expected} index key scales"):
        _call_lim(ops, cache, leader, scale_dtype, dtype)


def test_copy_sfa_call_passes_the_kernel_contract():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.runtime.request_state_indices[0] = 0
    stub = ops._native = _KernelStub()
    _use_c8_caches(cache)
    ops.configure_payload(num_heads=8, kv_lora_rank=512, qk_rope_head_dim=64, dtype=torch.bfloat16)
    plan = ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))
    out = ops.copy_sfa(
        plan,
        cache,
        torch.zeros(1, 8, 512, dtype=torch.bfloat16),
        torch.zeros(1, 8, 64, dtype=torch.bfloat16),
        0.125,
    )
    host, address, device = stub.host_view
    assert host.shape == (2, BLOCK, 1, 656)
    assert address == cache.runtime.host_cache.data_ptr()
    assert device == out.device
    call = stub.copy_sfa
    assert call["is_first_fill"].data_ptr() == ops.copy_is_first_fill.data_ptr()
    # Packed 656-byte C8 rows on both tiers; the host tier through its mapping.
    assert call["hbm_kv_bytes"].shape == (4, BLOCK, 1, 656)
    assert call["dram_kv_bytes"] is stub.host_tensor
    assert call["query"].shape == (1, 8, 576)
    assert call["attention_out"] is out
    assert out.shape == (1, 8, 512)
    assert call["copy_src_ids"].shape == (1, 1, LIM_UNION_ROWS)
    assert call["copy_src_ids"].data_ptr() == ops.miss_src.data_ptr()
    assert call["scale_value"] == 0.125
    # The kernel takes the Resident null marker separately from LIM's.
    assert call["resident_block_null_value"] == RESIDENT_NULL_BLOCK


def test_block_table_width_is_fixed_after_binding():
    ops = _make_ops()
    cache, leader = _make_handles()
    ops.bind_block_tables(cache.block_table.shape[1], cache.source_block_table.shape[1], 6)
    cache.source_block_table = torch.zeros(8, 20, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="block table width changed"):
        ops.plan_for_batch(cache, leader, _make_metadata([1], [256]))


def test_draft_forward_falls_back_to_swap_in():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.draft_layer = True
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [256])) is None


def test_dummy_batch_falls_back():
    ops = _make_ops()
    cache, leader = _make_handles()
    cache.dummy_batch = True
    assert ops.plan_for_batch(cache, leader, _make_metadata([1], [256])) is None
