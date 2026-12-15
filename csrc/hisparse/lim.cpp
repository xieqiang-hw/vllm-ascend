#include <acl/acl.h>
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

#include "op_api_common.h"

thread_local char g_hashBuf[kHashBufSize];
thread_local int g_hashOffset = 0;

#include "hisparse_fused_quant_lightning_indexer_manage_torch_adpt.h"

namespace {

void hisparse_fused_quant_lightning_indexer_manage_torch_op(
    const at::Tensor& index_weights,
    const at::Tensor& query_dequant_scale,
    const at::Tensor& query,
    const at::Tensor& index_key_dequant_scale,
    const at::Tensor& index_key_cache,
    const at::Tensor& index_block_table,
    int64_t kv_block_size,
    int64_t resident_hot_block_null_value,
    const at::Tensor& resident_block_table,
    const at::Tensor& hot_block_table,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& actual_seq_lengths_key,
    const at::Tensor& num_valid_rows,
    const at::Tensor& is_first_fill,
    const at::Tensor& req_pool_entries,
    at::Tensor cache_slots_pool,
    at::Tensor topk_src_ids,
    at::Tensor topk_dst_slots,
    at::Tensor topk_miss_counts,
    at::Tensor miss_src_ids,
    at::Tensor miss_dst_slots,
    at::Tensor miss_counts) {
  vllm_ascend::npu_hisparse_fused_quant_lightning_indexer_manage(
      index_weights, query_dequant_scale, query, index_key_dequant_scale,
      index_key_cache, index_block_table, kv_block_size, resident_hot_block_null_value,
      resident_block_table, hot_block_table, actual_seq_lengths_query,
      actual_seq_lengths_key, num_valid_rows, is_first_fill, req_pool_entries, cache_slots_pool, topk_src_ids,
      topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots,
      miss_counts);
}

#ifdef NANOVLLM_LIM_ARCH35
void hisparse_fused_quant_lightning_indexer_manage_meta(
    const at::Tensor& index_weights, const at::Tensor& query_dequant_scale,
    const at::Tensor& query, const at::Tensor& index_key_dequant_scale,
    const at::Tensor& index_key_cache, const at::Tensor& index_block_table,
    int64_t kv_block_size, int64_t resident_hot_block_null_value,
    const at::Tensor& resident_block_table, const at::Tensor& hot_block_table,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& actual_seq_lengths_key,
    const at::Tensor& num_valid_rows, const at::Tensor& is_first_fill,
    const at::Tensor& req_pool_entries, at::Tensor cache_slots_pool,
    at::Tensor topk_src_ids, at::Tensor topk_dst_slots,
    at::Tensor topk_miss_counts, at::Tensor miss_src_ids,
    at::Tensor miss_dst_slots, at::Tensor miss_counts) {
  vllm_ascend::check_hisparse_fused_quant_lightning_indexer_manage(
      index_weights, query_dequant_scale, query, index_key_dequant_scale,
      index_key_cache, index_block_table, kv_block_size, resident_hot_block_null_value,
      resident_block_table, hot_block_table, actual_seq_lengths_query,
      actual_seq_lengths_key, num_valid_rows, is_first_fill, req_pool_entries, cache_slots_pool, topk_src_ids,
      topk_dst_slots, topk_miss_counts, miss_src_ids, miss_dst_slots,
      miss_counts);
}
#else
void hisparse_fused_quant_lightning_indexer_manage_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, int64_t, int64_t,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor,
    at::Tensor) {}
#endif

// HiSparse owns the mapping. address_of() already includes the host slice offset.
at::Tensor hisparse_c8_host_view(const at::Tensor& host, int64_t mapped_address,
                                 c10::Device device) {
  TORCH_CHECK(host.device().is_cpu() && host.is_contiguous() &&
                  host.scalar_type() == at::kChar && host.numel() > 0 &&
                  mapped_address > 0 && device.is_privateuseone() && device.has_index(),
              "HiSparse requires an int8 Host view with a live device mapping.");
  c10_npu::NPUGuard guard(device);
  auto retain_host = [host](void*) {};
  return at_npu::native::from_blob(reinterpret_cast<void*>(mapped_address),
                                   host.sizes(), host.strides(), 0, retain_host,
                                   host.options().device(device), device);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("hisparse_c8_host_view(Tensor host, int mapped_address, Device device) -> Tensor",
          &hisparse_c8_host_view);
  ops.def(
      "hisparse_fused_quant_lightning_indexer_manage(Tensor index_weights,"
      " Tensor query_dequant_scale, Tensor query,"
      " Tensor index_key_dequant_scale, Tensor index_key_cache,"
      " Tensor index_block_table, int kv_block_size, int resident_hot_block_null_value,"
      " Tensor resident_block_table, Tensor hot_block_table, Tensor actual_seq_lengths_query,"
      " Tensor actual_seq_lengths_key, Tensor num_valid_rows, Tensor is_first_fill,"
      " Tensor req_pool_entries, Tensor(a!) cache_slots_pool,"
      " Tensor(b!) topk_src_ids, Tensor(c!) topk_dst_slots,"
      " Tensor(d!) topk_miss_counts, Tensor(e!) miss_src_ids,"
      " Tensor(f!) miss_dst_slots, Tensor(g!) miss_counts) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, ops) {
  ops.impl("hisparse_fused_quant_lightning_indexer_manage", &hisparse_fused_quant_lightning_indexer_manage_torch_op);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
  ops.impl("hisparse_fused_quant_lightning_indexer_manage", &hisparse_fused_quant_lightning_indexer_manage_meta);
}

PYBIND11_MODULE(_hisparse_C, m) {
  m.doc() = "Ascend HiSparse C8 LIM and Copy-SFA";
}
