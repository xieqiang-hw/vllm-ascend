#include <array>
#include <cmath>
#include <climits>
#include <map>
#include <mutex>
#include <tuple>
#include <torch/extension.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"
#include "op_api_common.h"
#include "api.h"
#include "contract.h"
#include "architecture.h"

#ifndef COPY_SFA_HISPARSE_ARCH
#error "Copy-SFA requires a target architecture"
#endif

namespace {
#define ARGS const at::Tensor& q, const at::Tensor& hbm, const at::Tensor& dram, int64_t nullValue, \
    const at::Tensor& source, const at::Tensor& resident, const at::Tensor& hot, \
    const at::Tensor& ends, const at::Tensor& lens, const at::Tensor& fill, \
    const at::Tensor& src, const at::Tensor& dst, const at::Tensor& qm, \
    const at::Tensor& cs, const at::Tensor& cd, const at::Tensor& cc, double scale, const at::Tensor& out
#define VALUES q, hbm, dram, nullValue, source, resident, hot, ends, lens, fill, src, dst, qm, cs, cd, cc, scale, out

void Check(ARGS) {
    TORCH_CHECK(q.dim() == 3 && q.size(0) > 0 && q.size(2) == 576 && q.size(1) > 0 &&
        q.size(1) <= 128 && (q.size(1) & (q.size(1) - 1)) == 0,
        "query requires [T,H,576], H in {1,2,4,8,16,32,64,128}");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16, "query requires BF16/FP16");
    TORCH_CHECK(q.is_meta() || q.device().is_privateuseone(), "HiSparse requires NPU/Meta");
    TORCH_CHECK(ends.dim() == 1 && ends.numel() > 0 && ends.numel() <= INT32_MAX / 16 &&
        q.size(0) <= 16 * ends.numel(), "query ends requires [B], 0<T<=16B including graph capacity");
    int64_t b = ends.numel(), t = q.size(0);
    TORCH_CHECK(nullValue >= INT32_MIN && nullValue <= INT32_MAX, "resident_block_null_value must fit int32");
    for (auto kv : {&hbm, &dram}) {
        TORCH_CHECK(kv->dim() == 4 && kv->size(0) > 0 && kv->size(0) <= UINT32_MAX &&
            copy_sfa_hisparse::IsPageSize(kv->size(1)) && kv->size(2) == 1 && kv->size(3) == 656 &&
            kv->scalar_type() == at::kChar && kv->stride(3) == 1 && kv->stride(1) == 656 &&
            kv->stride(0) >= kv->size(1) * 656 && kv->stride(0) <= INT64_MAX / kv->size(0),
            "packed KV requires int8 [blocks,P,1,656], P=power-of-two 1..4096, dense token rows");
    }
    TORCH_CHECK(hbm.size(1) == dram.size(1), "HBM/DRAM require the same block_size");
    for (auto table : {&source, &resident, &hot})
        TORCH_CHECK(table->dim() == 2 && table->size(0) == b && table->size(1) > 0 &&
            table->size(1) <= INT32_MAX && table->stride(1) == 1 && table->stride(0) >= table->size(1),
            "three block tables require [B,W] and dense columns; widths/row strides may differ");
    for (auto v : {&ends, &lens, &fill, &cc})
        TORCH_CHECK(v->sizes() == at::IntArrayRef({b}), "request metadata requires [B]");
    TORCH_CHECK(qm.sizes() == at::IntArrayRef({t}), "topk_miss_counts requires [T]");
    for (auto v : {&src, &dst})
        TORCH_CHECK(v->sizes() == at::IntArrayRef({t, 1, 2048}), "TopK metadata requires [T,1,2048]");
    for (auto v : {&cs, &cd})
        TORCH_CHECK(v->sizes() == at::IntArrayRef({b, 1, 32768}), "copy plans require [B,1,32768]");
    for (auto v : {&source, &resident, &hot, &ends, &lens, &fill, &src, &dst, &qm, &cs, &cd, &cc})
        TORCH_CHECK(v->scalar_type() == at::kInt, "HiSparse metadata requires int32");
    TORCH_CHECK(out.sizes() == at::IntArrayRef({t, q.size(1), 512}) && out.scalar_type() == q.scalar_type(),
        "attention_out requires caller-owned [T,H,512], query dtype");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "scale_value must be finite float32");
    for (auto v : {&q, &hbm, &dram, &source, &resident, &hot, &ends, &lens, &fill, &src, &dst, &qm, &cs, &cd, &cc, &out})
        TORCH_CHECK(v->device() == q.device(), "all tensors including mapped DRAM must use the query device");
    for (auto v : {&q, &ends, &lens, &fill, &src, &dst, &qm, &cs, &cd, &cc, &out})
        TORCH_CHECK(v->is_contiguous(), "query/output/lengths/flags/plans must be contiguous");
}

// Separate fast/reference workspaces per device/stream. Capture allocation belongs
// to the graph pool; eager growth must never invalidate captured addresses.
template<int Kind> at::Tensor Workspace(uint64_t bytes, aclrtStream stream) {
    if (c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None)
        return AllocateOrderedWorkspace(bytes, stream);
    struct Cache { std::mutex mutex; std::map<std::pair<int, uintptr_t>, at::Tensor> buffers; };
    static auto* cache = new Cache;
    std::lock_guard<std::mutex> lock(cache->mutex);
    auto device = c10_npu::getCurrentNPUStream().device_index();
    auto& buffer = cache->buffers[{device, reinterpret_cast<uintptr_t>(stream)}];
    if (!buffer.defined() || static_cast<uint64_t>(buffer.numel()) < bytes)
        buffer = AllocateOrderedWorkspace(bytes, stream);
    return buffer;
}

void Reference(ARGS) {
    Check(VALUES);
    const c10_npu::OptionalNPUGuard guard(q.device());
    const char* soc = aclrtGetSocName();
    TORCH_CHECK(copy_sfa_hisparse::Architecture(soc) == COPY_SFA_HISPARSE_ARCH,
        "HiSparse build/device mismatch: built arch=", COPY_SFA_HISPARSE_ARCH,
        ", device=", soc ? soc : "unknown", ". Rebuild for ascend910_93 or ascend950.");
    auto keepalive = std::make_tuple(q, hbm, dram, source, resident, hot, ends, lens, fill,
                                   src, dst, qm, cs, cd, cc, out);
    auto allocate = [](uint64_t size, aclrtStream stream) { return Workspace<1>(size, stream); };
    int64_t hbmStride = hbm.stride(0), dramStride = dram.stride(0);
    int64_t sourceStride = source.stride(0), residentStride = resident.stride(0), hotStride = hot.stride(0);
    EXEC_NPU_CMD_ORDERED_IMPL(aclnnHisparseFusedScatterCopyQuantSparseFlashAttention, keepalive, allocate,
        q, hbm, dram, source, resident, hot, ends, lens, fill, src, dst, qm, cs, cd, cc,
        scale, hbmStride, dramStride, sourceStride, residentStride, hotStride, nullValue, out);
}

#if COPY_SFA_HISPARSE_ARCH == 310
CopySfaPipelineTensor Describe(const at::Tensor& tensor) {
    CopySfaPipelineTensor result{};
    result.data = tensor.data_ptr();
    for (int i = 0; i < tensor.dim(); ++i) { result.shape[i] = tensor.size(i); result.stride[i] = tensor.stride(i); }
    return result;
}
void UseStream(void* stream) {
    using Function = decltype(&aclrtUseStreamResInCurrentThread);
    static void* handle = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    static auto function = handle ? reinterpret_cast<Function>(dlsym(handle, "aclrtUseStreamResInCurrentThread")) : nullptr;
    TORCH_CHECK(function, "aclrtUseStreamResInCurrentThread is unavailable");
    TORCH_CHECK(function(stream) == ACL_SUCCESS, "aclrtUseStreamResInCurrentThread failed");
}
#endif
void Npu(ARGS) {
#if COPY_SFA_HISPARSE_ARCH == 220
    // Same caller-owned ABI/metadata contract; A3 decodes INT8 C8 in arch22.
    // No dav-3510 raw binary is linked into the A3 extension.
    Reference(VALUES);
#else
    Check(VALUES);
    // Shape/dtype-only dispatch is capture-safe. First-fill/miss/padding decisions
    // remain DEVICE-side and can change on every replay with the same graph.
    bool fast = static_cast<float>(scale) > 0 && q.scalar_type() == at::kBFloat16 && q.size(1) == 64 &&
        ends.numel() <= 128 && q.size(0) <= 2048 && resident.size(1) <= 8192 && hot.size(1) <= 8192 &&
        hbm.size(0) * hbm.size(1) <= INT32_MAX;
    if (!fast) { Reference(VALUES); return; }
    const c10_npu::OptionalNPUGuard guard(q.device());
    const char* soc = aclrtGetSocName();
    TORCH_CHECK(copy_sfa_hisparse::Architecture(soc) == COPY_SFA_HISPARSE_ARCH,
        "A5 HiSparse pipeline requires an Ascend950 build/device; got ", soc ? soc : "unknown");
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) UseStream(stream);
    auto workspace = Workspace<0>(CopySfaHisparseWorkspaceBytes(ends.numel(), q.size(0)), stream);
    std::array<at::Tensor, 17> keepalive{q, hbm, dram, source, resident, hot, ends, lens, fill,
                                      src, dst, qm, cs, cd, cc, out, workspace};
    std::array<CopySfaPipelineTensor, 17> tensors{};
    for (int i = 0; i < 17; ++i) tensors[i] = Describe(keepalive[i]);
    auto call = [tensors, keepalive, stream, nullValue, scale]() -> int {
        (void)keepalive;
        if (c10_npu::check_dequeue_need_use(stream)) UseStream(stream);
        int status = HisparseFusedScatterCopyQuantSparseFlashAttentionLaunch(stream, tensors.data(), int32_t(nullValue), float(scale));
        TORCH_CHECK(status == 0, "HisparseFusedScatterCopyQuantSparseFlashAttentionLaunch failed: ", status);
        return status;
    };
    at_npu::native::OpCommand::RunOpApiV2("HisparseFusedScatterCopyQuantSparseFlashAttention", call);
#endif
}
void Meta(ARGS) { Check(VALUES); }
#undef ARGS
#undef VALUES
}
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    const std::string args = "(Tensor query, Tensor(a!) hbm_kv_bytes, Tensor dram_kv_bytes, "
        "int resident_block_null_value, Tensor source_block_table, Tensor resident_block_table, Tensor hot_block_table, "
        "Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_key, Tensor is_first_fill, "
        "Tensor topk_src_ids, Tensor topk_dst_slots, Tensor topk_miss_counts, "
        "Tensor copy_src_ids, Tensor copy_dst_slots, Tensor copy_counts, float scale_value, "
        "Tensor(b!) attention_out) -> ()";
    m.def(("hisparse_fused_scatter_copy_quant_sparse_flash_attention" + args).c_str());
}
TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("hisparse_fused_scatter_copy_quant_sparse_flash_attention", &Npu);
}
TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("hisparse_fused_scatter_copy_quant_sparse_flash_attention", &Meta);
}
