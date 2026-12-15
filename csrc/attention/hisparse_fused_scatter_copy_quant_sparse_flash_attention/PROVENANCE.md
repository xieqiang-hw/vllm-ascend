# HiSparse 通用 A3 / A5 实现来源

源仓：`ops_copysfa_c8_hisparse`，提交 `2486967510994e04879e0893e9f28a6b1cfc60ca`。
路径：`csrc/nanovllm_ascend_ops/ops/hisparse_fused_copy_sfa_c8/`。

保留源文件版权和许可证声明，许可证副本见本目录 `LICENSE`。
A5 arch35、common、Host 和共享契约最初来自上述提交。
另从同一源仓 `d862037b1ab654ca3cac2f271617d4f2c61a416a` 导入 `arch22/` 六个头文件，
并吸收 A3 `ascend910_93` 注册和 CANN `ASCEND910B` binary-sharing family 的 tiling 识别。
算子符号独立命名为 `HisparseFusedScatterCopyQuantSparseFlashAttention`，避免与原仓的旧 ABI 混淆。
新增 Resident null 标量属性及 tiling 字段，Source null=0、Hot 页 0 有效的规则不变。
arch22 使用本仓的 `residentNullValue` / `RowOffsetInRequest` 契约；大 Hot slot 的 owner
去重增加只读前序 query 查找，避免继承源仓将 slot ID 限制为 `<32768` 的实现限制。
Host 契约的两处 constexpr 等价改写为单 return，以兼容 msopgen 的 C++11 注册编译。
arch22 是 A3 INT8-C8 正式路径；arch35 是 A5 FP8-C8 兼容 fallback / 同输入基线。
A5 优化流水位于本算子目录的 `pipeline_a5/kernel.asc` 和 `pipeline_a5/pipeline/`，无需额外算子仓库。
