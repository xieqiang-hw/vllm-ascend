# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT AND NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

# A3 runs this ACLNN implementation directly. A5 also needs it for shapes
# outside the BF16 H64 pipeline's dispatch range.
add_op_to_compiled_list()
set(copy_sfa_op hisparse_fused_scatter_copy_quant_sparse_flash_attention)
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnn PRIVATE ${copy_sfa_op}_def.cpp)
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE ${copy_sfa_op} ACLNNTYPE aclnn)
endif()
