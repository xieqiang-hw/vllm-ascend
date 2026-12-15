# SPDX-License-Identifier: Apache-2.0
if (NOT "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT AND NOT "ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    return()
endif()

add_op_to_compiled_list()
set(lim_op nanovllm_hisparse_fused_quant_lightning_indexer_manage)
if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnInner PRIVATE ${lim_op}_def.cpp)
    if ("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
        # opbuild compiles the same definition in two targets in the parent
        # project. Both must see the FP8 schema before generating ACLNN.
        set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/${lim_op}_def.cpp"
            TARGET_DIRECTORY op_host_aclnnInner
            APPEND PROPERTY COMPILE_DEFINITIONS NANOVLLM_LIM_ARCH35)
    endif()
endif()

add_ops_compile_options(
    OP_NAME NanovllmHisparseFusedQuantLightningIndexerManage
    OPTIONS --cce-auto-sync=off
            -Wno-deprecated-declarations
            -Werror
            -mllvm -cce-vf-remove-membar=false
            -mllvm -cce-aicore-hoist-movemask=false
            --op_relocatable_kernel_binary=true
)

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE ${lim_op} ACLNNTYPE aclnn_inner)
    if ("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
        # These object targets are shared with other attention operators.
        set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/hisparse_fused_quant_lightning_indexer_manage_tiling.cpp"
            TARGET_DIRECTORY ${OPHOST_NAME}_tiling_obj
            APPEND PROPERTY COMPILE_DEFINITIONS NANOVLLM_LIM_ARCH35)
        set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/hisparse_fused_quant_lightning_indexer_manage_infershape.cpp"
            TARGET_DIRECTORY ${OPHOST_NAME}_infer_obj
            APPEND PROPERTY COMPILE_DEFINITIONS NANOVLLM_LIM_ARCH35)
    endif()
endif()
