# SPDX-License-Identifier: Apache-2.0
# Keep the queue-aware adapter local to the fused operators. setup.py builds
# vllm_ascend_C explicitly and copies its native dependencies into the wheel.
set(lim_dir "${CMAKE_CURRENT_SOURCE_DIR}/../attention/nanovllm_hisparse_fused_quant_lightning_indexer_manage")
set(pipeline_dir "${CMAKE_CURRENT_SOURCE_DIR}/../attention/hisparse_fused_scatter_copy_quant_sparse_flash_attention/pipeline_a5")
pybind11_add_module(_hisparse_C NO_EXTRAS lim.cpp copy_sfa.cpp op_api_common.cpp)
target_include_directories(_hisparse_C BEFORE PRIVATE "${lim_dir}" "${pipeline_dir}")
target_include_directories(_hisparse_C PRIVATE "${TORCH_NPU_PATH}/include/third_party/acl/inc")
target_link_directories(_hisparse_C PRIVATE
    ${TORCH_LIBRARY_DIRS} "${TORCH_NPU_PATH}/lib" "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(_hisparse_C PRIVATE ${VLLM_ASCEND_C_COMMON_LIBS})
set_target_properties(_hisparse_C PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN;$ORIGIN/_cann_ops_custom/vendors/custom_transformer/op_api/lib")

if(SOC_VERSION MATCHES "^ascend950")
    target_compile_definitions(_hisparse_C PRIVATE NANOVLLM_LIM_ARCH35 COPY_SFA_HISPARSE_ARCH=310)
    find_program(HISPARSE_BISHENG bisheng HINTS "${ASCEND_HOME_PATH}/compiler/ccec_compiler/bin")
    if(NOT HISPARSE_BISHENG)
        message(FATAL_ERROR "Ascend 950 HiSparse requires bisheng. Source the CANN environment before building.")
    endif()

    # The A5 H64/BF16 pipeline uses a direct launch. The ACLNN fallback for
    # other query layouts lives in the same custom_transformer OPP as LIM.
    set(pipeline_so "${CMAKE_CURRENT_BINARY_DIR}/libvllm_hisparse_pipeline.so")
    set(pipeline_obj "${CMAKE_CURRENT_BINARY_DIR}/kernel.o")
    file(GLOB_RECURSE pipeline_headers CONFIGURE_DEPENDS "${pipeline_dir}/*.h")
    add_custom_command(
        OUTPUT "${pipeline_so}"
        BYPRODUCTS "${pipeline_obj}"
        COMMAND "${HISPARSE_BISHENG}" -fPIC --npu-arch=dav-3510 -c -O3 -std=c++17
                -x asc "${pipeline_dir}/kernel.asc" -o "${pipeline_obj}"
        COMMAND "${HISPARSE_BISHENG}" -shared -fPIC --npu-arch=dav-3510
                -o "${pipeline_so}" "${pipeline_obj}" -lm
                "-Wl,--version-script=${pipeline_dir}/exports.map" -Wl,-soname,libvllm_hisparse_pipeline.so
        DEPENDS "${pipeline_dir}/kernel.asc" "${pipeline_dir}/exports.map" ${pipeline_headers}
        VERBATIM)
    add_custom_target(hisparse_pipeline DEPENDS "${pipeline_so}")
    add_dependencies(_hisparse_C hisparse_pipeline)
    target_link_libraries(_hisparse_C PRIVATE "${pipeline_so}")
    install(FILES "${pipeline_so}" DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
else()
    target_compile_definitions(_hisparse_C PRIVATE COPY_SFA_HISPARSE_ARCH=220)
endif()

add_dependencies(vllm_ascend_C _hisparse_C)
install(TARGETS _hisparse_C LIBRARY DESTINATION "${VLLM_ASCEND_INSTALL_PATH}")
