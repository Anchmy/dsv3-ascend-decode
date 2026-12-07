cmake_minimum_required(VERSION 3.16)
project(dsv3_ascend_decode_c LANGUAGES CXX)

set(RUN_MODE "npu" CACHE STRING "npu or sim")
set(SOC_VERSION "Ascend910B2" CACHE STRING "Ascend SoC")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest"
    CACHE PATH "CANN installation root")
option(MOE_SMOKE "Build the small self-checking MoE configuration and host test" ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(KERNEL_FILES ${CMAKE_CURRENT_SOURCE_DIR}/moe_ffn_fused.cpp)
include(cmake/npu_lib.cmake)

# Use the generated ACLRT_LAUNCH_KERNEL path validated on 910B2C. It supplies
# the system-workspace and tiling arguments expected by KFC Matmul.
ascendc_compile_definitions(ascendc_kernels_${RUN_MODE} PRIVATE
    HAVE_WORKSPACE
    HAVE_TILING)

if(MOE_SMOKE)
    set(MOE_DIM_DEFS DSV3_D_MODEL=64 DSV3_N_EXPERTS=8 DSV3_TOPK=2 DSV3_INTER=64)
else()
    set(MOE_DIM_DEFS DSV3_D_MODEL=7168 DSV3_N_EXPERTS=256 DSV3_TOPK=8 DSV3_INTER=2048)
endif()
ascendc_compile_definitions(ascendc_kernels_${RUN_MODE} PRIVATE ${MOE_DIM_DEFS})

if(MOE_SMOKE)
    add_executable(moe_ffn_check host/moe_ffn_check.cpp)
    target_compile_options(moe_ffn_check PRIVATE -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -Wall)
    target_compile_definitions(moe_ffn_check PRIVATE SOC_VERSION="${SOC_VERSION}" ${MOE_DIM_DEFS})
    target_link_libraries(moe_ffn_check PRIVATE
        host_intf_pub
        ascendc_kernels_${RUN_MODE}
        tiling_api
        register
        platform
        ascendalog
        dl)
endif()
