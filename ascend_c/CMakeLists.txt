# CMakeLists.txt -- hosts the three Ascend C sources in this directory and hands
# them to the Bisheng CCE compiler (ccec before CANN 8.0) as a custom target,
# the same way the CANN samples do: CMake never sees a device translation unit,
# it only shells out to the compiler and collects objects.
#
# NOT TESTED. The machine that wrote these files has no CANN toolkit and no NPU,
# so this project has never been configured, compiled or linked. Treat it as the
# intended build recipe, not as a working one.
cmake_minimum_required(VERSION 3.16)
project(dsv3_ascend_decode_c LANGUAGES CXX)

set(ASCEND_HOME "$ENV{ASCEND_HOME}" CACHE PATH "CANN toolkit root (/usr/local/Ascend/ascend-toolkit/latest)")
if(NOT EXISTS "${ASCEND_HOME}/include/kernel_operator.h")
  message(FATAL_ERROR "ASCEND_HOME does not look like a CANN install: '${ASCEND_HOME}'")
endif()

# CANN 8.0 ships the CCE front end as bin/bisheng; earlier toolkits call it
# compiler/bin/ccec. Both accept the same -xcce / --cce-aicore-* switches.
set(CCE_COMPILER "${ASCEND_HOME}/bin/bisheng")
if(NOT EXISTS "${CCE_COMPILER}")
  set(CCE_COMPILER "${ASCEND_HOME}/compiler/bin/ccec")
endif()

# Atlas 800I A2 / 910B: cube+vector, arch dav-c220. 310P would be dav-m300.
set(SOC_ARCH "dav-c220" CACHE STRING "aicore arch passed to --cce-aicore-arch")
set(KERNEL_SRCS fused_mla_decode mla_scan_absorbed moe_ffn_fused)

set(ASCENDC_OBJS "")
foreach(src ${KERNEL_SRCS})
  set(obj "${CMAKE_BINARY_DIR}/ascendc/${src}.o")
  add_custom_command(
    OUTPUT "${obj}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/ascendc"
    COMMAND ${CCE_COMPILER} -std=c++17 -xcce -O2
            --cce-aicore-arch=${SOC_ARCH}
            --cce-aicore-only
            -c "${CMAKE_CURRENT_SOURCE_DIR}/${src}.cpp" -o "${obj}"
            "-I${ASCEND_HOME}/include"
            "-I${ASCEND_HOME}/include/adv_api"
            "-I${ASCEND_HOME}/tikcpp/tikcfw"
            "-I${ASCEND_HOME}/tikcpp/tikcfw/interface"
            "-I${ASCEND_HOME}/tikcpp/tikcfw/impl"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${src}.cpp"
    COMMENT "cce ${src}.cpp -> ${src}.o (arch ${SOC_ARCH})"
    VERBATIM)
  list(APPEND ASCENDC_OBJS "${obj}")
endforeach()

# One object per kernel; a sample links them into its host library and registers
# each extern "C" __global__ __aicore__ entry point by name, so no link step is
# produced here. `cmake --build . --target ascendc` builds the objects only.
add_custom_target(ascendc ALL DEPENDS ${ASCENDC_OBJS})
