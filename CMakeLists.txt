# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(hcu-linear-attention VERSION 0.1.0 LANGUAGES C CXX)

option(HCU_LA_HOST_ONLY "Build pure host C11/C++17 ABI validator and unit tests without HIP device compilation" OFF)
option(HCU_LA_BUILD_ASM_GATES "Emit gfx936/gfx938 device assembly (.asm) and run static ISA/occupancy gates" ON)
option(HCU_LA_BUILD_TESTS "Build C/C++ API and operator verification binaries" ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()

set(PROJECT_ROOT "${CMAKE_CURRENT_LIST_DIR}")
set(PROJECT_INC "${PROJECT_ROOT}/include")
set(PROJECT_CSRC "${PROJECT_ROOT}/csrc")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

set(HCU_LA_HOST_SRCS
    "${PROJECT_CSRC}/common/host_validate.cpp"
    "${PROJECT_CSRC}/common/autocp_plan.cpp"
    "${PROJECT_CSRC}/api/hcu_la_dispatch.cpp"
)

if (HCU_LA_HOST_ONLY)
    message(STATUS "HCU_LA_HOST_ONLY=ON: Building host-only ABI & validation library + tests")
    add_library(hcu_linear_attn SHARED ${HCU_LA_HOST_SRCS})
    target_include_directories(hcu_linear_attn
        PUBLIC "${PROJECT_INC}"
        PRIVATE "${PROJECT_CSRC}"
    )
    target_compile_definitions(hcu_linear_attn PRIVATE HCU_LA_HOST_STUB=1)
    target_compile_options(hcu_linear_attn PRIVATE -Wall -Wextra -Wdouble-promotion -Werror -fPIC)
    if (NOT APPLE)
        set(HOST_VERSION_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/hcu_linear_attn_host.lds")
        file(WRITE "${HOST_VERSION_SCRIPT}" "{\n  global:\n    hcu_la_*;\n  local:\n    *;\n};\n")
        target_link_options(hcu_linear_attn PRIVATE "-Wl,--version-script,${HOST_VERSION_SCRIPT}")
        set_target_properties(hcu_linear_attn PROPERTIES LINK_DEPENDS "${HOST_VERSION_SCRIPT}")
    endif()

    if (HCU_LA_BUILD_TESTS)
        add_executable(test_hcu_la_c11_header "${PROJECT_ROOT}/tests/cpp/test_hcu_la_c11_header.c")
        target_include_directories(test_hcu_la_c11_header PRIVATE "${PROJECT_INC}")
        target_compile_options(test_hcu_la_c11_header PRIVATE -Wall -Wextra -Werror -pedantic)
        add_test(NAME hcu_la_c11_header COMMAND test_hcu_la_c11_header)

        add_executable(test_hcu_la_c_api_host "${PROJECT_ROOT}/tests/cpp/test_hcu_la_c_api_host.cpp")
        target_link_libraries(test_hcu_la_c_api_host PRIVATE hcu_linear_attn)
        target_compile_options(test_hcu_la_c_api_host PRIVATE -Wall -Wextra -Wdouble-promotion -Werror -pedantic)
        add_test(NAME hcu_la_c_api_host COMMAND test_hcu_la_c_api_host)

        add_executable(test_kda_oracle_host "${PROJECT_ROOT}/tests/cpp/test_kda_e2e.cpp")
        target_link_libraries(test_kda_oracle_host PRIVATE hcu_linear_attn)
        target_compile_definitions(test_kda_oracle_host PRIVATE HCU_LA_HOST_STUB=1)
        target_compile_options(test_kda_oracle_host PRIVATE -Wall -Wextra -Wdouble-promotion -Werror)
        add_test(NAME kda_oracle_host COMMAND test_kda_oracle_host --oracle-self-test=1)
    endif()
    return()
endif()

# ---------------------------------------------------------------------------
# Device Build: Pure gfx936 / gfx938 HCU Backend
# ---------------------------------------------------------------------------
set(GFX_VERSION "938" CACHE STRING "Target HCU architecture (936 or 938)")
if (NOT GFX_VERSION MATCHES "^(936|938)$")
    message(FATAL_ERROR
        "Unsupported GFX_VERSION='${GFX_VERSION}'; supported targets are 936 and 938.")
endif()

set(ROCM_PATH "" CACHE PATH "ROCm or Hygon DTK installation root")
if (NOT ROCM_PATH)
    if (DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}/include/hip/hip_runtime.h")
        set(ROCM_PATH "$ENV{ROCM_PATH}")
    elseif (DEFINED ENV{HIP_PATH} AND EXISTS "$ENV{HIP_PATH}/include/hip/hip_runtime.h")
        set(ROCM_PATH "$ENV{HIP_PATH}")
    elseif (DEFINED ENV{DTK_ROOT} AND EXISTS "$ENV{DTK_ROOT}/include/hip/hip_runtime.h")
        set(ROCM_PATH "$ENV{DTK_ROOT}")
    elseif (EXISTS "/opt/rocm/include/hip/hip_runtime.h")
        set(ROCM_PATH "/opt/rocm")
    elseif (EXISTS "/opt/dtk/include/hip/hip_runtime.h")
        set(ROCM_PATH "/opt/dtk")
    else()
        file(GLOB _ROCM_CANDIDATES LIST_DIRECTORIES true "/opt/rocm-7*" "/opt/dtk-*")
        list(SORT _ROCM_CANDIDATES ORDER DESCENDING)
        foreach(_CAND ${_ROCM_CANDIDATES})
            if (NOT ROCM_PATH AND EXISTS "${_CAND}/include/hip/hip_runtime.h")
                set(ROCM_PATH "${_CAND}")
            endif()
        endforeach()
        if (NOT ROCM_PATH AND EXISTS "/opt/rocm-6.3.3/include/hip/hip_runtime.h")
            set(ROCM_PATH "/opt/rocm-6.3.3")
        elseif (NOT ROCM_PATH)
            set(ROCM_PATH "/opt/rocm")
        endif()
    endif()
endif()
message(STATUS "ROCM_PATH: ${ROCM_PATH}")

set(CLANG_TOOLCHAIN_DIR "" CACHE PATH "Optional LLVM/Clang toolchain directory")
if (DEFINED HCU_LA_LLVM_BIN_DIR AND NOT "${HCU_LA_LLVM_BIN_DIR}" STREQUAL "")
    set(HIP_CLANG_COMPILER "${HCU_LA_LLVM_BIN_DIR}/clang++" CACHE FILEPATH "HIP Clang++ compiler" FORCE)
elseif (CLANG_TOOLCHAIN_DIR AND EXISTS "${CLANG_TOOLCHAIN_DIR}/bin/clang++")
    set(HIP_CLANG_COMPILER "${CLANG_TOOLCHAIN_DIR}/bin/clang++" CACHE FILEPATH "HIP Clang++ compiler")
elseif (CLANG_TOOLCHAIN_DIR AND EXISTS "${CLANG_TOOLCHAIN_DIR}/clang++")
    set(HIP_CLANG_COMPILER "${CLANG_TOOLCHAIN_DIR}/clang++" CACHE FILEPATH "HIP Clang++ compiler")
elseif (DEFINED ENV{HIP_CLANG_PATH} AND EXISTS "$ENV{HIP_CLANG_PATH}/clang++")
    set(HIP_CLANG_COMPILER "$ENV{HIP_CLANG_PATH}/clang++" CACHE FILEPATH "HIP Clang++ compiler")
elseif (EXISTS "${ROCM_PATH}/aillvm/bin/clang++")
    set(HIP_CLANG_COMPILER "${ROCM_PATH}/aillvm/bin/clang++" CACHE FILEPATH "HIP Clang++ compiler")
elseif (EXISTS "${ROCM_PATH}/llvm/bin/clang++")
    set(HIP_CLANG_COMPILER "${ROCM_PATH}/llvm/bin/clang++" CACHE FILEPATH "HIP Clang++ compiler")
elseif (EXISTS "${ROCM_PATH}/lib/llvm/bin/clang++")
    set(HIP_CLANG_COMPILER "${ROCM_PATH}/lib/llvm/bin/clang++" CACHE FILEPATH "HIP Clang++ compiler")
elseif (EXISTS "${ROCM_PATH}/bin/clang++")
    set(HIP_CLANG_COMPILER "${ROCM_PATH}/bin/clang++" CACHE FILEPATH "HIP Clang++ compiler")
elseif (EXISTS "/opt/rocm-6.3.3/llvm/bin/clang++")
    set(HIP_CLANG_COMPILER "/opt/rocm-6.3.3/llvm/bin/clang++" CACHE FILEPATH "HIP Clang++ compiler")
else()
    set(HIP_CLANG_COMPILER "${ROCM_PATH}/llvm/bin/clang++" CACHE FILEPATH "HIP Clang++ compiler")
endif()
message(STATUS "HIP Clang++: ${HIP_CLANG_COMPILER} (GFX_VERSION=gfx${GFX_VERSION})")

find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(ROCM_INC "${ROCM_PATH}/include")
set(HCU_LA_EXTRA_HIP_FLAGS "" CACHE STRING "Optional extra HIP compiler flags")
set(GFX938_LLVM_EXTRA_FLAGS ${HCU_LA_EXTRA_HIP_FLAGS})
if (DEFINED HCU_LA_DEVICE_LIB_PATH AND NOT "${HCU_LA_DEVICE_LIB_PATH}" STREQUAL "")
    list(APPEND GFX938_LLVM_EXTRA_FLAGS "--rocm-device-lib-path=${HCU_LA_DEVICE_LIB_PATH}")
endif()

set(_PROBE_SRC "${CMAKE_CURRENT_BINARY_DIR}/_probe_768vgpr.hip")
set(_PROBE_ASM "${CMAKE_CURRENT_BINARY_DIR}/_probe_768vgpr.s")
file(WRITE "${_PROBE_SRC}" "extern \"C\" __attribute__((amdgpu_kernel)) void _probe_768vgpr() {}\n")
execute_process(
    COMMAND "${HIP_CLANG_COMPILER}" --no-default-config -x hip --cuda-device-only
            "--rocm-path=${ROCM_PATH}" "--offload-arch=gfx${GFX_VERSION}"
            -mllvm -support-768-vgprs=true -S "${_PROBE_SRC}" -o "${_PROBE_ASM}"
    RESULT_VARIABLE _PROBE_768_RC
    OUTPUT_QUIET
    ERROR_QUIET
)
file(REMOVE "${_PROBE_SRC}" "${_PROBE_ASM}")
if (_PROBE_768_RC EQUAL 0)
    list(APPEND GFX938_LLVM_EXTRA_FLAGS -mllvm -support-768-vgprs=true)
    message(STATUS "gfx${GFX_VERSION}: -mllvm -support-768-vgprs=true supported")
else()
    message(STATUS "gfx${GFX_VERSION}: -mllvm -support-768-vgprs=true not accepted by ${HIP_CLANG_COMPILER}; omitting")
endif()

set(COMMON_HIP_FLAGS
    --no-default-config
    -x hip
    -std=c++17
    -O3
    -fPIC
    "--rocm-path=${ROCM_PATH}"
    "--offload-arch=gfx${GFX_VERSION}"
    -D__HIP_PLATFORM_AMD__
    -DFLASHQLA_ARCH_GFX938=1
    -Wno-macro-redefined
    -fno-fast-math
    -ffp-contract=off
    -Wdouble-promotion
    -Werror=double-promotion
    "-I${PROJECT_INC}"
    "-I${PROJECT_CSRC}"
    "-I${ROCM_INC}"
    -include "${ROCM_INC}/hip/hip_runtime.h"
    ${GFX938_LLVM_EXTRA_FLAGS}
)

set(HOST_CXX_FLAGS
    -std=c++17
    -O3
    -fPIC
    -D__HIP_PLATFORM_AMD__
    -DFLASHQLA_ARCH_GFX938=1
    -Wall
    -Wextra
    -Wdouble-promotion
    -Werror=double-promotion
    "-I${PROJECT_INC}"
    "-I${PROJECT_CSRC}"
    "-I${ROCM_INC}"
)

set(ASM_DEVICE_FLAGS
    --cuda-device-only
    -fomit-frame-pointer
)

file(GLOB_RECURSE ALL_HEADERS
    "${PROJECT_INC}/*.h"
    "${PROJECT_CSRC}/*.h"
)

set(EMIT_ASM OFF)
if (HCU_LA_BUILD_ASM_GATES)
    set(EMIT_ASM ON)
endif()

set(KERNEL_OBJECTS "")
set(ASM_OUTPUTS "")

function(add_host_tu TU_NAME TU_SRC)
    set(TU_OBJ "${CMAKE_CURRENT_BINARY_DIR}/obj/${TU_NAME}.o")
    add_custom_command(
        OUTPUT "${TU_OBJ}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/obj"
        COMMAND "${HIP_CLANG_COMPILER}" ${HOST_CXX_FLAGS} -c "${TU_SRC}" -o "${TU_OBJ}"
        DEPENDS "${TU_SRC}" ${ALL_HEADERS}
        COMMENT "Building host TU ${TU_NAME}.o"
        VERBATIM
    )
    set(KERNEL_OBJECTS ${KERNEL_OBJECTS} "${TU_OBJ}" PARENT_SCOPE)
endfunction()

function(add_hip_tu TU_NAME TU_SRC)
    set(TU_OBJ "${CMAKE_CURRENT_BINARY_DIR}/obj/${TU_NAME}.o")
    if (EMIT_ASM)
        set(TU_ASM "${CMAKE_CURRENT_BINARY_DIR}/${TU_NAME}.asm")
        add_custom_command(
            OUTPUT "${TU_OBJ}" "${TU_ASM}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/obj"
            COMMAND "${HIP_CLANG_COMPILER}" ${COMMON_HIP_FLAGS} -c "${TU_SRC}" -o "${TU_OBJ}"
            COMMAND "${HIP_CLANG_COMPILER}" ${COMMON_HIP_FLAGS} ${ASM_DEVICE_FLAGS} -S "${TU_SRC}" -o "${TU_ASM}"
            DEPENDS "${TU_SRC}" ${ALL_HEADERS}
            COMMENT "Building device TU ${TU_NAME}.o and ${TU_NAME}.asm"
            VERBATIM
        )
        set(ASM_OUTPUTS ${ASM_OUTPUTS} "${TU_ASM}" PARENT_SCOPE)
    else()
        add_custom_command(
            OUTPUT "${TU_OBJ}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/obj"
            COMMAND "${HIP_CLANG_COMPILER}" ${COMMON_HIP_FLAGS} -c "${TU_SRC}" -o "${TU_OBJ}"
            DEPENDS "${TU_SRC}" ${ALL_HEADERS}
            COMMENT "Building device TU ${TU_NAME}.o"
            VERBATIM
        )
    endif()
    set(KERNEL_OBJECTS ${KERNEL_OBJECTS} "${TU_OBJ}" PARENT_SCOPE)
endfunction()

# Pure-host unified API, validation & GDN C11 bridge TUs
add_host_tu("host_validate"    "${PROJECT_CSRC}/common/host_validate.cpp")
add_host_tu("autocp_plan"      "${PROJECT_CSRC}/common/autocp_plan.cpp")
add_host_tu("hcu_la_dispatch"  "${PROJECT_CSRC}/api/hcu_la_dispatch.cpp")
add_host_tu("gdn_dispatch"     "${PROJECT_CSRC}/ops/gdn/gdn_dispatch.cpp")

# gfx936 / gfx938 GDN device TUs
add_hip_tu("flash_gfx938_api"               "${PROJECT_CSRC}/ops/gdn/gfx936-gfx938/flash_gfx938_api.cpp")
add_hip_tu("flash_fwd_decode_gfx938"        "${PROJECT_CSRC}/ops/gdn/gfx936-gfx938/flash_fwd_decode_gfx938.cpp")
add_hip_tu("flash_fwd_verify_gfx938"        "${PROJECT_CSRC}/ops/gdn/gfx936-gfx938/flash_fwd_verify_gfx938.cpp")
add_hip_tu("flash_fwd_super_decode_gfx938"  "${PROJECT_CSRC}/ops/gdn/gfx936-gfx938/flash_fwd_super_decode_gfx938.cpp")
add_hip_tu("flash_fwd_rmsnorm_gated_gfx938" "${PROJECT_CSRC}/ops/gdn/gfx936-gfx938/flash_fwd_rmsnorm_gated_gfx938.cpp")
add_hip_tu("flash_fwd_ag_gfx938"            "${PROJECT_CSRC}/ops/gdn/gfx936-gfx938/flash_fwd_ag_gfx938.cpp")
add_hip_tu("flash_fwd_chunk_gfx938"         "${PROJECT_CSRC}/ops/gdn/gfx936-gfx938/flash_fwd_chunk_gfx938.cpp")
add_hip_tu("flash_bwd_gfx938"               "${PROJECT_CSRC}/ops/gdn/gfx936-gfx938/flash_bwd_gfx938.cpp")

# gfx936 / gfx938 KDA, Mamba-2, GDP, and GDN-2 dispatch + modular device TUs
include("${PROJECT_CSRC}/ops/kda/sources.cmake")
include("${PROJECT_CSRC}/ops/mamba2/sources.cmake")
include("${PROJECT_CSRC}/ops/gdp/sources.cmake")
include("${PROJECT_CSRC}/ops/gdn2/sources.cmake")

set(STATIC_LIB "${CMAKE_CURRENT_BINARY_DIR}/libhcu_linear_attn.a")
set(SHARED_LIB "${CMAKE_CURRENT_BINARY_DIR}/libhcu_linear_attn.so")
set(VERSION_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/hcu_linear_attn.lds")
file(WRITE "${VERSION_SCRIPT}" "{\n  global:\n    hcu_la_*;\n  local:\n    *;\n};\n")

get_filename_component(_HIP_CLANG_BIN_DIR "${HIP_CLANG_COMPILER}" DIRECTORY)
if (EXISTS "${_HIP_CLANG_BIN_DIR}/llvm-ar")
    set(LLVM_AR "${_HIP_CLANG_BIN_DIR}/llvm-ar" CACHE FILEPATH "LLVM archiver")
elseif (EXISTS "${ROCM_PATH}/aillvm/bin/llvm-ar")
    set(LLVM_AR "${ROCM_PATH}/aillvm/bin/llvm-ar" CACHE FILEPATH "LLVM archiver")
elseif (EXISTS "${ROCM_PATH}/llvm/bin/llvm-ar")
    set(LLVM_AR "${ROCM_PATH}/llvm/bin/llvm-ar" CACHE FILEPATH "LLVM archiver")
elseif (EXISTS "/opt/rocm-6.3.3/llvm/bin/llvm-ar")
    set(LLVM_AR "/opt/rocm-6.3.3/llvm/bin/llvm-ar" CACHE FILEPATH "LLVM archiver")
else()
    set(LLVM_AR "${ROCM_PATH}/llvm/bin/llvm-ar" CACHE FILEPATH "LLVM archiver")
endif()

add_custom_command(
    OUTPUT "${STATIC_LIB}"
    COMMAND "${LLVM_AR}" rcs "${STATIC_LIB}" ${KERNEL_OBJECTS}
    DEPENDS ${KERNEL_OBJECTS} ${ASM_OUTPUTS}
    COMMENT "Archiving libhcu_linear_attn.a"
    VERBATIM
)

add_custom_command(
    OUTPUT "${SHARED_LIB}"
    COMMAND "${HIP_CLANG_COMPILER}" --no-default-config --hip-link -shared -fPIC
            "--rocm-path=${ROCM_PATH}" "--offload-arch=gfx${GFX_VERSION}"
            ${KERNEL_OBJECTS} "-L${ROCM_PATH}/lib" "-Wl,-rpath,${ROCM_PATH}/lib"
            "-Wl,--version-script,${VERSION_SCRIPT}"
            -o "${SHARED_LIB}"
    DEPENDS ${KERNEL_OBJECTS} ${ASM_OUTPUTS} "${VERSION_SCRIPT}"
    COMMENT "Linking libhcu_linear_attn.so"
    VERBATIM
)

set(LIB_ARTIFACTS "${STATIC_LIB}" "${SHARED_LIB}" ${ASM_OUTPUTS})

if (EMIT_ASM)
    set(ISA_STAMP "${CMAKE_CURRENT_BINARY_DIR}/.gfx${GFX_VERSION}_isa_gate.stamp")
    add_custom_command(
        OUTPUT "${ISA_STAMP}"
        COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_ROOT}/gates/check_asm_gates_gfx938.py"
                --build-dir "${CMAKE_CURRENT_BINARY_DIR}" --arch "gfx${GFX_VERSION}"
        COMMAND "${CMAKE_COMMAND}" -E touch "${ISA_STAMP}"
        DEPENDS "${SHARED_LIB}" ${ASM_OUTPUTS} "${PROJECT_ROOT}/gates/check_asm_gates_gfx938.py"
        COMMENT "Auditing gfx${GFX_VERSION} ISA, 0-spill, LDS<=32 KiB, occupancy, and <=32 KiB .text gates"
        VERBATIM
    )
    list(APPEND LIB_ARTIFACTS "${ISA_STAMP}")
endif()

add_custom_target(hcu_linear_attn_all ALL DEPENDS ${LIB_ARTIFACTS})

if (HCU_LA_BUILD_TESTS)
    add_executable(test_hcu_la_c11_header "${PROJECT_ROOT}/tests/cpp/test_hcu_la_c11_header.c")
    target_include_directories(test_hcu_la_c11_header PRIVATE "${PROJECT_INC}")
    target_compile_options(test_hcu_la_c11_header PRIVATE -Wall -Wextra -Werror -pedantic)

    set(HOST_API_OBJ "${CMAKE_CURRENT_BINARY_DIR}/obj/test_hcu_la_c_api_host.o")
    set(HOST_API_EXE "${CMAKE_CURRENT_BINARY_DIR}/test_hcu_la_c_api_host")
    add_custom_command(
        OUTPUT "${HOST_API_EXE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/obj"
        COMMAND "${HIP_CLANG_COMPILER}" -std=c++17 -O2 -D__HIP_PLATFORM_AMD__
                -Wall -Wextra -Wdouble-promotion
                "-I${PROJECT_INC}" "-I${ROCM_INC}"
                -c "${PROJECT_ROOT}/tests/cpp/test_hcu_la_c_api_host.cpp" -o "${HOST_API_OBJ}"
        COMMAND "${HIP_CLANG_COMPILER}" --no-default-config --hip-link "--rocm-path=${ROCM_PATH}"
                "${HOST_API_OBJ}"
                "-L${CMAKE_CURRENT_BINARY_DIR}" "-L${ROCM_PATH}/lib"
                "-Wl,-rpath,${CMAKE_CURRENT_BINARY_DIR}" "-Wl,-rpath,${ROCM_PATH}/lib"
                -l:libhcu_linear_attn.so
                -o "${HOST_API_EXE}"
        DEPENDS "${PROJECT_ROOT}/tests/cpp/test_hcu_la_c_api_host.cpp" "${SHARED_LIB}" ${ALL_HEADERS}
        COMMENT "Building test_hcu_la_c_api_host"
        VERBATIM
    )
    add_custom_target(test_hcu_la_c_api_host_target ALL DEPENDS "${HOST_API_EXE}")
    add_dependencies(test_hcu_la_c_api_host_target hcu_linear_attn_all)

    set(GDN_TEST_OBJ "${CMAKE_CURRENT_BINARY_DIR}/obj/test_gdn_e2e.o")
    set(GDN_TEST_EXE "${CMAKE_CURRENT_BINARY_DIR}/test_gdn_e2e")
    add_custom_command(
        OUTPUT "${GDN_TEST_EXE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/obj"
        COMMAND "${HIP_CLANG_COMPILER}" --no-default-config -x hip -std=c++17 -O3
                "--rocm-path=${ROCM_PATH}" "--offload-arch=gfx${GFX_VERSION}"
                -D__HIP_PLATFORM_AMD__
                -DFLASHQLA_ARCH_GFX938=1 -Wno-macro-redefined -fno-fast-math -ffp-contract=off -Wdouble-promotion
                "-I${PROJECT_INC}" "-I${PROJECT_CSRC}"
                "-I${PROJECT_ROOT}/tests/gdn" "-I${ROCM_INC}"
                -include "${ROCM_INC}/hip/hip_runtime.h"
                ${GFX938_LLVM_EXTRA_FLAGS}
                -c "${PROJECT_ROOT}/tests/gdn/test_gdn_e2e.cpp" -o "${GDN_TEST_OBJ}"
        COMMAND "${HIP_CLANG_COMPILER}" --no-default-config --hip-link
                "--rocm-path=${ROCM_PATH}" "--offload-arch=gfx${GFX_VERSION}"
                "${GDN_TEST_OBJ}" "${STATIC_LIB}" "-L${ROCM_PATH}/lib" "-Wl,-rpath,${ROCM_PATH}/lib"
                -o "${GDN_TEST_EXE}"
        DEPENDS hcu_linear_attn_all "${PROJECT_ROOT}/tests/gdn/test_gdn_e2e.cpp" "${STATIC_LIB}" ${ALL_HEADERS}
                "${PROJECT_ROOT}/tests/gdn/common/token_anchor.h"
                "${PROJECT_ROOT}/tests/gdn/common/fixture_hash_sha256.h"
                "${PROJECT_ROOT}/tests/gdn/common/sol16_domain.h"
                "${PROJECT_ROOT}/tests/gdn/common/sol16_domain.def"
        COMMENT "Building test_gdn_e2e"
        VERBATIM
    )
    add_custom_target(test_gdn_e2e_target ALL DEPENDS "${GDN_TEST_EXE}")

    set(KDA_TEST_OBJ "${CMAKE_CURRENT_BINARY_DIR}/obj/test_kda_e2e.o")
    set(KDA_TEST_EXE "${CMAKE_CURRENT_BINARY_DIR}/test_kda_e2e")
    add_custom_command(
        OUTPUT "${KDA_TEST_EXE}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/obj"
        COMMAND "${HIP_CLANG_COMPILER}" --no-default-config -x hip -std=c++17 -O3
                "--rocm-path=${ROCM_PATH}" "--offload-arch=gfx${GFX_VERSION}"
                -D__HIP_PLATFORM_AMD__
                -DFLASHQLA_ARCH_GFX938=1 -Wno-macro-redefined -fno-fast-math -ffp-contract=off -Wdouble-promotion
                "-I${PROJECT_INC}" "-I${PROJECT_CSRC}" "-I${ROCM_INC}"
                -include "${ROCM_INC}/hip/hip_runtime.h"
                ${GFX938_LLVM_EXTRA_FLAGS}
                -c "${PROJECT_ROOT}/tests/cpp/test_kda_e2e.cpp" -o "${KDA_TEST_OBJ}"
        COMMAND "${HIP_CLANG_COMPILER}" --no-default-config --hip-link
                "--rocm-path=${ROCM_PATH}" "--offload-arch=gfx${GFX_VERSION}"
                "${KDA_TEST_OBJ}" "${STATIC_LIB}" "-L${ROCM_PATH}/lib" "-Wl,-rpath,${ROCM_PATH}/lib"
                -o "${KDA_TEST_EXE}"
        DEPENDS hcu_linear_attn_all "${PROJECT_ROOT}/tests/cpp/test_kda_e2e.cpp" "${STATIC_LIB}" ${ALL_HEADERS}
        COMMENT "Building test_kda_e2e"
        VERBATIM
    )
    add_custom_target(test_kda_e2e_target ALL DEPENDS "${KDA_TEST_EXE}")
endif()
