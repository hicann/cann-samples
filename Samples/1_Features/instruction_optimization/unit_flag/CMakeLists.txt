# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

cann_sample_check_arch(dav-3510)

# unit_flag
add_executable(unit_flag main.asc)
target_link_directories(unit_flag PRIVATE ${ASCEND_DIR}/lib64)
target_compile_options(unit_flag PRIVATE
    "$<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${NPU_ARCH}>"
    "$<$<COMPILE_LANGUAGE:ASC>:-O3>"
)
target_link_libraries(unit_flag
    m
    dl
    platform
    tiling_api
    cann_samples::tensor_api
)

add_custom_command(
    TARGET unit_flag POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_CURRENT_SOURCE_DIR}/scripts/
        ${CMAKE_CURRENT_BINARY_DIR}
)

install(TARGETS unit_flag
    RUNTIME DESTINATION 1_Features/instruction_optimization/unit_flag
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/scripts/
    DESTINATION 1_Features/instruction_optimization/unit_flag
    FILES_MATCHING PATTERN "*"
)

cann_sample_install_matmul_profiler(1_Features/instruction_optimization/unit_flag)
