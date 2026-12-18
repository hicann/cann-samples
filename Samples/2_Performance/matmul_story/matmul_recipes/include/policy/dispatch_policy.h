/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dispatch_policy.h
 * \brief Dispatch policy tags used by the quantized matmul recipe kernels.
 */
#pragma once

#include <cstdint>

/**
 * @brief Dispatch tag for MX quantized matmul kernels that use the SWAT
 *        scheduling family.
 * @tparam FULL_LOAD_MODE_ Selects the execution mode: streaming or A-full-load.
 * @tparam STAGES_ Configures how many L1 pipeline stages the block MMAD
 *         implementation should provision for this dispatch path.
 */
template <uint64_t FULL_LOAD_MODE_, uint64_t STAGES_>
struct QuantMatmulMxMultiBlockWithSwat {
    static constexpr uint64_t fullLoadMode = FULL_LOAD_MODE_;
    static constexpr uint64_t stages = STAGES_;
};

/**
 * @brief Dispatch tag for Matmul matmul kernels that use the SWAT
 *        scheduling family.
 * @tparam SingleCoreShape Placeholder for the per-core tile shape recorded
 *         in the dispatch traits.
 * @tparam FULL_LOAD_MODE_ Selects the SWAT variant: streaming or A-full-load or B-full-load.
 */
template <uint64_t FULL_LOAD_MODE_>
struct MatmulMultiBlockWithSwat {
    static constexpr uint64_t fullLoadMode = FULL_LOAD_MODE_;
};

/**
 * @brief Dispatch tag for Matmul matmul kernels that use the StreamK
 *        scheduling family.
 */
struct MatmulMultiBlockWithStreamK {};

template <uint64_t FULL_LOAD_MODE_>
struct MatmulWithScale {
    static constexpr uint64_t fullLoadMode = FULL_LOAD_MODE_;
};

struct KernelMixMmadWithScaleMx {};

template <uint64_t FULL_LOAD_MODE_>
struct MatmulWithScaleMix {
    static constexpr uint64_t fullLoadMode = FULL_LOAD_MODE_;
};

/**
 * @brief Dispatch tag for the INT8 per-channel dequant MIX kernel: the AIC computes
 *        INT8 A@B into an INT32 L0C and fixpipes it to the AIV UB, where the AIV
 *        applies per-token x per-channel scales (no scale on the cube side).
 */
template <uint64_t FULL_LOAD_MODE_>
struct MatmulInt8Mix {
    static constexpr uint64_t fullLoadMode = FULL_LOAD_MODE_;
};

template <uint64_t L1_BUF_NUM_>
struct WeightQuantMatmulMxfp8Fp4DispatchPolicy {
    using ScheduleType = KernelMixMmadWithScaleMx;
    // L1 buffer count is fixed by the executable target.
    static constexpr uint64_t l1BufNum = L1_BUF_NUM_;
};
