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
 * \file quant_matmul_int8_perchannel_mix_kernel.h
 * \brief MIX kernel for INT8 per-channel dequant matmul.
 *        AIC: cube (INT8 A@B -> INT32 L0C) + fixpipe L0C->AIV UB, cooperative with the AIV on
 *        the same core via CrossCore flags (AIC->AIV 0x8 on PIPE_FIX, AIV->AIC 0x9 on PIPE_V).
 *
 *        CV pipeline overlap per tile:
 *            AIC: [ Compute tile i+1 (pure cube, no UB) ][ wait AIV flag ][ fixpipe tile i+1 ]
 *            AIV: [ dequant tile i (reads UB)                        ][ set flag ]
 *        so the cube compute of the next tile overlaps the vector dequant of the previous one.
 */

#ifndef QUANT_MATMUL_INT8_PERCHANNEL_MIX_KERNEL_H
#define QUANT_MATMUL_INT8_PERCHANNEL_MIX_KERNEL_H

#include "kernel_operator.h"

#include "block/block_mmad.h"
#include "block/matmul_block_scheduler_swat.h"
#include "epilogue/quant_matmul_int8_perchannel_epilogue.h"
#include "utils/constant.h"

namespace QuantMatmulInt8Perchannel {

template <class ProblemShape, class BlockMmad, class BlockEpilogue>
class Int8PerchannelMixKernel {
public:
    __aicore__ inline Int8PerchannelMixKernel() {}
    __aicore__ inline ~Int8PerchannelMixKernel() {}

    using AType = typename BlockMmad::AType;
    using BType = typename BlockMmad::BType;
    using L0CType = typename BlockMmad::L0CType;
    using BlockMmadParams = typename BlockMmad::Params;
    static constexpr bool transA = BlockMmad::transA;
    static constexpr bool transB = BlockMmad::transB;
    using BlockSchedulerOp = Block::BlockSchedulerSwat<ProblemShape>;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;
    using EpilogueParams = typename BlockEpilogue::Params;

    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;

    using MakeLayoutA = typename BlockMmad::LayoutA;
    using MakeLayoutB = typename BlockMmad::LayoutB;

    struct QBMMTiling {
        uint32_t kAL1;
        uint32_t kBL1;
        uint32_t nBufferNum;
        uint32_t baseM;
        uint32_t baseN;
        uint32_t baseK;
        uint32_t dbL0c;
    };

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockSchedulerParams schParams;
        QBMMTiling qbmmParams;
        EpilogueParams epiParams;
    };

    // Cross-core sync flags: AIC sets 0x8 (PIPE_FIX) after the fixpipe write to UB;
    // AIV sets 0x9 (PIPE_V) after consuming the UB; AIC waits 0x9 before the next fixpipe.
    static constexpr uint16_t AIC_SYNC_AIV_FLAG = 0x8;
    static constexpr uint16_t AIV_SYNC_AIC_FLAG = 0x9;

    __aicore__ inline void operator()(const Params& params)
    {
        if ASCEND_IS_AIC {
            InitAic(params);
        }
        if ASCEND_IS_AIV {
            epilogueOp_.Init(params.epiParams);
        }
        Run(params);
    }

private:
    __aicore__ inline void InitAic(const Params& params)
    {
        aGmBase_ = reinterpret_cast<__gm__ AType*>(params.mmadParams.aGmAddr);
        bGmBase_ = reinterpret_cast<__gm__ BType*>(params.mmadParams.bGmAddr);
        problemShape_ = {params.problemShape.m, params.problemShape.n, params.problemShape.k};
        BlockShape l0TileShape{params.qbmmParams.baseM, params.qbmmParams.baseN, params.qbmmParams.baseK, 0};
        bool enableL0CPingPong = (params.qbmmParams.dbL0c > 1);
        mmadOp_.Init(problemShape_, l0TileShape, params.qbmmParams.kAL1, params.qbmmParams.kBL1,
                     params.qbmmParams.nBufferNum, enableL0CPingPong);
    }

    __aicore__ inline void Run(const Params& params)
    {
        // AIV block_idx is scaled by the task ratio; normalize it so AIC and AIV
        // iterate exactly the same tile sequence.
        int64_t curBlockIdx = AscendC::GetBlockIdx() / AscendC::GetTaskRatio();
        int64_t blockNum = AscendC::GetBlockNum();

        BlockSchedulerOp bs(params.problemShape, curBlockIdx, blockNum, params.schParams);
        int64_t tileNum = bs.GetTileNum();
        int64_t realBlockNum = bs.GetBlockNum(params.problemShape, blockNum);
        if (curBlockIdx >= realBlockNum) {
            return;
        }

        int64_t k = asc::te::get<IDX_K_IDX>(problemShape_);
        auto layoutA = MakeLayoutA{}(params.problemShape.m, params.problemShape.k);
        auto layoutB = MakeLayoutB{}(params.problemShape.k, params.problemShape.n);
        auto gmAFull = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(aGmBase_), layoutA);
        auto gmBFull = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>(bGmBase_), layoutB);

        bool hasBlock = false;
        for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum) {
            BlockShape singleShape = bs.GetBlockShape(tileIdx);
            if (AscendC::Std::get<MNK_M>(singleShape) <= 0 || AscendC::Std::get<MNK_N>(singleShape) <= 0) {
                break;
            }
            BlockCoord blockCoord = bs.GetBlockCoord(tileIdx);
            const int64_t mPos = AscendC::Std::get<MNK_M>(blockCoord);
            const int64_t nPos = AscendC::Std::get<MNK_N>(blockCoord);
            const int64_t curM = AscendC::Std::get<MNK_M>(singleShape);
            const int64_t curN = AscendC::Std::get<MNK_N>(singleShape);

            ProcessOneBlock(gmAFull, gmBFull, singleShape, mPos, nPos, curM, curN, k, hasBlock);
            hasBlock = true;
        }
        if ASCEND_IS_AIC {
            if (hasBlock) {
                // Consume the 0x9 set by the AIV for the last tile so no flag leaks
                // into the next kernel launch.
                AscendC::CrossCoreWaitFlag<0x2, PIPE_FIX>(AIV_SYNC_AIC_FLAG);
            }
        }
    }

    template <class GmTensorA, class GmTensorB>
    __aicore__ inline void ProcessOneBlock(const GmTensorA& gmAFull, const GmTensorB& gmBFull,
                                           const BlockShape& singleShape, int64_t mPos, int64_t nPos, int64_t curM,
                                           int64_t curN, int64_t k, bool hasBlock)
    {
        // INT32 row pitch of the fixpipe destination: aligned to 32B (8 INT32 elements).
        constexpr int64_t UB_I32_ALIGN = 32 / sizeof(int32_t);
        if ASCEND_IS_AIC {
            auto gmBlockA = gmAFull.slice(asc::te::make_coord(mPos, 0), asc::te::make_shape(curM, k));
            auto gmBlockB = gmBFull.slice(asc::te::make_coord(0, nPos), asc::te::make_shape(k, curN));

            // ubC: destination tensor on the AIV UB (tensor_api, local offset 0).
            // M aligned to 2 (split_m halves M), N pitch aligned to 8 INT32 (32B). Each AIV
            // receives curMAligned/2 rows with row pitch curNAligned; the epilogue reads the
            // same layout.
            const int64_t curNAligned = (curN + UB_I32_ALIGN - 1) / UB_I32_ALIGN * UB_I32_ALIGN;
            const int64_t curMAligned = (curM + 1) / 2 * 2;
            auto layoutUbC = asc::te::make_frame_layout<asc::te::nd_layout_ptn>(curMAligned, curNAligned);
            auto ubC = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::ub, L0CType>(0), layoutUbC);

            // Phase 1: pure cube accumulation, overlaps the AIV epilogue of the previous tile.
            mmadOp_.Compute(gmBlockA, gmBlockB, singleShape);

            // Phase 2: before overwriting the shared UB, wait for the AIV to consume the
            // previous tile (skipped for the first tile).
            if (hasBlock) {
                AscendC::CrossCoreWaitFlag<0x2, PIPE_FIX>(AIV_SYNC_AIC_FLAG);
            }
            mmadOp_.CopyL0C2Ub(ubC, singleShape);
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(AIC_SYNC_AIV_FLAG);
        }
        if ASCEND_IS_AIV {
            AscendC::CrossCoreWaitFlag<0x2, PIPE_V>(AIC_SYNC_AIV_FLAG);
            epilogueOp_(mPos, nPos, curM, curN);
            AscendC::CrossCoreSetFlag<0x2, PIPE_V>(AIV_SYNC_AIC_FLAG);
        }
    }

private:
    BlockMmad mmadOp_;
    BlockEpilogue epilogueOp_;
    TupleShape problemShape_{};
    __gm__ AType* aGmBase_{nullptr};
    __gm__ BType* bGmBase_{nullptr};
};

} // namespace QuantMatmulInt8Perchannel

#endif // QUANT_MATMUL_INT8_PERCHANNEL_MIX_KERNEL_H
