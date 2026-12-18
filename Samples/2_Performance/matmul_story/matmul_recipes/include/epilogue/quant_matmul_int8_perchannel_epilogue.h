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
 * \file quant_matmul_int8_perchannel_epilogue.h
 * \brief INT8 per-channel dequant epilogue (AIV side, RegBase VF).
 *        The AIC fixpipes the INT32 accumulator tile into this AIV's UB (M halved by
 *        dual_dst_mode::split_m, row pitch CeilAlign(curN, 8) INT32 elements = 32B).
 *        A __simd_vf__ RegBase function dequantizes row by row in registers:
 *            fp32(acc) --(* scaleB[n])--> --(* scaleA[m])--> bf16 --> UB
 */

#ifndef QUANT_MATMUL_INT8_PERCHANNEL_EPILOGUE_H
#define QUANT_MATMUL_INT8_PERCHANNEL_EPILOGUE_H

#include "kernel_operator.h"

namespace QuantMatmulInt8Perchannel {

// 32B alignment in elements: INT32/FP32 -> 8, BF16 -> 16.
constexpr uint32_t ALIGN_INT32 = 32 / sizeof(int32_t);
constexpr uint32_t ALIGN_FP32 = 32 / sizeof(float);
constexpr uint32_t ALIGN_BF16 = 32 / sizeof(bfloat16_t);

// Register Cast traits: int32 -> fp32 (exact for |acc| < 2^24) and fp32 -> bf16.
constexpr AscendC::Reg::CastTrait DQ_CT_S32_2_FP32 = {AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN,
                                                      AscendC::Reg::MaskMergeMode::ZEROING,
                                                      AscendC::RoundMode::CAST_ROUND};
constexpr AscendC::Reg::CastTrait DQ_CT_FP32_2_BF16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                       AscendC::Reg::MaskMergeMode::ZEROING,
                                                       AscendC::RoundMode::CAST_RINT};

// Whole-tile VF dequant (RegBase): for each row, fp32(int32 acc) * scaleB[n] * scaleA[m] -> bf16.
__simd_vf__ inline void VFDequantTile(__ubuf__ int32_t* accUbAddr, __ubuf__ float* scaleBUbAddr,
                                      __ubuf__ float* scaleAUbAddr, __ubuf__ bfloat16_t* outUbAddr, uint32_t mInVec,
                                      uint32_t nAlignedI32, uint32_t nAlignedB16, uint32_t eleNumPerVf,
                                      uint16_t nLoopCnt)
{
    for (uint32_t mIdx = 0; mIdx < mInVec; ++mIdx) {
        uint32_t rowAccOff = mIdx * nAlignedI32;
        uint32_t rowOutOff = mIdx * nAlignedB16;
        for (uint16_t vfBlockIdx = 0; vfBlockIdx < nLoopCnt; ++vfBlockIdx) {
            uint32_t remain = nAlignedI32 - vfBlockIdx * eleNumPerVf;
            AscendC::Reg::MaskReg maskN = AscendC::Reg::UpdateMask<float>(remain);
            uint32_t blockOffset = vfBlockIdx * eleNumPerVf;

            AscendC::Reg::RegTensor<int32_t> accReg;
            AscendC::Reg::LoadAlign<int32_t, AscendC::Reg::LoadDist::DIST_NORM>(accReg,
                                                                                accUbAddr + rowAccOff + blockOffset);

            AscendC::Reg::RegTensor<float> f32Reg;
            AscendC::Reg::Cast<float, int32_t, DQ_CT_S32_2_FP32>(f32Reg, accReg, maskN);

            AscendC::Reg::RegTensor<float> scaleBReg;
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(scaleBReg, scaleBUbAddr + blockOffset);
            AscendC::Reg::Mul(f32Reg, f32Reg, scaleBReg, maskN);

            AscendC::Reg::RegTensor<float> scaleAReg;
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(scaleAReg, scaleAUbAddr + mIdx);
            AscendC::Reg::Mul(f32Reg, f32Reg, scaleAReg, maskN);

            AscendC::Reg::RegTensor<bfloat16_t> bf16Reg;
            AscendC::Reg::Cast<bfloat16_t, float, DQ_CT_FP32_2_BF16>(bf16Reg, f32Reg, maskN);
            AscendC::Reg::StoreAlign<bfloat16_t, AscendC::Reg::StoreDist::DIST_PACK_B32>(
                outUbAddr + rowOutOff + blockOffset, bf16Reg, maskN);
        }
    }
}

class QuantMatmulInt8PerchannelEpilogue {
public:
    struct Params {
        GM_ADDR scaleAGmAddr{nullptr};
        GM_ADDR scaleBGmAddr{nullptr};
        GM_ADDR outGmAddr{nullptr};
        int64_t m{0};
        int64_t n{0};
        int64_t baseM{0};
        int64_t baseN{0};
    };

    __aicore__ inline QuantMatmulInt8PerchannelEpilogue() {}
    __aicore__ inline ~QuantMatmulInt8PerchannelEpilogue()
    {
        if ASCEND_IS_AIV {
            if (mutexAllocated_) {
                AscendC::ReleaseMutexID(scaleMutex_);
                AscendC::ReleaseMutexID(outMutex_);
            }
        }
    }

    __aicore__ inline void Init(const Params& params)
    {
        m_ = params.m;
        n_ = params.n;
        baseM_ = params.baseM;
        baseN_ = params.baseN;

        scaleAGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.scaleAGmAddr), m_);
        scaleBGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.scaleBGmAddr), n_);
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.outGmAddr), m_ * n_);

        if ASCEND_IS_AIV {
            scaleMutex_ = AscendC::AllocMutexID();
            outMutex_ = AscendC::AllocMutexID();
            mutexAllocated_ = true;
        }

        subBlockIdx_ = AscendC::GetSubBlockIdx();
        // One AIV receives CeilDiv(baseM, 2) rows of the fixpipe tile (split_m).
        uint32_t mForSingleVec = (static_cast<uint32_t>(baseM_) + 1) / 2;
        nAlignCapI32_ = (static_cast<uint32_t>(baseN_) + ALIGN_INT32 - 1) / ALIGN_INT32 * ALIGN_INT32;
        nAlignCapB16_ = (static_cast<uint32_t>(baseN_) + ALIGN_BF16 - 1) / ALIGN_BF16 * ALIGN_BF16;
        mAlignF_ = (mForSingleVec + ALIGN_FP32 - 1) / ALIGN_FP32 * ALIGN_FP32;

        // UB layout of one AIV (all regions 32B aligned):
        // [0, l0cUbBytes_)               : INT32 accumulator tile written by the AIC fixpipe
        // [scaleBOffset_, +nAlignCapI32*4): FP32 per-channel scale chunk of the current tile
        // [scaleAOffset_, +mAlignF*4)    : FP32 per-token scale segment of this AIV's rows
        // [bf16TileOffset_, +mForSingleVec*nAlignCapB16*2) : BF16 output tile (single 2D copy-out)
        l0cUbBytes_ = static_cast<uint64_t>(mForSingleVec) * nAlignCapI32_ * sizeof(int32_t);
        scaleBOffset_ = l0cUbBytes_;
        scaleAOffset_ = scaleBOffset_ + static_cast<uint64_t>(nAlignCapI32_) * sizeof(float);
        bf16TileOffset_ = scaleAOffset_ + static_cast<uint64_t>(mAlignF_) * sizeof(float);
        bf16TileBytes_ = static_cast<uint64_t>(mForSingleVec) * nAlignCapB16_ * sizeof(bfloat16_t);
    }

    __aicore__ inline void operator()(int64_t mPos, int64_t nPos, int64_t curM, int64_t curN)
    {
        if ASCEND_IS_AIC {
            return;
        }

        // split_m: sub-block 0 owns rows [0, CeilDiv(curM,2)), sub-block 1 the rest.
        int64_t halfM = (curM + 1) / 2;
        int64_t mInVec = (subBlockIdx_ == 1) ? (curM - halfM) : halfM;
        int64_t mOffset = static_cast<int64_t>(subBlockIdx_) * halfM;
        if (mInVec <= 0) {
            return;
        }

        uint32_t nAlignedI32 = (static_cast<uint32_t>(curN) + ALIGN_INT32 - 1) / ALIGN_INT32 * ALIGN_INT32;
        uint32_t nAlignedB16 = (static_cast<uint32_t>(curN) + ALIGN_BF16 - 1) / ALIGN_BF16 * ALIGN_BF16;
        uint32_t curNBytesF = static_cast<uint32_t>(curN) * sizeof(float);
        uint32_t curNBytesB = static_cast<uint32_t>(curN) * sizeof(bfloat16_t);
        uint32_t curMBytesA = static_cast<uint32_t>(mInVec) * sizeof(float);

        AscendC::LocalTensor<float> scaleBUb(AscendC::TPosition::VECCALC, scaleBOffset_,
                                             static_cast<uint32_t>(nAlignCapI32_));
        AscendC::LocalTensor<float> scaleAUb(AscendC::TPosition::VECCALC, scaleAOffset_,
                                             static_cast<uint32_t>(mAlignF_));
        AscendC::LocalTensor<bfloat16_t> bf16Tile(AscendC::TPosition::VECCALC, bf16TileOffset_,
                                                  static_cast<uint32_t>(mInVec) * nAlignedB16);

        // Load per-channel scaleB chunk and this AIV's per-token scaleA segment once per tile.
        AscendC::Mutex::Lock<PIPE_MTE2>(scaleMutex_);
        AscendC::DataCopyPad(scaleBUb, scaleBGm_[nPos], {1, curNBytesF, 0, 0, 0}, {false, 0, 0, 0});
        AscendC::DataCopyPad(scaleAUb, scaleAGm_[mPos + mOffset], {1, curMBytesA, 0, 0, 0}, {false, 0, 0, 0});
        AscendC::Mutex::Unlock<PIPE_MTE2>(scaleMutex_);

        uint32_t eleNumPerVf = asc_get_vf_len() / sizeof(float);
        uint16_t nLoopCnt = static_cast<uint16_t>((nAlignedI32 + eleNumPerVf - 1) / eleNumPerVf);

        AscendC::Mutex::Lock<PIPE_V>(scaleMutex_);
        AscendC::Mutex::Lock<PIPE_V>(outMutex_);
        asc_vf_call<VFDequantTile>(GetUbAddr<int32_t>(0), GetUbAddr<float>(scaleBOffset_),
                                   GetUbAddr<float>(scaleAOffset_), GetUbAddr<bfloat16_t>(bf16TileOffset_),
                                   static_cast<uint32_t>(mInVec), nAlignedI32, nAlignedB16, eleNumPerVf, nLoopCnt);
        AscendC::Mutex::Unlock<PIPE_V>(outMutex_);
        AscendC::Mutex::Unlock<PIPE_V>(scaleMutex_);

        // Copy-out of the whole tile: all row copies are issued back-to-back with a single
        // V->MTE3 / MTE3->V lifecycle pair per tile (per-row flag round trips would serialize
        // the AIV and stall the AIC pipeline). MTE3 drains the copies while the AIC computes
        // the next tile.
        AscendC::Mutex::Lock<PIPE_MTE3>(outMutex_);
        for (int64_t mIdx = 0; mIdx < mInVec; mIdx++) {
            int64_t row = mPos + mOffset + mIdx;
            AscendC::DataCopyPad(outGm_[row * n_ + nPos], bf16Tile[mIdx * nAlignedB16], {1, curNBytesB, 0, 0, 0});
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(outMutex_);
    }

private:
    // UB address resolution: bank 0 base + byte offset.
    template <class T>
    __aicore__ inline static __ubuf__ T* GetUbAddr(uint64_t byteOffset)
    {
        return reinterpret_cast<__ubuf__ T*>(asc_get_phy_buf_addr(0) + byteOffset);
    }

    int64_t m_{0};
    int64_t n_{0};
    int64_t baseM_{0};
    int64_t baseN_{0};
    uint32_t nAlignCapI32_{0};
    uint32_t nAlignCapB16_{0};
    uint32_t mAlignF_{0};
    uint32_t subBlockIdx_{0};
    uint8_t scaleMutex_{0};
    uint8_t outMutex_{0};
    bool mutexAllocated_{false};

    uint64_t l0cUbBytes_{0};
    uint64_t scaleBOffset_{0};
    uint64_t scaleAOffset_{0};
    uint64_t bf16TileOffset_{0};
    uint64_t bf16TileBytes_{0};

    AscendC::GlobalTensor<float> scaleAGm_;
    AscendC::GlobalTensor<float> scaleBGm_;
    AscendC::GlobalTensor<bfloat16_t> outGm_;
};

} // namespace QuantMatmulInt8Perchannel

#endif // QUANT_MATMUL_INT8_PERCHANNEL_EPILOGUE_H
