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
 * \file quant_matmul_int8_perchannel_block_mmad_mix.h
 * \brief Block MMAD for the INT8 per-channel dequant MIX kernel.
 *        AIC: GM->L1->L0->Mmad accumulates INT8 A@B into an INT32 L0C, then fixpipes
 *        L0C->AIV UB (NoQuant, dual_dst_mode::split_m). Scales are applied by the AIV.
 *
 *        The block is split into two phases on purpose:
 *        - Compute(): pure cube work, does not touch the AIV UB, so it overlaps with the
 *          AIV epilogue (dequant) of the previous tile.
 *        - CopyL0C2Ub(): writes the shared UB, so the kernel waits for the AIV "consumed"
 *          flag before calling it.
 */

#pragma once
#include "kernel_utils/common_utils.h"
#include "../policy/dispatch_policy.h"
#include "../utils/constant.h"
#include "../utils/layout_utils.h"
#include "include/tensor_api/tensor.h"
#include "mutex_id.h"

namespace Block {
using namespace AscendC;

template <class DispatchPolicy_, class AType_, class LayoutA_, class BType_, class LayoutB_, class CType_,
          class LayoutC_>
class BlockMmad<
    DispatchPolicy_, AType_, LayoutA_, BType_, LayoutB_, CType_, LayoutC_,
    AscendC::Std::enable_if_t<AscendC::Std::is_base_of_v<MatmulInt8Mix<NO_FULL_LOAD_MODE>, DispatchPolicy_>>> {
public:
    using AType = AType_;
    using BType = BType_;
    using CType = CType_;
    using LayoutA = LayoutA_;
    using LayoutB = LayoutB_;
    using LayoutC = LayoutC_;
    // INT8 MMA accumulates in INT32 inside L0C.
    using L0CType = int32_t;
    using DispatchPolicy = DispatchPolicy_;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;

    static constexpr bool transA = MatmulRecipe::IsTrans<LayoutA>::value;
    static constexpr bool transB = MatmulRecipe::IsTrans<LayoutB>::value;
    static constexpr uint16_t L0C_C0 = 16;

    // copy_l0c_to_ub trait: dual_dst_mode::split_m writes the two M halves of the tile into
    // the two AIV UBs (each at local offset 0), row pitch aligned to 32B.
    static constexpr asc::te::l0c_to_ub_trait COPY_L0C2UB_SPLIT_M_TRAIT =
        asc::te::l0c_to_ub_trait{asc::te::round_mode::default_round, false, false, asc::te::dual_dst_mode::split_m};
    struct CopyL0C2UbTraitSplitM {
        using TraitType = asc::te::l0c_to_ub_trait;
        static constexpr const TraitType value = COPY_L0C2UB_SPLIT_M_TRAIT;
    };

    // INT8 mmad trait: same as the SWAT int8 block (disable_gemv keeps baseM=1 tiles on the
    // normal MMA path).
    constexpr static asc::te::mmad_trait MMAD_TRAIT{0, false, false, true, asc::te::mmad_type::normal};
    struct MmadTraitConfig {
        using TraitType = asc::te::mmad_trait;
        constexpr static const TraitType value = MMAD_TRAIT;
    };

    using MakeLayoutAL1 = AscendC::Std::conditional_t<
        transA, asc::te::frame_layout_format<asc::te::zn_layout_ptn, asc::te::layout_trait_default<AType>>,
        asc::te::frame_layout_format<asc::te::nz_layout_ptn, asc::te::layout_trait_default<AType>>>;
    using MakeLayoutBL1 = AscendC::Std::conditional_t<
        transB, asc::te::frame_layout_format<asc::te::zn_layout_ptn, asc::te::layout_trait_default<BType>>,
        asc::te::frame_layout_format<asc::te::nz_layout_ptn, asc::te::layout_trait_default<BType>>>;

    // The MIX block never writes C in GM (fixpipe goes to the AIV UB), hence no cGmAddr.
    struct Params {
        GM_ADDR aGmAddr{nullptr};
        GM_ADDR bGmAddr{nullptr};
    };

    __aicore__ inline BlockMmad()
    {
        // ISASI: mutex 初始未锁，首轮 Lock 即过，原预置 SetFlag 已删除。
        AscendC::SetMMLayoutTransform(true);
    }

    __aicore__ inline ~BlockMmad()
    {
        if ASCEND_IS_AIC {
            for (uint16_t id = L1_BUF_FLAG_0; id <= L1_BUF_FLAG_1; ++id) {
                AscendC::Mutex::Lock<PIPE_MTE2>(L1Mutex(id));
                AscendC::Mutex::Unlock<PIPE_MTE2>(L1Mutex(id));
            }
            for (uint16_t id = L0_BUF_FLAG_0; id <= L0_BUF_FLAG_1; ++id) {
                AscendC::Mutex::Lock<PIPE_MTE1>(L0Mutex(id));
                AscendC::Mutex::Unlock<PIPE_MTE1>(L0Mutex(id));
            }
        }
        AscendC::SetMMLayoutTransform(false);
    }

    __aicore__ inline void Init(const TupleShape& problemShape, const BlockShape& l0TileShape, const uint64_t& kAL1,
                                const uint64_t& kBL1, const uint64_t& l1BufferNum, bool dbL0C)
    {
        m_ = asc::te::get<IDX_M_IDX>(problemShape);
        n_ = asc::te::get<IDX_N_IDX>(problemShape);
        k_ = asc::te::get<IDX_K_IDX>(problemShape);
        baseM_ = asc::te::get<IDX_M_IDX>(l0TileShape);
        baseN_ = asc::te::get<IDX_N_IDX>(l0TileShape);
        baseK_ = asc::te::get<IDX_K_IDX>(l0TileShape);
        l1BufNum_ = l1BufferNum;
        enableL0cPingPong_ = dbL0C;
        // This sample only uses the symmetric K tiling (kAL1 == kBL1), see kL1_ below.
        kL1_ = Min(kAL1, kBL1);
        aL1OneBuffer_ = baseM_ * kL1_;
        bL1OneBuffer_ = baseN_ * kL1_;
        kL1Iter_ = CeilDiv(k_, kL1_);
        GetL1BufferOffset();
    }

    // Phase 1: GM->L1->L0->Mmad accumulation into the current L0C half. Pure cube work:
    // does not touch the AIV UB, so it overlaps with the AIV epilogue of the previous tile.
    template <typename TensorA, typename TensorB>
    __aicore__ inline void Compute(TensorA gmA, TensorB gmB, BlockShape singleShape)
    {
        uint64_t curML1 = asc::te::get<IDX_M_TILEIDX>(singleShape);
        uint64_t curNL1 = asc::te::get<IDX_N_TILEIDX>(singleShape);
        asc::te::mmad_params mmadParams;
        mmadParams.m = curML1;
        mmadParams.n = curNL1;
        auto c1Local = MakeC1Local(curML1, curNL1);
        IterateABL1(gmA, gmB, mmadParams, c1Local, curML1, curNL1);
    }

    // Phase 2: fixpipe L0C->both AIV UBs (NoQuant, M halved). Writes the shared UB, so the
    // kernel must have consumed the AIV "previous tile done" flag before calling it.
    template <typename TensorC>
    __aicore__ inline void CopyL0C2Ub(TensorC ubC, BlockShape singleShape)
    {
        uint64_t curML1 = asc::te::get<IDX_M_TILEIDX>(singleShape);
        uint64_t curNL1 = asc::te::get<IDX_N_TILEIDX>(singleShape);
        auto c1Local = MakeC1Local(curML1, curNL1);
        auto copyL0C2UB = asc::te::make_copy(asc::te::copy_l0c_to_ub{}, CopyL0C2UbTraitSplitM{});
        asc::te::copy(copyL0C2UB.with(asc::te::l0c_to_ub_params{asc::te::unit_flag_mode::enable_update}), ubC, c1Local);
        if (enableL0cPingPong_) {
            l0cPingPong_++;
        }
    }

private:
    static constexpr uint16_t L1_BUF_FLAG_0 = 0;
    static constexpr uint16_t L1_BUF_FLAG_1 = 1;
    static constexpr uint16_t L0_BUF_FLAG_0 = 0;
    static constexpr uint16_t L0_BUF_FLAG_1 = 1;

    // L0C destination of the current tile: half chosen by l0cPingPong_ (kept consistent
    // between Compute and CopyL0C2Ub), M aligned to 2 (split_m requirement).
    __aicore__ inline auto MakeC1Local(uint64_t curML1, uint64_t curNL1)
    {
        uint64_t l0cOffset = (l0cPingPong_ & 1) * HALF_L0C_SIZE;
        uint64_t curML1Aligned = (curML1 + 1) / 2 * 2;
        auto layoutL0C =
            asc::te::make_frame_layout<asc::te::nz_layout_ptn, AscendC::Std::Int<L0C_C0>>(curML1Aligned, curNL1);
        return asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0c, L0CType>(l0cOffset), layoutL0C);
    }

    // K loop over L1: A/B GM->L1 (double buffered), then the inner L0 loop.
    template <typename TensorA, typename TensorB, class C1Tensor>
    __aicore__ inline void IterateABL1(TensorA gmA, TensorB gmB, asc::te::mmad_params& mmadParams, C1Tensor& c1Local,
                                       uint64_t curML1, uint64_t curNL1)
    {
        auto copyGM2L1 = asc::te::make_copy(asc::te::copy_gm_to_l1{});
        for (uint64_t iter0 = 0; iter0 < kL1Iter_; ++iter0) {
            uint64_t curKL1 = (iter0 == kL1Iter_ - 1) ? (k_ - iter0 * kL1_) : kL1_;
            uint16_t l1BufId = abL1LoopCnt_ & (l1BufNum_ - 1);
            // Wait until the previous round's L1->L0 copy of this buffer finished.
            AscendC::Mutex::Lock<PIPE_MTE2>(L1Mutex(l1BufId));

            uint64_t offsetAL1 = l1BufferAOffset_[l1BufId];
            auto layoutAL1 = MakeLayoutAL1{}(curML1, curKL1);
            auto tensorAL1 =
                asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, AType>(offsetAL1), layoutAL1);
            auto gmTileA = gmA.slice(asc::te::make_coord(0, iter0 * kL1_), asc::te::make_shape(curML1, curKL1));
            asc::te::copy(copyGM2L1, tensorAL1, gmTileA);

            uint64_t offsetBL1 = l1BufferBOffset_[l1BufId];
            auto layoutBL1 = MakeLayoutBL1{}(curKL1, curNL1);
            auto tensorBL1 =
                asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, BType>(offsetBL1), layoutBL1);
            auto gmTileB = gmB.slice(asc::te::make_coord(iter0 * kL1_, 0), asc::te::make_shape(curKL1, curNL1));
            asc::te::copy(copyGM2L1, tensorBL1, gmTileB);

            // A/B landed in L1: MTE2 releases the buffer, MTE1 takes it for L1->L0.
            AscendC::Mutex::Unlock<PIPE_MTE2>(L1Mutex(l1BufId));
            AscendC::Mutex::Lock<PIPE_MTE1>(L1Mutex(l1BufId));

            Iterate(mmadParams, tensorAL1, tensorBL1, c1Local, curML1, curNL1, curKL1, iter0);

            // All L1->L0 moves of this round are done: MTE1 releases the L1 buffer.
            AscendC::Mutex::Unlock<PIPE_MTE1>(L1Mutex(l1BufId));
            abL1LoopCnt_++;
        }
    }

    // K loop over L0: A/B L1->L0 (ping-pong), Mmad accumulates into L0C.
    // l1Round is the L1 round index within the current tile (0 means L0C starts from zero).
    template <typename TensorAL1, typename TensorBL1, class C1Tensor>
    __aicore__ inline void Iterate(asc::te::mmad_params& mmadParams, TensorAL1 tensorAL1, TensorBL1 tensorBL1,
                                   C1Tensor& c1Local, uint64_t curML1, uint64_t curNL1, uint64_t curInnerKL1,
                                   uint64_t l1Round)
    {
        auto copyL12L0A = asc::te::make_copy(asc::te::copy_l1_to_l0a{});
        auto copyL12L0B = asc::te::make_copy(asc::te::copy_l1_to_l0b{});
        uint64_t kL0Iter = CeilDiv(curInnerKL1, baseK_);
        for (uint64_t iter1 = 0; iter1 < kL0Iter; ++iter1) {
            uint64_t curKL0 = (iter1 == kL0Iter - 1) ? (curInnerKL1 - iter1 * baseK_) : baseK_;
            uint64_t l0Offset = HALF_L0_SIZE * (l0PingPong_ & 0x1);

            auto layoutAL0 = asc::te::make_frame_layout<asc::te::nz_layout_ptn, asc::te::layout_trait_default<AType>>(
                curML1, curKL0);
            auto layoutBL0 = asc::te::make_frame_layout<asc::te::zn_layout_ptn, asc::te::layout_trait_default<BType>>(
                curKL0, curNL1);
            auto l0aLocal =
                asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0a, AType>(l0Offset), layoutAL0);
            auto l0bLocal =
                asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l0b, BType>(l0Offset), layoutBL0);

            // Wait until Mmad of the previous round released this L0 buffer.
            const uint8_t l0Mutex = L0Mutex(static_cast<uint16_t>(l0PingPong_ & 0x1));
            AscendC::Mutex::Lock<PIPE_MTE1>(l0Mutex);

            auto aL1Sub = tensorAL1.slice(asc::te::make_coord(0, iter1 * baseK_), asc::te::make_shape(curML1, curKL0));
            asc::te::copy(copyL12L0A, l0aLocal, aL1Sub);
            auto bL1Sub = tensorBL1.slice(asc::te::make_coord(iter1 * baseK_, 0), asc::te::make_shape(curKL0, curNL1));
            asc::te::copy(copyL12L0B, l0bLocal, bL1Sub);

            // L1->L0 done: MTE1 releases the L0 buffer, M takes it for Mmad.
            AscendC::Mutex::Unlock<PIPE_MTE1>(l0Mutex);
            AscendC::Mutex::Lock<PIPE_M>(l0Mutex);

            mmadParams.k = curKL0;
            mmadParams.unit_flag = (l1Round == kL1Iter_ - 1 && iter1 + 1 == kL0Iter) ?
                                       asc::te::unit_flag_mode::enable_update :
                                       asc::te::unit_flag_mode::enable_keep;
            mmadParams.init_with_zero = (l1Round == 0 && iter1 == 0);
            asc::te::mmad(
                asc::te::mmad_atom<asc::te::mmad_traits<asc::te::mmad_operation, MmadTraitConfig>>{}.with(mmadParams),
                c1Local, l0aLocal, l0bLocal);

            // Mmad done: M releases the L0 buffer so MTE1 can load the next round.
            AscendC::Mutex::Unlock<PIPE_M>(l0Mutex);
            l0PingPong_++;
        }
    }

    __aicore__ inline void GetL1BufferOffset()
    {
        for (uint16_t bufferId = 0; bufferId < l1BufNum_; bufferId++) {
            uint64_t l1Offset = (AscendC::TOTAL_L1_SIZE >> 1) * (bufferId & 1);
            l1BufferAOffset_[bufferId] = l1Offset + aL1OneBuffer_ * (bufferId >> 1);
            l1BufferBOffset_[bufferId] = l1Offset + aL1OneBuffer_ * (l1BufNum_ >> 1) + bL1OneBuffer_ * (bufferId >> 1);
        }
    }

    constexpr static uint64_t HALF_L0_SIZE = L0A_SIZE / DOUBLE_BUFFER_COUNT;
    constexpr static uint64_t HALF_L0C_SIZE = L0C_SIZE / DOUBLE_BUFFER_COUNT;

    uint64_t m_{1};
    uint64_t n_{1};
    uint64_t k_{1};
    uint64_t l1BufNum_{1};
    uint64_t kL1Iter_{0};
    uint64_t kL1_{1};
    uint64_t aL1OneBuffer_{0};
    uint64_t bL1OneBuffer_{0};
    uint64_t baseM_{16};
    uint64_t baseN_{16};
    uint64_t baseK_{16};
    uint64_t abL1LoopCnt_{0};
    uint64_t l0PingPong_{0};
    uint64_t l0cPingPong_{0};
    bool enableL0cPingPong_{false};
    uint64_t l1BufferAOffset_[4] = {0UL};
    uint64_t l1BufferBOffset_[4] = {0UL};
};
} // namespace Block
