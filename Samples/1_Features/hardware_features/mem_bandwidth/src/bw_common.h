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
 * \file bw_common.h
 * \brief 带宽测试样例（bw_rcw / bw_read / bw_rw ...）共用的宏与常量。
 */

#ifndef BW_COMMON_H
#define BW_COMMON_H

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>
#include "acl/acl.h"

#define CHECK_ACL(call) \
    do { \
        aclError err = (call); \
        if (err != ACL_SUCCESS) { \
            std::cerr << "ACL error: " << err << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return 1; \
        } \
    } while (0)

constexpr int64_t DATA_BYTES = 56LL * 64 * 1024 * 1024;
// clang-format off

constexpr int32_t DEFAULT_BUFFER_NUM_LIST[] = {
    2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4,
    6, 6, 6, 6, 6,
    8, 8, 8, 8, 8
};

constexpr int64_t DEFAULT_QUE_BYTES_LIST[] = {
    1024, 2 * 1024, 4 * 1024, 8 * 1024, 16 * 1024, 32 * 1024, 64 * 1024,
    1024, 2 * 1024, 4 * 1024, 8 * 1024, 16 * 1024, 32 * 1024,
    1024, 2 * 1024, 4 * 1024, 8 * 1024, 16 * 1024, 32 * 1024,
    1024, 2 * 1024, 4 * 1024, 8 * 1024, 16 * 1024,
    1024, 2 * 1024, 4 * 1024, 8 * 1024, 16 * 1024,
};
// clang-format on

inline bool ExceedsUbBudget(int64_t queBytes, int32_t bufNum, uint64_t queueNum, uint64_t ubSize)
{
    if (queBytes <= 0 || bufNum <= 0 || queueNum == 0) {
        return true;
    }
    return static_cast<uint64_t>(queBytes) > ubSize / static_cast<uint64_t>(bufNum) / queueNum;
}

inline bool ParsePositiveInt64(const char* text, int64_t& value)
{
    if (text == nullptr || !std::isdigit(static_cast<unsigned char>(text[0]))) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    long long parsed = std::strtoll(text, &end, 10);
    if (errno == ERANGE || *end != '\0' || parsed <= 0) {
        return false;
    }
    value = static_cast<int64_t>(parsed);
    return true;
}

inline bool ParsePositiveInt32(const char* text, int32_t& value)
{
    int64_t parsed = 0;
    if (!ParsePositiveInt64(text, parsed) || parsed > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    value = static_cast<int32_t>(parsed);
    return true;
}

inline bool ParseCliArgs(int argc, char** argv, std::vector<int64_t>& queBytesList, std::vector<int32_t>& bufNumList)
{
    if (argc == 1) {
        constexpr size_t n = sizeof(DEFAULT_QUE_BYTES_LIST) / sizeof(DEFAULT_QUE_BYTES_LIST[0]);
        for (size_t i = 0; i < n; ++i) {
            queBytesList.push_back(DEFAULT_QUE_BYTES_LIST[i]);
            bufNumList.push_back(DEFAULT_BUFFER_NUM_LIST[i]);
        }
        return true;
    }
    if (argc == 3) {
        int64_t queBytes = 0;
        int32_t bufNum = 0;
        if (!ParsePositiveInt64(argv[1], queBytes)) {
            std::cerr << "无效的 queBytes 参数: " << argv[1] << "（须为正整数）" << std::endl;
            return false;
        }
        if (!ParsePositiveInt32(argv[2], bufNum)) {
            std::cerr << "无效的 bufNum 参数: " << argv[2] << "（须为 32 位正整数）" << std::endl;
            return false;
        }
        queBytesList.push_back(queBytes);
        bufNumList.push_back(bufNum);
        return true;
    }
    std::cerr << "用法: " << argv[0] << " [queBytes bufNum]（两参数须同时给出，或都不给以扫默认列表）" << std::endl;
    return false;
}

inline void CleanupAcl(aclrtStream stream)
{
    if (stream != nullptr) {
        (void)aclrtDestroyStream(stream);
    }
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
}

#endif // BW_COMMON_H
