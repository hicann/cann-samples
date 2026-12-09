/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MATMUL_RELU_CV_STORY_COMMON_UTILS_H
#define MATMUL_RELU_CV_STORY_COMMON_UTILS_H

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <fstream>
#include <string>

#define ERROR_LOG(fmt, args...) fprintf(stdout, "[ERROR]  " fmt "\n", ##args)

inline bool ReadFile(const std::string& filePath, size_t& fileSize, void* buffer, size_t expectedSize)
{
    struct stat sBuf;
    int fileStatus = stat(filePath.data(), &sBuf);
    if (fileStatus == -1) {
        ERROR_LOG("failed to get file %s", filePath.c_str());
        return false;
    }
    if (S_ISREG(sBuf.st_mode) == 0) {
        ERROR_LOG("%s is not a file, please enter a file", filePath.c_str());
        return false;
    }

    std::ifstream file;
    file.open(filePath, std::ios::binary);
    if (!file.is_open()) {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    std::filebuf* buf = file.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size != expectedSize) {
        ERROR_LOG("file size mismatch. path=%s actual=%zu expected=%zu", filePath.c_str(), size, expectedSize);
        file.close();
        return false;
    }
    buf->pubseekpos(0, std::ios::in);
    std::streamsize nRead = buf->sgetn(static_cast<char*>(buffer), static_cast<std::streamsize>(size));
    file.close();
    if (static_cast<size_t>(nRead) != size) {
        ERROR_LOG("short read. path=%s read=%zu expected=%zu", filePath.c_str(),
            static_cast<size_t>(nRead), size);
        return false;
    }
    fileSize = size;
    return true;
}

inline bool WriteFile(const std::string& filePath, const void* buffer, size_t size)
{
    if (buffer == nullptr) {
        ERROR_LOG("Write file failed. buffer is nullptr");
        return false;
    }

    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWRITE);
    if (fd < 0) {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    size_t totalWritten = 0;
    const char* data = static_cast<const char*>(buffer);
    while (totalWritten < size) {
        ssize_t writeSize = write(fd, data + totalWritten, size - totalWritten);
        if (writeSize < 0 && errno == EINTR) {
            continue;
        }
        if (writeSize <= 0) {
            (void)close(fd);
            ERROR_LOG("Write file Failed.");
            return false;
        }
        totalWritten += static_cast<size_t>(writeSize);
    }
    (void)close(fd);
    return true;
}

#endif // MATMUL_RELU_CV_STORY_COMMON_UTILS_H
