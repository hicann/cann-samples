/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UTILS_H
#define UTILS_H

#include <cstring>
#include <algorithm>
#include <acl/acl.h>
#include <climits>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <sys/file.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <unistd.h>
#include "shmem.h"

#define INFO_LOG(fmt, args...) do { \
    fprintf(stdout, "[INFO] " fmt "\n", ##args); \
    fflush(stdout); \
} while(0)
#define WARNING_LOG(fmt, args...) do { \
    fprintf(stdout, "[WARNING] " fmt "\n", ##args); \
    fflush(stdout); \
} while(0)
#define ERROR_LOG(fmt, args...) do { \
    fprintf(stdout, "[ERROR] " fmt "\n", ##args); \
    fflush(stdout); \
} while(0)

// Macro function for unwinding acl errors.
#define ACL_CHECK(status)                                                                    \
    do {                                                                                     \
        aclError error = status;                                                             \
        if (error != ACL_ERROR_NONE) {                                                       \
            std::cerr << __FILE__ << ":" << __LINE__ << " aclError:" << error << std::endl;  \
        }                                                                                    \
    } while (0)

// ACL错误检查宏
#define ACL_CHECK_WITH_RET(cond, log_func, return_expr)                                                           \
    do {                                                                                                 \
        if ((cond) != ACL_ERROR_NONE) {                                                                  \
            log_func;                                                                                    \
            return_expr;                                                                                 \
        }                                                                                                \
    } while (0)

// Macro function for unwinding rt errors.
#define RT_CHECK(status)                                                                     \
    do {                                                                                     \
        rtError_t error = status;                                                            \
        if (error != RT_ERROR_NONE) {                                                        \
            std::cerr << __FILE__ << ":" << __LINE__ << " rtError:" << error << std::endl;   \
        }                                                                                    \
    } while (0)

inline bool ReadFile(const std::string &filePath, void *buffer, size_t bufferSize)
{
    struct stat sBuf;
    int fileStatus = stat(filePath.data(), &sBuf);
    if (fileStatus == -1) {
        ERROR_LOG("Failed to get file");
        return false;
    }
    if (S_ISREG(sBuf.st_mode) == 0) {
        ERROR_LOG("%s is not a file, please enter a file.", filePath.c_str());
        return false;
    }

    std::ifstream file;
    file.open(filePath, std::ios::binary);
    if (!file.is_open()) {
        ERROR_LOG("Open file failed. path = %s.", filePath.c_str());
        return false;
    }

    std::filebuf *buf = file.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size == 0) {
        ERROR_LOG("File size is 0");
        file.close();
        return false;
    }
    if (size > bufferSize) {
        ERROR_LOG("File size is larger than buffer size.");
        file.close();
        return false;
    }
    buf->pubseekpos(0, std::ios::in);
    // 校验实际读取字节数与期望文件大小一致，拦截短读风险
    auto readSize = buf->sgetn(static_cast<char *>(buffer), size);
    file.close();
    if (readSize < 0 || static_cast<size_t>(readSize) != size) {
        ERROR_LOG("Read file incomplete. expected = %zu, actual = %lld",
                  size, static_cast<long long>(readSize));
        return false;
    }
    return true;
}

inline bool WriteFile(const std::string &filePath, const void *buffer, size_t size, size_t offset = 0)
{
    if (buffer == nullptr) {
        std::cerr << "Write file failed. Buffer is nullptr." << std::endl;
        return false;
    }

    int fd = open(filePath.c_str(), O_RDWR | O_CREAT, 0666);
    if (fd == -1) {
        int errsv = errno;
        std::cerr << "Failed to open file: " << filePath << ", error: " << strerror(errsv) << std::endl;
        return false;
    }

    // lock
    if (flock(fd, LOCK_EX) == -1) {
        int errsv = errno;
        std::cerr << "Failed to acquire lock: " << filePath << ", error: " << strerror(errsv) << std::endl;
        close(fd);
        return false;
    }

    // move ptr to specified offset
    if (lseek(fd, offset, SEEK_SET) == -1) {
        int errsv = errno;
        std::cerr << "Failed to seek in file: " << filePath << ", error: " << strerror(errsv) << std::endl;
        close(fd);
        return false;
    }

    // write data
    bool returnVal = true;
    if (write(fd, static_cast<const char *>(buffer), size) != static_cast<ssize_t>(size)) {
        int errsv = errno;
        std::cerr << "Failed to write to file: " << filePath << ", error: " << strerror(errsv) << std::endl;
        returnVal = false;
    }
    // unlock
    flock(fd, LOCK_UN);

    close(fd);
    return returnVal;
}

inline int32_t test_set_attr(int32_t my_pe, int32_t n_pes, uint64_t local_mem_size, const char *ip_port,
                       aclshmemx_init_attr_t *attributes)
{
    attributes->my_pe = my_pe;
    attributes->n_pes = n_pes;

    size_t ip_len = 0;
    if (ip_port != nullptr) {
        ip_len = std::min(strlen(ip_port), static_cast<size_t>(ACLSHMEM_MAX_IP_PORT_LEN) - 1);
        std::copy_n(ip_port, ip_len, attributes->ip_port);
        if (attributes->ip_port[0] == '\0') {
            return ACLSHMEM_INVALID_VALUE;
        }
    }
    attributes->ip_port[ip_len] = '\0';

    attributes->local_mem_size = local_mem_size;

    return ACLSHMEM_SUCCESS;
}

// -----------------------------
// Demo host-side common helpers
// -----------------------------

inline bool InitData(uint8_t **hostPtr, uint8_t **devicePtr, size_t aSize, const std::string &path = "")
{
    std::cout << path << std::endl;
    ACL_CHECK(aclrtMalloc(reinterpret_cast<void **>(devicePtr), aSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMallocHost(reinterpret_cast<void **>(hostPtr), aSize));
    if (path.empty()) {
        return true;
    }
    if (!ReadFile(path, *hostPtr, aSize)) {
        ERROR_LOG("InitData failed to read input file: %s", path.c_str());
        return false;
    }
    ACL_CHECK(aclrtMemcpy(*devicePtr, aSize, *hostPtr, aSize, ACL_MEMCPY_HOST_TO_DEVICE));
    return true;
}

inline bool FinalizeData(uint8_t *hostPtr, uint8_t *devicePtr, size_t aSize = 0, const std::string &path = "")
{
    bool ok = true;
    std::cout << path << std::endl;
    if (!path.empty() && aSize > 0) {
        ACL_CHECK(aclrtMemcpy(hostPtr, aSize, devicePtr, aSize, ACL_MEMCPY_DEVICE_TO_HOST));
        if (!WriteFile(path, hostPtr, aSize)) {
            ERROR_LOG("FinalizeData failed to write output file: %s", path.c_str());
            ok = false;
        }
    }
    ACL_CHECK(aclrtFreeHost(reinterpret_cast<void *>(hostPtr)));
    ACL_CHECK(aclrtFree(reinterpret_cast<void *>(devicePtr)));
    return ok;
}

inline std::string GetInputFilePath(const std::string &tensorName, int rankId)
{
    return "./input/chip_" + std::to_string(rankId) + "/" + tensorName + "_" + std::to_string(rankId) + ".bin";
}

inline std::string GetOutputFilePath(const std::string &tensorName, int rankId)
{
    return "./output/chip_" + std::to_string(rankId) + "/" + tensorName + "_" + std::to_string(rankId) + ".bin";
}

using MoeRankWorkerFunc = int (*)(int rankNum, int rankId, int bs, uint64_t shmemSpaceSize);

inline int MoeDemoForkMain(int argc, char *argv[], MoeRankWorkerFunc worker, uint64_t defaultShmemBytes)
{
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <rankNum> <bs> [shmemSizeInBytes]" << std::endl;
        return -1;
    }
    const int rankNum = std::atoi(argv[1]);
    const int bs = std::atoi(argv[2]);
    uint64_t shmemSpaceSize = defaultShmemBytes;
    if (argc >= 4) {
        shmemSpaceSize = std::stoull(argv[3]);
    }

    INFO_LOG("Master (PID=%d) will fork %d processes", getpid(), rankNum);

    std::vector<pid_t> pids(static_cast<size_t>(rankNum), -1);
    auto stopWorkers = [&]() {
        for (pid_t pid : pids) {
            if (pid > 0) {
                kill(pid, SIGTERM);
            }
        }
        for (pid_t pid : pids) {
            if (pid > 0) {
                while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
            }
        }
    };
    for (int rankId = 0; rankId < rankNum; ++rankId) {
        const pid_t pid = fork();
        if (pid < 0) {
            ERROR_LOG("Fork failed for rank %d", rankId);
            stopWorkers();
            return -1;
        }
        if (pid == 0) {
            const int ret = worker(rankNum, rankId, bs, shmemSpaceSize);
            std::exit(ret);
        }
        pids[static_cast<size_t>(rankId)] = pid;
        INFO_LOG("Forked Rank %d -> PID %d", rankId, pid);
    }

    bool allSuccess = true;
    for (int completed = 0; completed < rankNum;) {
        int status = 0;
        const pid_t pid = waitpid(-1, &status, 0);
        if (pid < 0) {
            if (errno == EINTR) {
                continue;
            }
            ERROR_LOG("Waiting for workers failed");
            allSuccess = false;
            stopWorkers();
            break;
        }
        auto workerPid = std::find(pids.begin(), pids.end(), pid);
        if (workerPid == pids.end()) {
            continue;
        }
        *workerPid = -1;
        ++completed;
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            allSuccess = false;
            ERROR_LOG("Worker PID %d failed", pid);
            stopWorkers();
            break;
        }
    }

    std::cout << "All workers finished. Status: " << (allSuccess ? "SUCCESS" : "FAILURE") << std::endl;
    return allSuccess ? 0 : -1;
}

#endif // UTILS_H