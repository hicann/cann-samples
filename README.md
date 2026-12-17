<h1 align="center">CANN-SAMPLES</h1>

<p align="center">
  昇腾 CANN 样例仓库<br>
  提供高性能实现示例与体系化调优知识库，从入门概念到极致性能，覆盖 MatMul、MoE、Attention 等核心算子的完整优化链路
</p>

> 使用 npusim 进行仿真需要 CANN 9.2.0 及以上版本。

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-CANN%20Open%20Software%202.0-blue.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/Perf%20Stories-13-blueviolet.svg" alt="Perf Stories">
  <img src="https://img.shields.io/badge/CANN-9.0%2B-green.svg" alt="CANN">
  <a href="https://zread.ai/hicann/cann-samples"><img src="https://img.shields.io/badge/Zread-Ask_AI-_.svg?style=flat&color=0052D9&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEwLjY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff" alt="Zread"></a>
</p>

<p align="center">
  <a href="#概述">📖 概述</a> ·
  <a href="#最新动态">🔥 最新动态</a> ·
  <a href="#环境部署">🛠️ 环境部署</a> ·
  <a href="#环境自检">✅ 环境自检</a> ·
  <a href="#-快速入门">🚀 快速入门</a> ·
  <a href="#目录结构">📦 目录结构</a> ·
  <a href="https://gitcode.com/cann/cann-samples/issues">💬 社区讨论</a>
</p>

---

## 🚀概述

`cann-samples` 是 [CANN](https://hiascend.com/software/cann)（Compute Architecture for Neural Networks）实战样例仓库，提供高性能实现示例与体系化调优知识库。

本仓已集成代码仓库智能体，点击 [![Zread](https://img.shields.io/badge/Zread-Ask_AI-_.svg?style=flat&color=0052D9&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEwLjY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff)](https://zread.ai/hicann/cann-samples) 徽章，进入其专属页面，开启在线智能代码学习与知识问答体验！

本仓为 Agent 提供了 `samples` skill，可用于查找样例、了解特性用法、获取算子优化建议等，一键安装命令如下：

```bash
npx skills add https://gitcode.com/cann/cann-samples.git --skill samples
```

### 🗺️ 用户导航

| 你是... | 推荐入口 | 预计耗时 |
|---------|---------|:-------:|
| 👋 NPU 算子初学者 | [入门样例](Samples/0_Introduction/README.md) → `add` / `matmul` 建立基本概念 | 30 min |
| 🏗️ 自有环境部署 | [环境部署](#环境部署) → [环境自检](#环境自检) → [快速入门](#-快速入门) 编译运行第一个样例 | 20 min |
| 🧠 NPU 新特性掌握 | [特性列表](Samples/1_Features/README.md) → 探索芯片功能特性与优化方法 | 按需 |
| 🚀 追求极致性能 | [样例列表](Samples/2_Performance/README.md) → 按算子类型查找调优实践 | 按需 |
| 🔧 调试与性能分析 | [工具集](Samples/3_Utilities/README.md) → 使用辅助工具分析算子性能瓶颈 | 按需 |
| ✨ 贡献代码 | [所属 SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/ops-basic) | 15 min |

### 为什么使用 cann-samples

| 维度 | 说明 |
|------|------|
| ⚡ 体系化调优知识库 | 从入门概念到极致性能，覆盖 MatMul、MoE、Attention 等核心算子的完整优化链路 |
| 🔬 端到端可复现 | 每个 story 提供 baseline→优化分步教程与可运行 recipe，配合 npusim trace 量化性能差异 |
| 🧠 硬件特性深挖 | 直击 ScalarBound、流水线排布、寄存器 Spill、SIMT / SIMD VF 编程等底层优化点 |
| 🧩 多数据类型覆盖 | 支持 BF16 / FP16 / HiFloat8 / MXFP4 / MXFP8 等多种精度与量化方案 |
| 🎯 多代际硬件适配 | 覆盖 Ascend 950（`dav-3510`）与 Ascend 910B/C（`dav-2201`）平台 |

---

## 🔥最新动态

- [2026/08] 新增 [Kimi Delta Attention Lite](Samples/2_Performance/kimi_delta_attn_lite_story/README.md)、[Softmax RegBase 递进优化](Samples/2_Performance/softmax_regbase_story/README.md)和 [Vector Function Add](Samples/0_Introduction/vector_function_add/README.md) 样例，并上线环境自检脚本，进一步完善入门与性能调优体验。
- [2026/07] 新增 [Flash Attention Lite](Samples/2_Performance/flash_attn_lite_story/README.md)、[GELU + Element-wise RegBase](Samples/2_Performance/gelu_eltwise_regbase_story/README.md)、[SIMT Histogram](Samples/2_Performance/simt_histogram_story/README.md)和 [SIMT Scatter](Samples/2_Performance/simt_scatter_story/README.md) 调优实践，同时补充 [NPU 访存带宽测试](Samples/1_Features/hardware_features/mem_bandwidth/README.md)与 [CV 数据通路优化](Samples/1_Features/hardware_features/cv_datapath/README.md)样例。
- [2026/06] 建设 [SIMD VF 常见范式](Samples/2_Performance/simd_vf_story/README.md)，覆盖 Broadcast、Elementwise 与 Reduce；新增 [Reg 数据搬运场景选型指南](Samples/1_Features/memory_optimization/reg_data_movement/Reg数据搬运场景选型指南.md)及 10 个可运行示例，并补充 [KvRmsNormRopeCache RegBase](Samples/2_Performance/kv_rms_norm_rope_cache_story/README.md)优化实践。
- [2026/05] 矩阵乘与分组矩阵乘样例持续增强：新增 [matmul_a16w16](Samples/2_Performance/matmul_story/matmul_recipes/examples/matmul_a16w16/README.md) StreamK、[weight_quant_grouped_matmul_mxfp8fp4](Samples/2_Performance/grouped_matmul_story/grouped_matmul_recipes/examples/weight_quant_grouped_matmul_mxfp8fp4/README.md) MXA8W4 量化等高性能样例，并为 MXFP4/MXFP8 量化场景补充 Weight NZ 支持。

---

## 📝环境部署

请依次完成 CANN Toolkit 安装、环境变量配置和基础依赖安装。涉及 Tensor API 的样例还需配置 asc-devkit 子模块，具体要求见[第 4 节](#4-配置-asc-devkit-子模块)。

### 1. 安装社区版 CANN Toolkit

根据使用场景选择 Weekly 版本或稳定版本，并在昇腾官网按产品系列、CPU 架构和操作系统下载对应的 CANN Toolkit 安装包，最后按页面提供的命令完成安装。

- **场景1：基于 CANN Weekly 版本体验最新 master 能力或开发**

  前往[CANN 快速安装](https://www.hiascend.com/cann/download?versionId=794&ids=d803%2Ch0501%2Ch0601%2Ch0703&currentTab=1)页面，选择“Weekly版本”。也可以从下方历史验证表中选择安装包。

- **场景2：基于 CANN 稳定版本体验分支能力或开发**

  前往[CANN 快速安装](https://www.hiascend.com/cann/download)页面，选择“稳定版本”。仅支持 **CANN 9.0.0 正式版及更新版本**。

#### 历史验证通过的 Weekly 版本

下表记录了本仓库历史验证通过的社区版 CANN Toolkit Weekly 版本，按时间戳从新到旧排列，供安装时备选。请根据实际 CPU 架构选择下载链接；涉及 Tensor API 的样例请使用表中已验证通过的版本。

| CANN 版本 | 时间戳 | 验证结果 | 下载链接 |
| --- | --- | --- | --- |
| `9.1.0` | `20260720000024864` | ✅ PASS | [aarch64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260720000024864/Ascend-cann-toolkit_9.1.0_linux-aarch64.run) / [x86_64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260720000024864/Ascend-cann-toolkit_9.1.0_linux-x86_64.run) |
| `9.1.0` | `20260513000324948` | ✅ PASS | [aarch64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260513000324948/Ascend-cann-toolkit_9.1.0_linux-aarch64.run) / [x86_64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260513000324948/Ascend-cann-toolkit_9.1.0_linux-x86_64.run) |
| `9.1.0` | `20260508171052185` | ✅ PASS | [aarch64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260508171052185/Ascend-cann-toolkit_9.1.0_linux-aarch64.run) / [x86_64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260508171052185/Ascend-cann-toolkit_9.1.0_linux-x86_64.run) |
| `9.0.0` | `20260422000325096` | ✅ PASS | [aarch64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260422000325096/Ascend-cann-toolkit_9.0.0_linux-aarch64.run) / [x86_64](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20260422000325096/Ascend-cann-toolkit_9.0.0_linux-x86_64.run) |

### 2. 配置环境变量

安装完成后，执行以下命令使 CANN Toolkit 环境变量生效：

```bash
source ${install_path}/ascend-toolkit/set_env.sh
```

请将 `${install_path}` 替换为 Toolkit 的实际安装目录，例如 `/usr/local/Ascend` 或 `${HOME}/Ascend`。

### 3. 安装基础依赖

编译样例前，请确保已安装以下依赖并满足版本要求：

- CMake >= 3.16.0
- Python >= 3.10.0
- zip
- git

在仓库根目录执行以下命令，安装 Python 三方库依赖：

```bash
pip3 install -r requirements.txt
```

### 4. 配置 asc-devkit 子模块

矩阵乘等涉及 Tensor API 的样例依赖 asc-devkit 子模块。该子模块位于 `third_party/asc-devkit`，对应上游仓库 [asc-devkit](https://gitcode.com/cann/asc-devkit)，当前固定在 `feature/tensor_api_from_9.0.0` 分支的 commit `04e3587dceb4792be9351e1057bf41772b5ffcd6`。Tensor API 的头文件和实现分别位于其 `include/tensor_api` 与 `impl/tensor_api` 目录。

#### 获取子模块

克隆本仓库时，建议一并获取子模块：

```bash
git clone --recurse-submodules <仓库 URL>
```

若已克隆仓库但未获取子模块，请在仓库根目录执行：

```bash
git submodule update --init third_party/asc-devkit
```

#### Toolkit 与硬件要求

- **Toolkit**：Tensor API 相关样例同时依赖 asc-devkit 的 Tensor API 头文件和 Toolkit 中的 Ascend C 头文件。请安装完整的 CANN Toolkit，使用上方历史验证表中已验证通过的版本，并按第 2 节配置环境变量。Toolkit 版本过旧、仅安装 Run 包或环境变量未生效时，可能出现头文件缺失、符号未定义或编译选项报错。
- **NPU 架构**：`matmul_story`、`grouped_matmul_story` 额外要求 `NPU_ARCH=dav-3510`（Ascend 950）。使用 `dav-2201` 全量配置工程时，这两项样例会被跳过。

#### 构建时的子模块处理

若未提前初始化子模块，CMake 在构建依赖 `cann_samples::tensor_api` 的目标时，也会尝试执行上述子模块更新命令。

Tensor API 与 SHMEM 的自动子模块更新通过 Git common directory 中的共同锁串行执行，避免并行构建竞争写入 Git 配置；后续 SHMEM 编译仍可并行。锁等待最多 600 秒，Git 失败会中止对应依赖目标。不依赖 CANN/NPU 的 Host 集成验证命令与范围见 [cmake/tests/README.md](cmake/tests/README.md)。

---

## ✅环境自检

在实际编译或运行样例之前，建议先完成环境自检，确保开发环境已正确配置。在仓库根目录执行以下命令，脚本会自动逐项检查并给出提示：

```bash
python3 scripts/check_env.py
```

该脚本仅做检查和提示，不修改任何环境配置，也不会替代正式的构建流程。检查通过后再进入下一步的构建与运行。

---

## ⚡ 快速入门

1. 配置项目

   `NPU_ARCH` 为必填参数，用于指定目标 NPU 架构。当前支持的取值如下：

   | NPU 平台 | NPU_ARCH |
   | --- | --- |
   | Ascend950 | `dav-3510` |
   | Ascend910B/C | `dav-2201` |

   以 Ascend950 为例，使用以下命令初始化构建配置，CMake 会自动创建 `build` 目录：
   ```sh
   cmake -S . -B build -DNPU_ARCH=dav-3510
   ```
   在 Ascend910B/C 平台构建时，请使用 `-DNPU_ARCH=dav-2201`。不支持当前架构的样例会在配置阶段跳过，因此 `target help` 和后续构建只包含当前架构生效的样例。

2. 查看可用 Target（可选）

   编译前可先查看当前项目中支持单独构建的目标列表：
   ```sh
   cmake --build build --target help
   ```

3. 编译与安装

   - 选项 A：编译指定 Target（部分构建）

     将 `<target_name>` 替换为上一步查到的目标名称：
     ```sh
     cmake --build build --target <target_name>
     ```

   - 选项 B：编译所有 Target（推荐，全量构建）

     支持多线程加速构建：
     ```sh
     cmake --build build --parallel
     ```

     安装编译产物，将生成的二进制文件整理到 `build_out` 目录：
     ```sh
     cmake --install build --prefix ./build_out
     ```

4. 运行验证

   - 选项A: 运行指定的Target(以vector_add为例)

     上一步将`<target_name>` 替换为`vector_add`编译成功后，编译输出二进制文件在`./build/Samples/0_Introduction/vector_add/`目录下，即编译产物在第一步构建的`build`文件夹下与样例目录对应的位置，执行如下命令运行：
     ```sh
     ./build/Samples/0_Introduction/vector_add/vector_add
     ```
     可以得到结果如下：
     ```
     Vector add completed successfully!
     ```

   - 选项B: 运行全量编译并安装后的用例

     完成第三步的安装后，Ascend 950（`dav-3510`）可从仓库根目录执行以下命令运行 `matmul`：
     ```
     cd ./build_out/0_Introduction/matmul/
     ./matmul 100 50 200
     ```
      `matmul` 运行成功后，终端将打印如下类似信息：
      ```txt
      Data generated successfully!

     [verify] shape(100, 200), elements=20000 - summary (large matrix, full tensors omitted)
     abs_err: max=0.000000e+00, mean=0.000000e-00, rmse=0.000000e+00
     rel_err: max=0.000000e+00
     count(|abs_err| > 0.001): 0 / 20000
     cpu golden (top-left 4x4):
     tensor([[1144., 1088., 1012., 1040.],
           [1104., 1072., 1004., 972.],
           [1056., 968., 888., 984.],
           [1012., 932., 876., 912.]], dtype=torch.bfloat16)
     npu out (top-left 4x4):
     tensor([[1144., 1088., 1012., 1040.],
           [1104., 1072., 1004., 972.],
           [1056., 968., 888., 984.],
           [1012., 932., 876., 912.]], dtype=torch.bfloat16)
     max abs diff: 0.0
     point error count(>0.1): 0/20000
     ratio error count(>0.001): 0/20000, error ratio: 0.000000
      [PASS] NPU results are consistent with CPU.
      ```
     Ascend 910B/C（`dav-2201`）可从仓库根目录执行以下命令运行 `vector_add`，验证全量安装产物：

     ```sh
     ./build_out/0_Introduction/vector_add/vector_add
     ```

     成功时输出 `Vector add completed successfully!`。开发者也可以运行 `build_out` 中的其他用例。

---

## 📂目录结构
```
├── Samples                                  # 样例目录
│   ├── 0_Introduction                       # 入门样例
│   │   ├── 01_simd_cpp_api                  # SIMD C++ API 入门样例
│   │   ├── 02_simd_c_api                    # SIMD C API 入门样例
│   │   ├── 03_simt_api                      # SIMT API 入门样例
│   │   ├── 04_aicpu                         # AI CPU 算子入门样例
│   │   ├── 05_simd_simt_hybrid              # SIMD/SIMT 混合编程入门样例
│   │   ├── 99_system                        # CANN组件样例
│   │   ├── matmul                           # Tensor API 矩阵乘入门样例
│   │   ├── npu_execution                    # NPU 算子执行链路概念文档
│   │   ├── vector_add                       # TQue / TPipe 向量加法入门样例
│   │   ├── vector_add_c_api                 # C API 向量加法入门样例
│   │   ├── vector_function_add              # RegBase VF 向量加法入门样例
│   │   └── vector_function_getting_started  # RegBase VF 编程模型入门文档
│   ├── 1_Features                           # 功能特性样例
│   │   ├── memory_optimization              # 访存优化方法
│   │   ├── instruction_optimization         # 指令优化方法
│   │   ├── system_optimization              # 系统优化方法
│   │   └── hardware_features                # 芯片特性样例
│   ├── 2_Performance                        # 性能调优样例
│   │   ├── matmul_story                     # 矩阵乘性能优化实践
│   │   ├── grouped_matmul_story             # 分组矩阵乘性能优化实践
│   │   └── ...                              # 其它性能调优样例
│   ├── 3_Utilities                          # 开发工具集
│   │   └── simulation-based-vf-profiling     # 基于 npusim 的 VF 性能分析
│   └── CMakeLists.txt
├── third_party                              # 外部依赖（Git 子模块）
│   ├── asc-devkit                          # asc-devkit：Ascend C Tensor API 头文件
│   ├── shmem                                # 共享内存相关组件
│   └── ...                                  # 其它第三方依赖
├── cmake                                    # 工程编译配置
├── scripts                                   # 环境检查等辅助脚本
│   └── check_env.py                          # 构建前环境自检脚本
├── docs                                     # 补充文档（含 pre-commit 使用指南）
├── tests                                    # 测试目录
├── .clang-format                            # 代码格式配置
├── CMakeLists.txt                           # 根 CMake 配置
├── CONTRIBUTING.md                          # 贡献指南
├── LICENSE                                  # 许可证
├── requirements.txt                         # Python 依赖
├── SECURITY.md                              # 安全声明
└── README.md                                # 项目说明文档
```



Matmul profiling 脚本的公共基础设施位于 [`scripts/matmul_profiling.py`](scripts/matmul_profiling.py)，统一维护 CSV 指标解析、msprof 执行和结果展示。各样例保留自己的候选算法、参数限制和数据布局处理。CMake 将公共工具安装到各样例产物目录，安装后的脚本可独立运行，无需引用其他 sample 或完整源码树。

作为库导入 profiling 入口时，`parse_arguments(... --help)` 打印帮助并返回 `None`，`main(... --help)` 正常返回 `0`；仅直接执行脚本时，由最外层入口结束进程。

## 💬相关信息

- [许可证](LICENSE)
- [所属SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/ops-basic)

## 🤝联系我们

本项目的功能与文档会持续更新。

- **问题反馈**：通过 GitCode [Issues](https://gitcode.com/cann/cann-samples/issues) 提交问题
- **社区互动**：通过 GitCode [Discussions](https://gitcode.com/cann/cann-samples/discussions) 参与交流

---

<p align="center">
  <sub>Made with ❤️ by the CANN Team · <a href="https://gitcode.com/cann">More CANN Projects</a></sub>
</p>
