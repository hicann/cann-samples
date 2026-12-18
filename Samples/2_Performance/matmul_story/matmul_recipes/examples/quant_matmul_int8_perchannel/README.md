# INT8 Per-Channel 量化矩阵乘样例

## 概述

本示例在 [INT8 量化矩阵乘样例](../quant_matmul_int8/README.md) 的基础上增加 **per-channel 反量化**：

```text
C[m, n] = bf16( float32(A @ B)[m, n] * scaleA[m] * scaleB[n] )
```

- 输入矩阵 A（`int8_t`，`[M, K]`）与 B（`int8_t`，`[K, N]`）由 Cube Core 做 INT8 MMA，在 L0C 中以 INT32 累加。
- `scaleA`（`float`，`[M]`）是 per-token（逐行）反量化 scale。
- `scaleB`（`float`，`[N]`）是 per-channel（逐列）反量化 scale。
- 输出矩阵 C 为 `bfloat16_t`，逻辑形状 `[M, N]`。

## 实现结构（单 kernel 融合，CV 流水掩盖）

整个算子是**一次下发的 MIX kernel**（`__mix__(1, 2)`），AIC 与同一核上的两个 AIV 通过 CrossCore flag 协同，**没有 GM workspace 中转**：

- **AIC（Cube）**：INT8 A@B 在 L0C 中累加为 INT32，随后 fixpipe 直接写入 AIV 的 UB（NoQuant，`dual_dst_mode::split_m` 把 M 方向对半分给两个 AIV）。
- **AIV（Vector）**：从 UB 读出 INT32 累加结果，逐行完成 `INT32 -> FP32 -> 乘 scaleB -> 乘 scaleA -> BF16` 反量化后写回 GM。

**CV 流水掩盖**：每个 tile 被拆成两个阶段：

```text
AIC: [ Compute tile i+1（纯 cube，不碰 UB）][ 等 AIV flag ][ fixpipe tile i+1 ]
AIV: [ 反量化 tile i（读 UB）                     ][ 设 flag ]
```

AIC 的 `Compute()` 阶段不触碰 UB，因此 tile i+1 的矩阵乘可以与 AIV 对 tile i 的反量化并行执行；只有写共享 UB 的 `CopyL0C2Ub()` 需要等待 AIV 的"已消费"flag。同步关系：

- AIC → AIV：fixpipe 完成后 `CrossCoreSetFlag<0x2, PIPE_FIX>(0x8)`；
- AIV → AIC：反量化完成（最后一个 V 指令之后）`CrossCoreSetFlag<0x2, PIPE_V>(0x9)`。

## 目录与脚本

- `quant_matmul_int8_perchannel.asc`：宿主 + kernel 入口。
- `include/block/quant_matmul_int8_perchannel_block_mmad_mix.h`：AIC 侧 MIX BlockMmad（L1/L0 流水、Mmad、fixpipe 到 UB）。
- `include/epilogue/quant_matmul_int8_perchannel_epilogue.h`：AIV 侧 per-channel 反量化 epilogue（纯 AscendC 向量算子）。
- `include/kernel/quant_matmul_int8_perchannel_mix_kernel.h`：MIX kernel（tile 调度 + CV flag 握手）。
- `scripts/gen_data.py`：生成 `input/`（含 `input_scale_a.bin`、`input_scale_b.bin`）与 `output/cpu_output.bin`。
- `scripts/verify_result.py`：校验 `./output/npu_out.bin` 与 `./output/cpu_output.bin`。
- `scripts/run.sh`：一键串联构建（仅本目标）、数据生成、算子执行与校验。

## 支持架构

NPU ARCH 3510（Ascend 950）

## 使用约束

- 当前样例仅支持 `dav-3510` 架构，使用其它架构构建时本目标会被跳过。
- 支持通过命令行参数 `transA`/`transB` 选择 A/B 矩阵转置，二者须同时省略或同时给出；省略时等价于 `transA=false`、`transB=true`。
- `gen_data.py` 与可执行程序的转置参数须保持一致，否则 NPU 输出与 CPU golden 不匹配会导致校验失败。
- 反量化在 FP32 中进行，`INT32 -> FP32` 转换在 `|acc| < 2^24` 时精确；`gen_data.py` 生成的数据（取值 `[-5, 5]`）在常规 K 下满足该范围。
- 样例要求 tiling 满足 `baseM == mL1`、`baseN == nL1`（SWAT int8 tiling 默认满足），宿主侧有对应检查。

## 构建与运行

### 一键运行（推荐）

```bash
cd Samples/2_Performance/matmul_story/matmul_recipes/examples/quant_matmul_int8_perchannel

# 默认 transA=false、transB=true
bash scripts/run.sh 1024 2048 4096

# 指定转置组合（须与 gen_data.py 保持一致，run.sh 已自动透传）
bash scripts/run.sh 1024 2048 4096 true true

# 跳过重新构建，复用已有可执行文件
bash scripts/run.sh --skip-build 1024 2048 4096
```

### 手动构建与运行

在仓库根目录下：

```bash
cmake -S . -B build -DNPU_ARCH=dav-3510
cmake --build build --target quant_matmul_int8_perchannel
cmake --install build --prefix ./build_out
cd build_out/2_Performance/matmul_story/matmul_recipes/quant_matmul_int8_perchannel
```

#### 1. 生成测试数据

```bash
# 默认 transA=false、transB=true
python3 gen_data.py 1024 2048 4096
# 或指定转置组合
python3 gen_data.py 1024 2048 4096 true true
```

#### 2. 运行样例

```bash
# 转置参数须与 gen_data.py 保持一致
./quant_matmul_int8_perchannel 1024 2048 4096
./quant_matmul_int8_perchannel 1024 2048 4096 true true
```

可执行程序在结束后会自动执行：

```bash
python3 verify_result.py <m> <n>
```

运行成功后，终端将打印如下类似信息：

```txt
[PASS] NPU results are consistent with CPU.
```

## 参数说明

```text
<program> m k n [transA transB]
```

- `m`：矩阵 A 的行数。
- `k`：矩阵 A 的列数，同时也是矩阵 B 的归约维。
- `n`：矩阵 B 的列数，对应输出矩阵的列数。
- `transA`（可选）：A 矩阵转置信息（`0/1/true/false/t/f`）。默认为非转置。
- `transB`（可选）：B 矩阵转置信息（取值同上）。默认为转置。
