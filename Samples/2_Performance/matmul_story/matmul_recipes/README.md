# 矩阵乘算子样例

## 概述

本目录汇总了矩阵乘在昇腾 AI 处理器上的典型实现样例。每个样例提供完整的算子代码、运行脚本与说明文档，便于直接编译运行并做性能对比。

## 目录结构

```text
matmul_recipes/
├── CMakeLists.txt
├── README.md
├── common/                           # 公共工具（host/kernel）及 Host CSV 解析
├── include/                          # 共享头文件（block、kernel、policy、tile 等）
└── examples/
    ├── quant_matmul_mxfp4/           # MXFP4 量化矩阵乘样例
    │   ├── README.md
    │   ├── quant_matmul_mxfp4_a_full_load.asc
    │   ├── quant_matmul_mxfp4_swat.asc
    │   ├── quant_matmul_mxfp4_swat_4_buffer.asc
    │   ├── quant_matmul_mxfp4_swat_weight_nz.asc
    │   └── scripts/
    │       ├── gen_data.py
    │       ├── verify_result.py
    │       └── quant_matmul_mxfp4_algorithm_recommend.py
    ├── quant_matmul_mxfp8/           # MXFP8（略，见该目录 README）
    ├── quant_matmul_hifp8/           # HiFloat8 量化矩阵乘（tt / tc / kc 三入口）
    │   ├── README.md
    │   ├── quant_matmul_hifp8_tt.asc
    │   ├── quant_matmul_hifp8_tc.asc
    │   ├── quant_matmul_hifp8_kc.asc
    │   └── scripts/
    │       ├── gen_data_tt.py
    │       ├── gen_data_tc.py
    │       ├── gen_data_kc.py
    │       └── verify_result.py
    ├── quant_matmul_int8/            # INT8 量化矩阵乘样例
    │   ├── README.md
    │   └── quant_matmul_int8.asc
    ├── matmul_a16w16/                # A16W16 非量化矩阵乘样例
    │   └── README.md
    ├── matmul_a32w32/                # A32W32 非量化矩阵乘样例
    │   └── README.md
    └── weight_quant_matmul_mxfp8fp4/ # MXFP8FP4 量化矩阵乘样例
        ├── README.md
        ├── weight_quant_matmul_mxfp8fp4.asc
        ├── weight_quant_matmul_mxfp8fp4_swat_4_buffer.asc
        └── scripts/
            ├── gen_data.py
            └── verify_result.py
```

## 样例列表

| 样例 | 数据类型 | 说明 |
|------|----------|------|
| [matmul_a16w16](examples/matmul_a16w16/README.md) | Float16 | A16W16 非量化矩阵乘（StreamK / SWAT） |
| [matmul_a32w32](examples/matmul_a32w32/README.md) | Float32 | A32W32 非量化矩阵乘（StreamK / SWAT） |
| [quant_matmul_int8](examples/quant_matmul_int8/README.md) | INT8 | INT8 量化矩阵乘样例 |
| [quant_matmul_mxfp4](examples/quant_matmul_mxfp4/README.md) | MXFP4 | 4 位浮点量化矩阵乘，包含 SWAT、4-Buffer、Weight NZ 与 A 全载实现 |
| [quant_matmul_mxfp8](examples/quant_matmul_mxfp8/README.md) | MXFP8 | 8 位浮点量化矩阵乘，包含 SWAT、K-Tail Stepwise Copyout 与 A 全载实现 |
| [quant_matmul_hifp8](examples/quant_matmul_hifp8/README.md) | HiFloat8（hifp8） | HiFloat8 输入、BF16 输出；PERTENSOR（`quant_matmul_hifp8_tt`）、PER_CHANNEL（`quant_matmul_hifp8_tc`）、PER_TOKEN+PER_CHANNEL MIX 架构（`quant_matmul_hifp8_kc`），见目录内 README |
| [weight_quant_matmul_mxfp8fp4](examples/weight_quant_matmul_mxfp8fp4/README.md) | MXFP8 + MXFP4 | MXFP8FP4 量化矩阵乘 |

## 使用方式

- 查看对应样例目录下的 `README.md`，按说明完成构建、运行与结果校验。
- 推荐先从 `quant_matmul_mxfp4` 开始，便于快速验证脚本与可执行文件的配套流程。

## 性能优化指南

各样例涉及的模板实现及优化策略详见 [MX 量化矩阵乘算子性能优化指南](../docs/quant_matmul_mx_performance.md)。


### Host profiling CSV 解析

四个算法推荐脚本共用 common/matmul_profile_csv.py 枚举 PROF 目录、选择最新运行、定位 profiling CSV 并解析指标单位；
公共七字段 schema 同时生成各脚本自己的冻结 ProfileMetrics 类型，保留公开类的模块归属和构造接口；
各脚本仍保留原有公共函数入口与采样行选择规则。源码目录运行时从本专题的 common/
加载该模块，CMake 安装时会将模块与对应推荐脚本放在同一目录，因此安装后的推荐命令
无需设置 PYTHONPATH 或保留源码目录。
