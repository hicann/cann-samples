# Introduction样例介绍

## 概述

本目录提供 Ascend C SIMD C++ API 的入门样例，覆盖核函数直调、向量计算、矩阵乘计算、融合计算以及 RegBase 向量编程等基础场景，帮助开发者了解样例工程结构、编译运行流程和常见编程模式。

## 样例列表

|  目录名称                                                   |  功能描述                                              |
| ------------------------------------------------------------ | ---------------------------------------------------- |
| [00_quickstart](./00_quickstart) | HelloWorld核函数实现 |
| [01_add](./01_add) | 基于不同编程模式的向量计算实现 |
| [02_matrix](./02_matrix) | 矩阵乘计算 |
| [03_fusion_operation](./03_fusion_operation) | 融合计算 |
| [04_reg_compute](./04_reg_compute) | 基于RegBase编程的向量计算 |

## Host 结果文件检查

`02_matrix`、`03_fusion_operation` 和 `04_reg_compute` 的七个 NumPy 校验脚本
要求 output/golden 两个文件非空、字节长度一致，并对齐各脚本声明的 float16 或
float32 元素大小。这样可避免单元素广播或忽略末尾不完整字节造成错误通过。
文件通过检查后仍使用各样例原有数值误差阈值、错误比例和 NaN/Inf 比较规则；
此检查只核实文件契约，不推断 kernel shape，也不证明设备计算精度。

在仓库根目录运行真实文件与 CLI 的 Host 回归：

```bash
python3 Samples/0_Introduction/01_simd_cpp_api/tests/host/test_result_file_contract.py
```

本次验证环境为 Python 3.12.14 / NumPy 2.3.5 和 1.26.4。
本地没有 CANN SDK/NPU，未执行样例配置、编译、硬件精度或性能测试。
`01_add/add_tpipe_tque` 已有独立 Issue #310 / PR #461，本次不改动其脚本。
