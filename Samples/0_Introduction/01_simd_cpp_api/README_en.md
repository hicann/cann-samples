# Introduction Sample Overview

## Overview

This directory provides introductory examples for Ascend C SIMD C++ API, covering basic scenarios such as direct kernel invocation, vector computation, matrix multiplication computation, fusion computation, and RegBase vector programming, helping developers understand the sample project structure, compilation and execution process, and common programming patterns.

## Sample List

| Directory Name | Function Description |
| -------------- | -------------------- |
| [00_quickstart](./00_quickstart) | HelloWorld kernel implementation |
| [01_add](./01_add) | Vector computation implementation based on different programming paradigms |
| [02_matrix](./02_matrix) | Matrix multiplication computation |
| [03_fusion_operation](./03_fusion_operation) | Fusion computation |
| [04_reg_compute](./04_reg_compute) | Vector computation based on RegBase programming |

## Host result-file validation

The seven NumPy verifiers under `02_matrix`, `03_fusion_operation` and
`04_reg_compute` require nonempty output/golden files with equal byte lengths
and complete elements of their declared float16 or float32 dtype. This prevents
scalar broadcasting and silently discarded trailing bytes from accepting damaged
results. After these checks, each sample keeps its existing numeric tolerances,
error ratio and NaN/Inf comparison rules. File validation does not infer kernel
shapes or demonstrate device precision.

Run the real-file and CLI Host regression from the repository root:

```bash
python3 Samples/0_Introduction/01_simd_cpp_api/tests/host/test_result_file_contract.py
```

Validation used Python 3.12.14 with NumPy 2.3.5 and 1.26.4. No local CANN SDK or
NPU was available; sample configuration, compilation, hardware precision and
performance were not tested locally. `01_add/add_tpipe_tque` has separate
Issue #310 / PR #461 and is unchanged here.
