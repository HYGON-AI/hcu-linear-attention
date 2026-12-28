# `hcu-linear-attention`（`gfx936` / `gfx938`）接口参考手册

> 语言：**简体中文** | [English (API Reference)](api.md)

本文档定义 `hcu-linear-attention` 在 `gfx936` 与 `gfx938` HCU 架构上对外暴露的统一纯 C11 ABI（`include/hcu_la_c_api.h`）与统一 Python 接口包（`hcu_linear_attn`）、结构体二进制冻结布局、张量形状/精度/步幅约定、工作区管理及调用示例。

---

## 目录

1. [接口分层、构建产物与算子支持矩阵](#1-接口分层构建产物与算子支持矩阵)
2. [编译选项、Wheel 打包与动态库发现规则](#2-编译选项wheel-打包与动态库发现规则)
3. [第 1 层：统一纯 C11 ABI（`include/hcu_la_c_api.h`）](#3-第-1-层统一纯-c11-abiincludehcu_la_c_apih)
   - [3.1 常量、状态码、算子变体、重计算模式与标志位](#31-常量状态码算子变体重计算模式与标志位)
   - [3.2 结构体二进制冻结布局（`LP64`）](#32-结构体二进制冻结布局lp64)
   - [3.3 张量形状、数据类型、衰减门语义与融合 GDN 扩展](#33-张量形状数据类型衰减门语义与融合-gdn-扩展)
   - [3.4 统一 C11 函数接口](#34-统一-c11-函数接口)
   - [3.5 C/C++ 调用示例](#35-cc-调用示例)
4. [第 2 层：统一 Python 接口包（`hcu_linear_attn`）](#4-第-2-层统一-python-接口包hcu_linear_attn)
   - [4.1 动态库加载、打包辅助与 ABI 校验接口](#41-动态库加载打包辅助与-abi-校验接口)
   - [4.2 FLA 兼容训练与融合递推接口](#42-fla-兼容训练与融合递推接口)
   - [4.3 SGLang 推理接口（`MambaPool` 与 `HybridLinearAttnAdapter`）](#43-sglang-推理接口mambapool-与-hybridlinearattnadapter)
   - [4.4 独立融合归一化量化算子与底层 `torch.library.custom_op`](#44-独立融合归一化量化算子与底层-torchlibrarycustom_op)
5. [内存对齐、别名检查、零额外显存与 HIP Graph 约束](#5-内存对齐别名检查零额外显存与-hip-graph-约束)

---

## 1. 接口分层、构建产物与算子支持矩阵

`hcu-linear-attention` 基于零 PyTorch C++ 扩展依赖的原生 HIP/C++17 动态库，对外提供单一、统一的纯 C11 与 Python 接口栈：

| 接口层级 | 头文件 / Python 包 | 链接产物 | 适用场景 |
| --- | --- | --- | --- |
| **统一纯 C11 ABI** | [`include/hcu_la_c_api.h`](../include/hcu_la_c_api.h) | `libhcu_linear_attn.so` / `libhcu_linear_attn.a` | 框架无关的 5 类变体（`GDN`/`KDA`/`Mamba-2`/`GDP`/`GDN-2`）训练（`FWD`/`BWD`）与 SGLang 推理（`EXTEND`/`DECODE`/`TARGET_VERIFY`）、`GDN`/`KDA` 4 合 1 `SuperDecode`、`RMSNormGated`（`BF16`/`FP8`）与 `QK L2Norm` |
| **统一 Python 包** | `hcu_linear_attn`（`pip` 包名 `hcu-linear-attention`） | `libhcu_linear_attn.so`（`ctypes` + `torch.library.custom_op`） | PyTorch Autograd、`torch.compile`（`FakeTensor`）、FLA（`chunk_gated_delta_rule`、`chunk_kda`、`chunk_mamba2`、`chunk_gdp`、`chunk_gdn2`、`fused_recurrent_*`）、SGLang（`MambaPool`、`HybridLinearAttnAdapter`、`super_decode`）、HIP Graph |

### `gfx936` / `gfx938` 算子与特性支持矩阵

全部 5 类线性注意力变体均已实现分块长度 `C = 32`（`HCU_LA_CHUNK_SIZE`），支持任意分组头比例 `Hv % Hq == 0`（`1 <= Hv <= 16384`）。

| 变体枚举 | 头维度 | 分块 `FWD` 与分页 `EXTEND` | 分块 `BWD`（`I3` / `FACTORS_ONLY` / `FULL_WITH_H`） | 单步 `DECODE`（`T_q = 1`） | 投机校验 `TARGET_VERIFY`（`T_q in 2..16`） | 融合扩展能力 |
| --- | --- | --- | --- | --- | --- | --- |
| `HCU_LA_VARIANT_GDN` (`1`) | `K=128, V=128` | **已支持**（稠密、变长 varlen、分页 FP32/BF16 状态池、`AUTO_CP`、`USE_QK_L2NORM`、零拷贝跨步 `hcu_la_fwd_strided_run`） | **已支持**（`dqkv_is_fp32 == 0`：`dQ, dK, dV` 为 BF16；`dg, dbeta, dh0` 为 FP32；GQA 归约内联 Q/K L2Norm VJP） | **已支持**（`0 B` 工作区/`0 B` LDS，稠密/分页 FP32 或 BF16，跨步零拷贝 QKV，融合门控） | **已支持**（`0 B` 工作区/`0 B` LDS，线性 MTP 链与 EAGLE 树 `d_parent_token_idx`、`intermediate_states_out`、混合 FP32/BF16、`SAFE_GATE`） | `hcu_la_super_decode_run`（4 合 1）、`hcu_la_rmsnorm_gated_{bf16,quant_fp8}`、`hcu_la_qk_l2norm_{fwd,bwd}` |
| `HCU_LA_VARIANT_KDA` (`2`) | `K=128, V=128` | **已支持**（稠密 `flags==0` 与 SGLang 融合 `EXTEND` 均为 `0 B` 工作区；支持 `AUTO_CP`、`L2Norm`、`FUSE_RAW_GATE`、`SAFE_GATE`、`-1` 哨兵、`d_has_initial_state`） | **已支持**（`57,344 B/(chunk,Hv)` BFP9 `C32Tape`；内联前后置辅助核与 Split-V；`dqkv_is_fp32` 支持 `1` [FP32，默认] 或 `0` [BF16]；`dV` 为 BF16；`dg, dbeta, dh0` 为 FP32） | **已支持**（`0 B` 工作区/`0 B` LDS，K-first 与 V-first，FP32/BF16/混合精度状态池，跨步 QKV，融合门控，独立读写槽位） | **已支持**（`0 B` 工作区/`0 B` LDS，线性 MTP 链与 EAGLE 树 `d_parent_token_idx`、`intermediate_states_out`） | `hcu_la_super_decode_run`（4 合 1）、核内融合 Q/K L2Norm 与原始门控投影 |
| `HCU_LA_VARIANT_MAMBA2` (`3`) | `K,V in {64,128}` | **已支持**（`<= 19.5 KiB` LDS；稠密/变长/分页、可选 `d_skip` 与 `z_gate` SiLU 融合） | **已支持**（`<= 21.0 KiB` LDS；3 种重计算模式、稠密/变长 `dd_skip` 与 `dz`、零原子 GQA） | **已支持**（`0 B` 工作区/`0 B` LDS，全部 `(K,V) in {64,128}^2`、K/V-first、FP32/BF16） | **已支持**（`0 B` 工作区/`0 B` LDS，线性 MTP 链与 EAGLE 树、`intermediate_states_out`） | 融合 `d_skip` + `z_gate` SiLU |
| `HCU_LA_VARIANT_GDP` (`4`) | `K=V=128, n_h in 2..4` | **已支持**（`19.5 KiB` LDS；多 Householder `n_h in 2..4`、稠密/变长/分页、`L2Norm`） | **已支持**（`<= 23.1 KiB` LDS；3 种重计算模式、零原子 GQA） | **已支持**（`0 B` 工作区/`0 B` LDS、`n_h in 2..4`、K/V-first、FP32/BF16） | **已支持**（`0 B` 工作区/`0 B` LDS，线性 MTP 链与 EAGLE 树、`intermediate_states_out`） | 核内 Q/K L2Norm 与 beta sigmoid |
| `HCU_LA_VARIANT_GDN2` (`5`) | `K=128, V=128` | **已支持**（`<= 20.5 KiB` LDS；逐通道 `beta`/`w`/`g`、`SAFE_GATE` Frobenius 边界、稠密/变长/分页） | **已支持**（`<= 20.5 KiB` LDS；无相消前缀+后缀 `dG`、3 种重计算模式、零原子 GQA） | **已支持**（`0 B` 工作区/`0 B` LDS、K/V-first、FP32/BF16、`SAFE_GATE`） | **已支持**（`0 B` 工作区/`0 B` LDS，线性 MTP 链与 EAGLE 树、`intermediate_states_out`） | 核内 Q/K L2Norm、`SAFE_GATE`、beta sigmoid |

---

## 2. 编译选项、Wheel 打包与动态库发现规则

### CMake 构建参数

| 参数 / 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `GFX_VERSION` | `"938"` | 目标 HCU 架构：`"938"`（`gfx938`）或 `"936"`（`gfx936`），其余值在配置阶段直接报错退出。 |
| `ROCM_PATH` | 自动探测 | 包含 `include/hip/hip_runtime.h` 的工具链根目录（依次探测环境变量 `ROCM_PATH`、`HIP_PATH`、`DTK_ROOT` 及 `/opt/rocm*`、`/opt/dtk*`）。 |
| `CLANG_TOOLCHAIN_DIR` | `""` | 可选的 Clang++ 编译器目录覆盖路径。 |
| `HCU_LA_HOST_ONLY` | `OFF` | 设为 `ON` 时仅编译纯主机侧 C11/C++17 ABI 校验库（定义 `HCU_LA_HOST_STUB=1`）与主机单元测试，无需设备端编译器。 |
| `HCU_LA_BUILD_ASM_GATES` | `ON` | 为每个设备编译单元输出 `.asm` 并自动执行 [`gates/check_asm_gates_gfx938.py`](../gates/check_asm_gates_gfx938.py) 静态门禁（0 spill、LDS <= 32 KiB、驻留度与 `.text <= 32 KiB`）。 |
| `HCU_LA_BUILD_TESTS` | `ON` | 编译 `test_hcu_la_c11_header`、`test_hcu_la_c_api_host`、`test_gdn_e2e` 与 `test_kda_e2e`。 |

### Python Wheel 打包（`setup.py` / `pyproject.toml`）

```bash
# 为 gfx938（默认）或 gfx936 构建 hcu-linear-attention Wheel
# （包内自动封装 hcu_linear_attn/lib/libhcu_linear_attn.so 与 hcu_linear_attn/include/hcu_la_c_api.h）
GFX_VERSION=938 pip wheel . --no-build-isolation -w dist/
GFX_VERSION=936 pip wheel . --no-build-isolation -w dist/

# 直接复用已通过门禁校验的动态库打包，跳过二次编译
HCU_LA_PREBUILT_LIB=/path/to/build_938/libhcu_linear_attn.so pip wheel . --no-build-isolation -w dist/
```

打包支持的环境变量：`GFX_VERSION`（`938` | `936`）、`ROCM_PATH` / `HIP_PATH` / `DTK_ROOT`、`CLANG_TOOLCHAIN_DIR`、`HCU_LA_PREBUILT_LIB`、`HCU_LA_BUILD_JOBS`、`HCU_LA_VERSION`、`HCU_LA_LOCAL_VERSION`、`HCU_LA_EXPECT_TAG`、`HCU_LA_BUILD_INFO`。

### 运行时动态库查找优先级（`hcu_linear_attn`）

1. 调用 `hcu_linear_attn.load_library(path)` 或 `get_library(path)` 显式传入的路径
2. 环境变量 `HCU_LA_LIB_PATH=/path/to/libhcu_linear_attn.so`
3. 包内目录（`hcu_linear_attn/` 或 Wheel 内置 `hcu_linear_attn/lib/libhcu_linear_attn.so`）
4. 仓库或当前工作目录下的 `build/`、`build_938/`、`build_936/`、`build_host/`、`build-release/`
5. 系统动态链接器搜索路径（`LD_LIBRARY_PATH`）

---

## 3. 第 1 层：统一纯 C11 ABI（`include/hcu_la_c_api.h`）

[`include/hcu_la_c_api.h`](../include/hcu_la_c_api.h) 为严格兼容 `-std=c11 -pedantic` 与 `-std=c++17` 的纯 C 头文件，不包含任何 C++ STL 或 PyTorch 头文件。

### 3.1 常量、状态码、算子变体、重计算模式与标志位

```c
#define HCU_LA_ABI_VERSION       1u
#define HCU_LA_CHUNK_SIZE        32
#define HCU_LA_MAX_VERIFY_TOKENS 16
```

#### `HcuLaStatus` 返回状态码

| 枚举项 | 数值 | 含义 |
| --- | --- | --- |
| `HCU_LA_STATUS_SUCCESS` | `0` | 参数校验或核函数异步发射成功。 |
| `HCU_LA_STATUS_INVALID_VALUE` | `1` | 必选指针为空、`struct_size`/`abi_version` 不匹配、形状/步幅/对齐非法、保存因子指针组合非法、工作区字节不足，或可写输出缓冲区存在非法地址重叠。 |
| `HCU_LA_STATUS_UNSUPPORTED` | `2` | 算子变体、头维度或标志位组合在 `gfx936`/`gfx938` 上未实现（或链接到了 `HCU_LA_HOST_STUB=1` 纯主机桩库）。 |
| `HCU_LA_STATUS_HIP_ERROR` | `4` | 底层 HIP 运行时核函数发射或流错误。 |

#### `HcuLaCkptMode` 训练激活重计算与保存模式

| 枚举项 | 数值 | 因子指针约束（`saved_factor0`、`saved_factor1`、`saved_h`） | 跨层驻留显存 |
| --- | --- | --- | --- |
| `HCU_LA_CKPT_NONE_RECOMPUTE` | `0` | **3 个指针必须全部为 `NULL`**（传入非空将返回 `INVALID_VALUE`）。用于推理 `EXTEND` 与训练默认 `I3` 重计算模式。 | **`0 B`** |
| `HCU_LA_CKPT_FACTORS_ONLY` | `1` | `saved_factor0 != NULL`、`saved_factor1 != NULL`，且 **`saved_h == NULL`**。仅保存块内因子（GDN 为 `A, g`；KDA 为 `Aqk, Akk`），不保存块首状态 `H_before`。 | GDN：`68 B / (tok, Hv)`<br>KDA：`128 B / (tok, Hv)` |
| `HCU_LA_CKPT_FULL_WITH_H` | `2` | `saved_factor0 != NULL`、`saved_factor1 != NULL`、`saved_h != NULL`（BWD 中若仅提供 `saved_h`，允许 `saved_factor0/1` 同时为 `NULL`）。 | 块内因子 + `32 KiB / (chunk, Hv)` BF16 `H_before` |

#### `HcuLaFlags` 位掩码详解

| 标志位 | 位值 | 在 `GDN`（`gfx936`/`gfx938`）上的行为 | 在 `KDA`（`gfx936`/`gfx938`）上的行为 |
| --- | --- | --- | --- |
| `HCU_LA_FLAG_NONE` | `0u` | 默认 K-first（`[K, V]`）FP32 状态，`fusion.scale == 0.0f` 自动解析为 `1 / sqrt(128)`。 | 默认 K-first（`[K, V]`）FP32 状态；FWD/BWD 中 `decay_g_ptr` 为块内 `log2` 前缀和，Recurrent 中为逐 token 自然对数衰减 `g`。 |
| `HCU_LA_FLAG_STATE_V_FIRST` | `1u << 0` | 状态张量（`initial_state`、`final_state`、`saved_h`、`state_in/out`、`dh0`、`dht`）采用 V-major `[..., Hv, V=128, K=128]`。 | 同左（`[..., Hv, V=128, K=128]`）；注意 KDA 的内部块保存张量 `saved_h` 固定为 K-first `[total_chunks, Hv, 128, 128]`。 |
| `HCU_LA_FLAG_USE_QK_L2NORM` | `1u << 1` | FWD/Decode 融合 FP32 Q/K L2 归一化 $\hat{x} = x / \sqrt{\|x\|_2^2 + \varepsilon}$，BWD 精确回传 L2Norm VJP（不修改调用方输入 `q_ptr`/`k_ptr`）。 | 同左；在 SGLang `EXTEND` 与 `DECODE`/`TARGET_VERIFY` 中均在核内寄存器直接完成（`0 B` 额外工作区）。 |
| `HCU_LA_FLAG_FUSE_RAW_GATE` | `1u << 2` | 在 `hcu_la_recurrent_run`（`DECODE`）中支持：从 `raw_a_ptr`、`raw_b_ptr`、`a_log_ptr`、`dt_bias_ptr` 融合计算 `g, beta`。 | FWD/BWD 中：`a_log_ptr == NULL` 表示 `decay_g_ptr` 为逐 token 自然对数衰减 $g_{\text{nat}} \le 0$；`a_log_ptr != NULL` 融合 $-\exp(a_{\log})\operatorname{softplus}(x + \text{dt\_bias})$。Recurrent 中开启此位要求 `a_log_ptr != NULL`。 |
| `HCU_LA_FLAG_FUSE_BETA_SIGMOID` | `1u << 3` | 在 GDN 融合门控 `DECODE` 内隐含生效；GDN `recurrent_run` 不支持单独置位。 | 对输入执行 $\beta = \sigma(\text{beta\_in})$（若同时置位 `ALLOW_NEG_EIGVAL` 则再乘 `2`）。 |
| `HCU_LA_FLAG_ALLOW_NEG_EIGVAL` | `1u << 4` | GDN `recurrent_run` 不支持。 | 将有效更新率放大为 $\beta \leftarrow 2\beta$，允许 Householder 特征值落在 $(-1, 1)$。 |
| `HCU_LA_FLAG_SAFE_GATE` | `1u << 5` | GDN 忽略。 | 当 `fusion.lower_bound < 0.0f` 时，对逐通道自然对数衰减施加下界截断 $g \ge \text{lower\_bound}$。 |
| `HCU_LA_FLAG_PAGED_INIT_STATE` | `1u << 6` | 通过 `d_cache_indices` 索引读取 `initial_state_ptr` / `state_in_ptr`。 | 通过 `d_cache_indices` 索引读取 `initial_state_ptr` / `state_in_ptr`（`slot < 0` 或 `>= num_state_slots` 时按 $H_0 = 0$ 处理）。 |
| `HCU_LA_FLAG_PAGED_FINAL_STATE` | `1u << 7` | 通过 `d_cache_indices` 索引写回 `final_state_ptr` / `state_out_ptr`。 | 通过 `d_cache_indices`（或 Recurrent 中的 `d_write_cache_indices`）索引写回状态池。 |
| `HCU_LA_FLAG_INIT_STATE_BF16` | `1u << 8` | `initial_state_ptr` / `state_in_ptr` 元素类型为 IEEE BF16（`2 B/elem`）。 | 同左（非原地更新时允许输入状态与输出状态分别使用 BF16 与 FP32）。 |
| `HCU_LA_FLAG_FINAL_STATE_BF16` | `1u << 9` | `final_state_ptr` / `state_out_ptr` 元素类型为 IEEE BF16（`2 B/elem`）。 | 同左。 |
| `HCU_LA_FLAG_INTERMEDIATE_STATE_BF16` | `1u << 10` | `TARGET_VERIFY` 中 `intermediate_states_out_ptr` `[B, T_q, Hv, 128, 128]` 以 IEEE BF16 存储每步草稿状态。 | `intermediate_states_out_ptr` `[B, T_q, Hv, 128, 128]` 以 IEEE BF16 存储每步草稿更新后的状态。 |
| `HCU_LA_FLAG_AUTO_CP` | `1u << 11` | 开启卡内长序列 Auto-CP 分段并行（最小分段 `25` 个 chunk）。 | 在稠密非分页 `I3` 形状（`B * Hv <= 96` 且单序列 `>= 8` 个 chunk）上启用两阶段块并行 FWD。 |
| `HCU_LA_FLAG_LITERAL_ZERO_SCALE` | `1u << 12` | 将 `fusion.scale == 0.0f` 视为字面量 `0.0f`，而非默认的 `1 / sqrt(128)`。 | 同左。 |

#### `HcuLaSuperDecodeFlags` 位掩码（`HcuLaSuperDecodeParams::flags`）

| 标志位 | 位值 | 含义 |
| --- | --- | --- |
| `HCU_LA_SUPER_DECODE_FLAG_NONE` | `0u` | FP32 V-first 状态池、`int64` 槽位索引、不执行 SiLU/L2Norm、逐头 `[Hv, 128]` BF16 RMSNorm 权重。 |
| `HCU_LA_SUPER_DECODE_FLAG_CONV_SILU` | `1u << 0` | `causal_conv1d_update` 后执行 SiLU 激活（`hcu_la_super_decode_params_init` 默认置位）。 |
| `HCU_LA_SUPER_DECODE_FLAG_USE_QK_L2NORM` | `1u << 1` | 对卷积后的 `q`、`k` 执行 FP32 L2 归一化（`*_init` 默认置位）。 |
| `HCU_LA_SUPER_DECODE_FLAG_NORM_BEFORE_GATE` | `1u << 2` | `1`：`RMSNorm(x) * SiLU(z)`（`*_init` 默认置位）；`0`：`RMSNorm(x * SiLU(z))`。 |
| `HCU_LA_SUPER_DECODE_FLAG_SSM_IS_BF16` | `1u << 3` | `ssm_state_ptr`（`[num_slots, Hv, V=128, K=128]`）为 BF16（`*_init` 默认置位；`0` 为 FP32）。 |
| `HCU_LA_SUPER_DECODE_FLAG_CONV_STATE_IS_FP32` | `1u << 4` | `conv_state_ptr` 为 FP32（`0` 为 BF16）。 |
| `HCU_LA_SUPER_DECODE_FLAG_CONV_W_IS_FP32` | `1u << 5` | `conv_weight_ptr` 为 FP32（`0` 为 BF16）。 |
| `HCU_LA_SUPER_DECODE_FLAG_CONV_BIAS_IS_FP32` | `1u << 6` | `conv_bias_ptr` 为 FP32（`0` 为 BF16）。 |
| `HCU_LA_SUPER_DECODE_FLAG_AB_IS_FP32` | `1u << 7` | `a_ptr` 与 `b_ptr` 为 FP32（`0` 为 BF16）。 |
| `HCU_LA_SUPER_DECODE_FLAG_DT_BIAS_IS_FP32` | `1u << 8` | `dt_bias_ptr` 为 FP32（`0` 为 BF16）。 |
| `HCU_LA_SUPER_DECODE_FLAG_NORM_W_IS_FP32` | `1u << 9` | `norm_weight_ptr` 为 FP32（`0` 为 BF16）。 |
| `HCU_LA_SUPER_DECODE_FLAG_NORM_W_SHARED` | `1u << 10` | `norm_weight_ptr` 为跨头共享 `[128]`（`*_init` 默认置位；`0` 为逐头 `[Hv, 128]`）。 |
| `HCU_LA_SUPER_DECODE_FLAG_IDX_IS_I32` | `1u << 11` | `cache_indices_ptr` 为 `int32_t[B]`（`*_init` 默认置位；`0` 为 `int64_t[B]`）。 |
| `HCU_LA_SUPER_DECODE_FLAG_SKIP_CONV` | `1u << 12` | 跳过 `causal_conv1d_update`（不使用 `conv_state_ptr` / `conv_weight_ptr`）。 |

---

### 3.2 结构体二进制冻结布局（`LP64`）

所有公共描述符均在 C11/C++17 侧通过 `static_assert(sizeof(...))`、在 Python 侧通过 `hcu_linear_attn.assert_abi_layout()` 锁定字节大小与字段偏移。构造参数前必须先调用对应的 `hcu_la_*_params_init`。

| 结构体 | 冻结字节数（`LP64`） | 用途 |
| --- | --- | --- |
| `HcuLaTopology` | `112 B` | 批大小、总 token 数、序列数、头数、稠密/变长（`d_cu_seqlens`、`d_chunk_offsets`）以及 SGLang 分页 `MambaPool` 寻址（`d_cache_indices`、`d_has_initial_state`、`state_slot_stride_elems`、`num_state_slots`）。 |
| `HcuLaGateFusion` | `80 B` | 缩放系数、L2Norm $\varepsilon$、softplus/下界标量、门控输入精度标志及融合门控权重指针（`a_log_ptr`、`dt_bias_ptr`、`raw_a_ptr`、`raw_b_ptr`）。 |
| `HcuLaFwdParams` | `344 B` | 前向训练与 SGLang `EXTEND` 参数描述符（`struct_size = 344`、`abi_version = 1`）。 |
| `HcuLaBwdParams` | `424 B` | 反向训练梯度描述符（`struct_size = 424`、`abi_version = 1`）。 |
| `HcuLaRecurrentParams` | `288 B` | 零工作区 `DECODE`（`T_q = 1`）与 `TARGET_VERIFY`（`T_q in 2..16`）推理描述符（`struct_size = 288`、`abi_version = 1`）。 |
| `HcuLaSuperDecodeParams` | `280 B` | 4 合 1 融合 V-first GDN / KDA `SuperDecode`（`T = 1`，`0 B` 调用方工作区）描述符（`struct_size = 280`、`abi_version = 1`）。 |

#### `HcuLaTopology`（`112 B`）字段说明

| 字段名 | C 类型 | `*_init` 默认值 | 契约说明 |
| --- | --- | --- | --- |
| `batch_size` | `int` | `1` | `> 0`。当 `is_varlen != 0` 时必须为 `1`。 |
| `num_tokens` | `int` | `0` | **整个 Batch 的总 token 数**：稠密模式下为 `B * T_seq`（要求 `num_tokens % batch_size == 0`）；变长模式下为打包总长 `cu_seqlens[num_sequences]`。`num_tokens == 0` 时安全空操作返回 `SUCCESS`。 |
| `num_sequences` | `int` | `1` | 稠密模式下必须等于 `batch_size`；变长模式下为打包序列条数 `S >= 0`。 |
| `total_chunks` | `int` | `0` | 全部序列的 32-token 分块总数。传 `0` 时自动推导：稠密为 `B * ceil(T_seq / 32)`；变长提供 `host_cu_seqlens` 时精确求和，未提供时取安全上界 `ceil(num_tokens / 32) + S`。 |
| `num_query_heads` | `int` | `0` | 查询/键头数 `Hq > 0`。 |
| `num_value_heads` | `int` | `0` | 值/状态头数 `Hv > 0`、`Hv <= 16384`，且必须满足 **`Hv % Hq == 0`**。 |
| `head_dim_k`, `head_dim_v` | `int` | `128, 128` | `GDN` 与 `KDA` 均必须为 `128`。 |
| `householder_steps` | `int` | `1` | `GDN` 与 `KDA` 均必须为 `1`。 |
| `is_varlen` | `int` | `0` | `0` 为稠密 `[B, T_seq, ...]`；非 `0` 为变长打包 `[1, num_tokens, ...]`（`S > 0` 时要求 `d_cu_seqlens != NULL`）。 |
| `cache_indices_is_i64` | `int` | `0` | `0` 表示 `d_cache_indices` 为 `int32_t[S]`；非 `0` 表示 `int64_t[S]`。 |
| `num_xcds` | `int` | `0` | `>= 0`（`0` 在单 Die `gfx936`/`gfx938` 上自动取 `1`）。 |
| `execution_cu_limit` | `int` | `0` | `>= 0`（`0` 使用设备全部 CU；`> 0` 限制持久化线程块数）。 |
| `host_cu_seqlens` | `const int64_t*` | `NULL` | 可选的主机侧 `int64_t[S + 1]` 累积序列长度副本，避免推导精确 `total_chunks` 时触发 D2H 同步。 |
| `d_cu_seqlens` | `const int64_t*` | `NULL` | 设备侧累积序列长度 `int64_t[S + 1]`（`is_varlen != 0 && S > 0` 时必传）。 |
| `d_chunk_offsets` | `const int64_t*` | `NULL` | 可选的设备侧分块前缀偏移 `int64_t[S + 1]`（可由 `hcu_la_prepare_varlen_chunk_offsets` 预计算；传 `NULL` 时在设备端自动生成以保证零同步 HIP Graph 捕获）。 |
| `d_cache_indices` | `const void*` | `NULL` | 设备侧状态池槽位映射 `int32_t[S]` 或 `int64_t[S]`。槽位 `< 0`（或 `num_state_slots > 0` 时 `>= num_state_slots`）跳过状态池读写（GDN Decode/分页 Prefill 与 KDA Recurrent 对填充槽位输出全零；KDA `EXTEND` 以 $H_0 = 0$ 计算输出且不写回状态池）。 |
| `d_has_initial_state` | `const uint8_t*` | `NULL` | 可选设备侧掩码 `uint8_t[S]`（KDA `EXTEND` / `Recurrent`）：元素为 `0` 时在寄存器内直接令 $H_0 = 0$（零 HBM 读取），但仍将末态 $H_T$ 写入 `d_cache_indices[s]`。 |
| `state_slot_stride_elems` | `int64_t` | `0` | 相邻状态槽位之间的元素步幅（`0` 默认紧凑 `Hv * 16384`；`> 0` 时必须为**偶数**且 `>= Hv * 16384`）。 |
| `num_state_slots` | `int64_t` | `0` | 状态池总槽位数（`0` 在校验地址跨度时回退为 `num_sequences`；当池容量 `> num_sequences` 时应显式填写以完整校验池边界不重叠）。 |

#### `HcuLaGateFusion`（`80 B`）字段说明

| 字段名 | C 类型 | `*_init` 默认值 | 契约说明 |
| --- | --- | --- | --- |
| `scale` | `float` | `0.0f` | 必须为有限浮点数。未置位 `HCU_LA_FLAG_LITERAL_ZERO_SCALE` 时，`0.0f` 自动解析为 $1 / \sqrt{128} \approx 0.08838835$。 |
| `l2norm_eps` | `float` | `1e-6f` | 有限且 `>= 0.0f`（显式 `0.0f` 按字面量生效），供 `HCU_LA_FLAG_USE_QK_L2NORM` 使用。 |
| `softplus_beta` | `float` | `1.0f` | 有限浮点数（核内 `<= 0.0f` 回退为 `1.0f`）：$\operatorname{softplus}(x) = \frac{1}{\beta}\ln(1 + e^{\beta x})$。 |
| `softplus_threshold` | `float` | `20.0f` | 线性旁路阈值：当 $\beta x > \text{threshold}$ 时直接返回 $x$。 |
| `lower_bound` | `float` | `0.0f` | KDA 开启 `HCU_LA_FLAG_SAFE_GATE` 且 `lower_bound < 0.0f` 时的自然对数衰减下界。 |
| `dt_bias_is_bf16` | `int` | `0` | `0`：`dt_bias_ptr` 为 `FP32`；非 `0`：`BF16`。 |
| `gating_input_is_fp32` | `int` | `0` | 控制门控输入精度：融合投影（`FUSE_RAW_GATE`）下 `0` 表示 `raw_a_ptr`/`raw_b_ptr` 为 `BF16`，非 `0` 为 `FP32`。**在 KDA 中该字段同时决定 `beta_ptr` 的精度（`0` = 默认 `BF16`，非 `0` = `FP32`）**。 |
| `d_skip_per_channel` | `int` | `0` | `MAMBA2` 预留字段（GDN/KDA 保持 `0`）。 |
| `a_log_ptr` | `const float*` | `NULL` | `FP32 [Hv]` 权重 `A_log`（用于 `HCU_LA_FLAG_FUSE_RAW_GATE` 融合投影）。 |
| `dt_bias_ptr` | `const void*` | `NULL` | 可选 `FP32` 或 `BF16`（由 `dt_bias_is_bf16` 指定）偏置：GDN Decode 为 `[Hv]`，KDA 为 `[Hv, 128]`。 |
| `raw_a_ptr` | `const void*` | `NULL` | `softplus` 前原始门控激活：GDN Decode 为 `[B, Hv]`，KDA 为 `[num_tokens, Hv, 128]`。 |
| `raw_b_ptr` | `const void*` | `NULL` | `sigmoid` 前原始 $\beta$ 激活 `[..., Hv]`。 |
| `d_skip_ptr`, `z_gate_ptr` | `const void*` | `NULL, NULL` | `GDN` 与 `KDA` 下**必须为 `NULL`**（非空将返回 `INVALID_VALUE`）。 |

#### `HcuLaSuperDecodeParams`（`280 B`）字段说明

| 字段名 | C 类型 | `*_init` 默认值 | 契约说明 |
| --- | --- | --- | --- |
| `struct_size`, `abi_version` | `uint32_t` | `280, 1` | 由 `hcu_la_super_decode_validate` 严格校验。 |
| `variant` | `HcuLaVariant` | `HCU_LA_VARIANT_GDN` | 支持 `HCU_LA_VARIANT_GDN`（`1`）与 `HCU_LA_VARIANT_KDA`（`2`）；其余变体返回 `UNSUPPORTED`。 |
| `flags` | `uint32_t` | `CONV_SILU \| USE_QK_L2NORM \| NORM_BEFORE_GATE \| SSM_IS_BF16 \| NORM_W_SHARED \| IDX_IS_I32` | `HcuLaSuperDecodeFlags` 位掩码组合。 |
| `q_ptr`, `k_ptr` | `const void*` | `NULL` | 必传 `BF16` `[B, Hq * 128]`（`4 B` 对齐），`q/k_row_stride_elems >= Hq * 128`（`0` 默认紧凑）。 |
| `v_ptr`, `z_ptr` | `const void*` | `NULL` | `v_ptr` 必传 `BF16` `[B, Hv * 128]`；`z_ptr` 可选 `BF16` `[B, Hv * 128]`（`NULL` 跳过 SiLU 门控）。 |
| `a_ptr`, `b_ptr` | `const void*` | `NULL` | 必传 `[B, Hv]` 原始门控输入（默认 `BF16`，置位 `AB_IS_FP32` 时为 `FP32`）。 |
| `a_log_ptr`, `dt_bias_ptr` | `const float*`, `const void*` | `NULL` | 必传 `[Hv]`：`a_log_ptr` 为 `FP32`；`dt_bias_ptr` 默认 `BF16`（置位 `DT_BIAS_IS_FP32` 时为 `FP32`）。 |
| `conv_state_ptr` | `void*` | `NULL` | 未置位 `SKIP_CONV` 时必传：原地更新 `[num_slots, conv_dim, W-1]` 或 `[num_slots, W-1, conv_dim]`（`conv_dim = 2*Hq*128 + Hv*128`），由 `conv_state_{slot,dim,tok}_stride_elems` 描述步幅。 |
| `conv_weight_ptr`, `conv_bias_ptr` | `const void*` | `NULL` | 未置位 `SKIP_CONV` 时 `conv_weight_ptr` 必传（`[conv_dim, W]`，`W = conv_width in {2, 3, 4}`）；`conv_bias_ptr` 可选 `[conv_dim]`。 |
| `ssm_state_ptr` | `void*` | `NULL` | 必传 V-first 分页状态池 `[num_slots, Hv, V=128, K=128]`，支持 `BF16`（`SSM_IS_BF16`）或 `FP32`，`ssm_slot_stride_elems >= Hv * 16384`（`0` 默认紧凑）。 |
| `norm_weight_ptr` | `const void*` | `NULL` | 可选 RMSNorm 权重：`NORM_W_SHARED` 置位时为 `[128]`，否则为 `[Hv, 128]`；传 `NULL` 时跳过 RMSNorm。 |
| `cache_indices_ptr` | `const void*` | `NULL` | 可选 `int32_t[B]`（`IDX_IS_I32`）或 `int64_t[B]`（传 `NULL` 时按行号 `0..B-1` 寻址；`< 0` 跳过状态更新并将输出置零）。 |
| `out_ptr` | `void*` | `NULL` | 必传 `BF16` `[B, Hv, 128]`（`out_row_stride_elems == 0` 或 `>= Hv * 128`）。 |
| `batch_size`, `num_query_heads`, `num_value_heads`, `num_state_slots`, `conv_width`, `num_xcds` | `int` | `0, 0, 0, 0, 4, 0` | `batch_size == 0` 为合法空操作；`Hv % Hq == 0`；未置位 `SKIP_CONV` 时 `conv_width in {2, 3, 4}`。 |
| `scale`, `l2norm_eps`, `rms_eps` | `float` | `0.0f, 1e-6f, 1e-6f` | `scale == 0.0f` 自动解析为 `1 / sqrt(128)`。 |

---

### 3.3 张量形状、数据类型、衰减门语义与融合 GDN 扩展

记 $N = \text{topo.num\_tokens}$，$S = \text{topo.num\_sequences}$，$C_{\text{tot}} = \text{total\_chunks}$，$N_{\text{slots}} = \text{num\_state\_slots} > 0 \ ? \ \text{num\_state\_slots} : S$。

#### 前向（`HcuLaFwdParams`）与反向（`HcuLaBwdParams`）张量规格表

| 指针字段 | 逻辑形状（紧凑行主序） | `GDN` 数据类型 | `KDA` 数据类型 | 说明 |
| --- | --- | --- | --- | --- |
| `q_ptr`, `k_ptr` | `[N, Hq, 128]` | `BF16` | `BF16` | `N > 0` 时必传。在 `GDN`（`B == 1`）上，`hcu_la_fwd_strided_run` 支持 16B 对齐跨步行视图（`stride % 8 == 0`）。 |
| `v_ptr`, `o_ptr`, `dout_ptr` | `[N, Hv, 128]` | `BF16` | `BF16` | `N > 0` 时必传。 |
| `decay_g_ptr` | GDN：`[N, Hv]`<br>KDA：`[N, Hv, 128]` | `FP32` | `FP32`（`FUSE_RAW_GATE && !gating_input_is_fp32 && a_log != NULL` 时可为 `BF16`） | 未通过 `raw_a_ptr` 提供融合输入时必传；KDA 衰减输入模式见下文。 |
| `beta_ptr` | `[N, Hv]` | `FP32` | **`BF16`**（`gating_input_is_fp32 == 0` 默认）或 **`FP32`**（`!= 0`） | 未通过 `raw_b_ptr` 提供融合输入时必传。 |
| `write_w_ptr`, `dw_ptr` | GDN/KDA 不使用 | 必须为 `NULL` | 必须为 `NULL` | `GDN2` 预留字段。 |
| `initial_state_ptr` | `[N_slots, Hv, 128, 128]`（`[K,V]` 或 `[V,K]`） | `FP32` 或 `BF16`（`INIT_STATE_BF16`） | `FP32` 或 `BF16`（`INIT_STATE_BF16`） | 可选（`NULL` 表示 $H_0 = 0$）。注意：GDN BWD 仅支持 `FP32` `initial_state_ptr`。 |
| `final_state_ptr`（FWD） | `[N_slots, Hv, 128, 128]`（`[K,V]` 或 `[V,K]`） | `FP32` 或 `BF16`（`FINAL_STATE_BF16`） | `FP32` 或 `BF16`（`FINAL_STATE_BF16`） | 可选。当首末状态元素精度一致时，允许 `final_state_ptr == initial_state_ptr` 原地更新。 |
| `saved_factor0_ptr` | `[N, Hv, 32]` | `BF16`（下三角逆矩阵 $A$） | `BF16`（$A_{qk} \cdot \text{scale}$） | 仅在 `FACTORS_ONLY` / `FULL_WITH_H` 模式下非空。 |
| `saved_factor1_ptr` | GDN：`[N, Hv]`<br>KDA：`[N, Hv, 32]` | `FP32`（块内对数衰减前缀和） | `BF16`（单位下三角矩阵 $A_{kk}$） | 仅在 `FACTORS_ONLY` / `FULL_WITH_H` 模式下非空。 |
| `saved_h_ptr` | `[C_tot, Hv, 128, 128]` | `BF16`（布局随 `STATE_V_FIRST`） | `BF16`（固定 K-first `H_before`） | 仅在 `FULL_WITH_H` 模式下非空。 |
| `cp_h0_ptr` | `[cp_h0_bytes / 4]` | `FP32` | `FP32` | 可选的 Auto-CP 分段初态缓存（大小由 `hcu_la_fwd_cp_cache_bytes` 查询）。 |
| `dht_ptr`, `dh0_ptr`（BWD） | `[S, Hv, 128, 128]`（`[K,V]` 或 `[V,K]`） | `FP32` | `FP32` | 可选的末态上游梯度 `dht_ptr` 与初态输出梯度 `dh0_ptr`。 |
| `dq_ptr`, `dk_ptr`（BWD） | `[N, Hq, 128]` | `BF16`（`dqkv_is_fp32` **必须为 `0`**） | `FP32`（`dqkv_is_fp32 != 0`）或 `BF16`（`== 0`） | 注意：`hcu_la_bwd_params_init` 默认清零 `dqkv_is_fp32 = 0`；C 调用方若需 KDA 输出 FP32 `dQ, dK` 请显式置 `1`（Python `bwd_op` 对 KDA 默认取 `1`）。 |
| `dv_ptr`（BWD） | `[N, Hv, 128]` | `BF16` | `BF16` | 固定为 `BF16`。 |
| `dg_ptr`（BWD） | GDN：`[N, Hv]`<br>KDA：`[N, Hv, 128]` | `FP32` | `FP32`（$\partial \mathcal{L} / \partial g_{\text{nat}}$） | 始终输出对逐 token 自然对数衰减 $g_{\text{nat}}$ 的 `FP32` 梯度（当 `a_log_ptr != NULL` 时为对 `softplus` 前输入的梯度）。 |
| `dbeta_ptr`（BWD） | `[N, Hv]` | `FP32` | `FP32` | 固定为 `FP32`。 |
| `dz_ptr`, `dd_skip_ptr`（BWD） | GDN/KDA 不使用 | 必须为 `NULL` | 必须为 `NULL` | `MAMBA2` 预留字段。 |

#### KDA 衰减门输入的 4 种工作模式

1. **块内 `log2` 前缀和模式（FWD/BWD，`FUSE_RAW_GATE == 0`）**：`decay_g_ptr` 为 `FP32 [N, Hv, 128]`，存放每个 32-token 分块内部的以 2 为底包含式前缀和 $G_r = \sum_{u=0}^{r} g_{\text{nat}, u} \cdot \log_2 e$；`BWD` 输出的 `dg_ptr` 仍为自然对数域梯度 $\partial \mathcal{L} / \partial g_{\text{nat}}$。
2. **逐 Token 自然对数模式（FWD/BWD，`FUSE_RAW_GATE != 0` 且 `fusion.a_log_ptr == NULL`）**：`decay_g_ptr` 直接传入逐 token 自然对数衰减 $g_{\text{nat}} \le 0$（与 `fla.ops.kda.chunk_kda` 语义一致），核内自动完成块内 `log2` 前缀和。
3. **融合门控投影模式（FWD/BWD/Recurrent，`FUSE_RAW_GATE != 0` 且 `fusion.a_log_ptr != NULL`）**：核内直接融合计算 $g_{\text{nat}} = -\exp(\text{a\_log}[h_v]) \cdot \operatorname{softplus}(x + \text{dt\_bias})$，优先从 `fusion.raw_a_ptr` 读取 $x$（KDA 在 `raw_a_ptr == NULL` 时回退读取 `decay_g_ptr`）。
4. **递推推理非融合模式（`HcuLaRecurrentParams` 中 `FUSE_RAW_GATE == 0`）**：GDN（`[B, 1, Hv]`）与 KDA（`[B, T_q, Hv, 128]`）均直接消费 `FP32` 逐 token 自然对数衰减 `decay_g_ptr`。在 `HcuLaRecurrentParams` 中若置位 `FUSE_RAW_GATE`，`fusion.a_log_ptr` 必须非空。

#### 递推推理（`HcuLaRecurrentParams`）与融合 GDN 扩展算子

- **零工作区、零 LDS 递推推理（`hcu_la_recurrent_run`）**：
  - `q_ptr, k_ptr: BF16 [B, T_q, Hq, 128]`（支持偶数跨步 `>= Hq * 128`）；`v_ptr: BF16 [B, T_q, Hv, 128]`（支持偶数跨步 `>= Hv * 128`）；`o_ptr: BF16 [B, T_q, Hv, 128]`。
  - **投机解码 `TARGET_VERIFY`（`T_q in 2..16`，全部 5 类变体）**：`d_parent_token_idx == NULL` 执行线性 MTP 草稿链；`d_parent_token_idx != NULL`（`int32_t[B, T_q]`）执行 EAGLE 草稿树并行验证（要求 `intermediate_states_out_ptr != NULL`）。`commit_final_to_pool = 0` 在验证期间不污染主状态池。
- **4 合 1 融合 GDN / KDA `SuperDecode`（`hcu_la_super_decode_run`）**：
  - 单次核函数发射（`0 B` 调用方工作区，原生支持 HIP Graph）融合：（1）零拷贝跨步读取 `in_proj` 输出切片 `q, k, v, z, a, b`；（2）对 `conv_dim = 2*Hq*128 + Hv*128` 原地执行 `causal_conv1d_update`（$W \in \{2, 3, 4\}$ 与可选 SiLU）；（3）V-first（`[num_slots, Hv, V=128, K=128]`）分页 GDN 状态原地更新（FP32/BF16、Q/K L2Norm 与融合门控）；（4）寄存器内逐头 `RMSNormGated`。
- **融合逐头 `RMSNormGated`（`hcu_la_rmsnorm_gated_bf16` 与 `hcu_la_rmsnorm_gated_quant_fp8`）**：
  - `head_dim == 128`、`0 B` LDS，支持 16B 对齐跨步行视图（`stride % 8 == 0`）及共享 `[128]` / 逐头 `[num_heads, 128]` BF16/FP32 权重。
  - `hcu_la_rmsnorm_gated_quant_fp8` 单遍完成逐头 `RMSNormGated` 与整行 `[num_heads * 128]` 逐 token 动态 FP8 量化，支持 `float8_e4m3fn`（`fp8_is_fnuz == 0`，默认 `fp8_max = 448.0f`）与 `float8_e4m3fnuz`（`fp8_is_fnuz != 0`，默认 `fp8_max = 240.0f`），输出 `q_out_ptr [num_rows, num_heads * 128]` 与 `FP32 scale_out_ptr [num_rows]`。

---

### 3.4 统一 C11 函数接口

```c
/* 前向（训练 FWD、SGLang 分页 EXTEND 与零拷贝跨步 GDN Prefill） */
void        hcu_la_fwd_params_init(HcuLaFwdParams* params);
HcuLaStatus hcu_la_fwd_validate(const HcuLaFwdParams* params);
size_t      hcu_la_fwd_workspace_bytes(const HcuLaFwdParams* params);
size_t      hcu_la_fwd_cp_cache_bytes(const HcuLaFwdParams* params);
HcuLaStatus hcu_la_fwd_bind_workspace(HcuLaFwdParams* params, void* workspace, size_t workspace_bytes);
HcuLaStatus hcu_la_fwd_run(const HcuLaFwdParams* params, hipStream_t stream);
HcuLaStatus hcu_la_fwd_strided_run(
                const HcuLaFwdParams* params,
                int64_t q_row_stride_elems,
                int64_t k_row_stride_elems,
                int64_t v_row_stride_elems,
                hipStream_t stream);

/* 反向（训练 VJP） */
void        hcu_la_bwd_params_init(HcuLaBwdParams* params);
HcuLaStatus hcu_la_bwd_validate(const HcuLaBwdParams* params);
size_t      hcu_la_bwd_workspace_bytes(const HcuLaBwdParams* params);
HcuLaStatus hcu_la_bwd_bind_workspace(HcuLaBwdParams* params, void* workspace, size_t workspace_bytes);
HcuLaStatus hcu_la_bwd_run(const HcuLaBwdParams* params, hipStream_t stream);

/* 递推推理（0 B 工作区、0 B LDS：DECODE 与 TARGET_VERIFY） */
void        hcu_la_recurrent_params_init(HcuLaRecurrentParams* params);
HcuLaStatus hcu_la_recurrent_validate(const HcuLaRecurrentParams* params);
HcuLaStatus hcu_la_recurrent_run(const HcuLaRecurrentParams* params, hipStream_t stream);

/* 4 合 1 融合 GDN SuperDecode（T = 1，0 B 调用方工作区） */
void        hcu_la_super_decode_params_init(HcuLaSuperDecodeParams* params);
HcuLaStatus hcu_la_super_decode_validate(const HcuLaSuperDecodeParams* params);
HcuLaStatus hcu_la_super_decode_run(const HcuLaSuperDecodeParams* params, hipStream_t stream);

/* 独立融合逐头 RMSNormGated（BF16 与逐 Token 动态 FP8）及 Q/K L2Norm */
HcuLaStatus hcu_la_rmsnorm_gated_bf16(
                const void* x_ptr, const void* z_ptr, const void* w_ptr, void* y_ptr,
                int64_t num_rows, int num_heads, int head_dim,
                int w_is_fp32, int w_per_head_shared, int norm_before_gate, float eps,
                int64_t x_row_stride_elems, int64_t z_row_stride_elems, int64_t y_row_stride_elems,
                hipStream_t stream);
HcuLaStatus hcu_la_rmsnorm_gated_quant_fp8(
                const void* x_ptr, const void* z_ptr, const void* w_ptr,
                void* q_out_ptr, float* scale_out_ptr,
                int64_t num_rows, int num_heads, int head_dim,
                int w_is_fp32, int w_per_head_shared, int norm_before_gate, int fp8_is_fnuz,
                float eps, float fp8_max, float min_scale,
                int64_t x_row_stride_elems, int64_t z_row_stride_elems, int64_t q_row_stride_elems,
                hipStream_t stream);
HcuLaStatus hcu_la_qk_l2norm_fwd(
                const void* q_ptr, const void* k_ptr, void* q_norm_ptr, void* k_norm_ptr,
                float* q_rstd_ptr, float* k_rstd_ptr,
                int64_t num_rows, int num_query_heads, float eps, hipStream_t stream);
HcuLaStatus hcu_la_qk_l2norm_bwd(
                const void* q_norm_ptr, const void* k_norm_ptr,
                const float* q_rstd_ptr, const float* k_rstd_ptr,
                const void* dq_norm_ptr, const void* dk_norm_ptr,
                void* dq_ptr, void* dk_ptr,
                int64_t num_rows, int num_query_heads, hipStream_t stream);

/* 变长分块偏移计算、缓存释放与状态字符串辅助函数 */
int         hcu_la_prepare_varlen_chunk_offsets(
                const int64_t* host_cu_seqlens, int num_sequences, int num_tokens,
                int chunk_size, int64_t* host_chunk_offsets_out, int* total_chunks_out);
void        hcu_la_release_caches(void);
const char* hcu_la_status_string(int status);
const char* hcu_la_variant_string(int variant);
```

---

### 3.5 C/C++ 调用示例

#### 示例 A：KDA `I3` 零跨层保存因子前向 + 反向训练

```cpp
#include "hcu_la_c_api.h"
#include <cassert>

void launch_kda_train_step(
    const void* d_q, const void* d_k, const void* d_v,
    const float* d_g_nat, const void* d_beta_bf16, const void* d_dout,
    void* d_o, float* d_dq, float* d_dk, void* d_dv, float* d_dg, float* d_dbeta,
    void* (*arena_alloc)(size_t), int B, int T_seq, int Hq, int Hv, hipStream_t stream)
{
    HcuLaFwdParams fwd;
    hcu_la_fwd_params_init(&fwd);
    fwd.variant   = HCU_LA_VARIANT_KDA;
    fwd.ckpt_mode = HCU_LA_CKPT_NONE_RECOMPUTE;
    fwd.flags     = HCU_LA_FLAG_USE_QK_L2NORM | HCU_LA_FLAG_FUSE_RAW_GATE;
    fwd.topo.batch_size      = B;
    fwd.topo.num_sequences   = B;
    fwd.topo.num_tokens      = B * T_seq;
    fwd.topo.num_query_heads = Hq;
    fwd.topo.num_value_heads = Hv;

    fwd.q_ptr = d_q; fwd.k_ptr = d_k; fwd.v_ptr = d_v;
    fwd.decay_g_ptr = d_g_nat;
    fwd.beta_ptr    = d_beta_bf16;
    fwd.o_ptr       = d_o;

    const size_t fwd_ws_bytes = hcu_la_fwd_workspace_bytes(&fwd);
    void* d_fwd_ws = fwd_ws_bytes > 0 ? arena_alloc(fwd_ws_bytes) : nullptr;
    assert(hcu_la_fwd_bind_workspace(&fwd, d_fwd_ws, fwd_ws_bytes) == HCU_LA_STATUS_SUCCESS);
    assert(hcu_la_fwd_run(&fwd, stream) == HCU_LA_STATUS_SUCCESS);

    HcuLaBwdParams bwd;
    hcu_la_bwd_params_init(&bwd);
    bwd.variant      = HCU_LA_VARIANT_KDA;
    bwd.ckpt_mode    = HCU_LA_CKPT_NONE_RECOMPUTE;
    bwd.flags        = fwd.flags;
    bwd.topo         = fwd.topo;
    bwd.dqkv_is_fp32 = 1;

    bwd.q_ptr = d_q; bwd.k_ptr = d_k; bwd.v_ptr = d_v;
    bwd.decay_g_ptr = d_g_nat;
    bwd.beta_ptr    = d_beta_bf16;
    bwd.dout_ptr    = d_dout;
    bwd.dq_ptr = d_dq; bwd.dk_ptr = d_dk; bwd.dv_ptr = d_dv;
    bwd.dg_ptr = d_dg; bwd.dbeta_ptr = d_dbeta;

    const size_t bwd_ws_bytes = hcu_la_bwd_workspace_bytes(&bwd);
    void* d_bwd_ws = arena_alloc(bwd_ws_bytes);
    assert(hcu_la_bwd_bind_workspace(&bwd, d_bwd_ws, bwd_ws_bytes) == HCU_LA_STATUS_SUCCESS);
    assert(hcu_la_bwd_run(&bwd, stream) == HCU_LA_STATUS_SUCCESS);
}
```

#### 示例 B：SGLang 零工作区 EAGLE 树投机校验 `TARGET_VERIFY`（`KDA`）与 4 合 1 `SuperDecode`（`GDN`）

```cpp
#include "hcu_la_c_api.h"
#include <cassert>

void launch_kda_eagle_verify(
    const void* d_q, const void* d_k, const void* d_v,
    const float* d_g_nat, const void* d_beta_bf16,
    const void* d_mamba_pool_bf16, const int32_t* d_cache_indices,
    const int32_t* d_parent_token_idx,
    void* d_o, void* d_intermediate_states_bf16,
    int B, int T_q, int Hq, int Hv, int64_t num_pool_slots, hipStream_t stream)
{
    HcuLaRecurrentParams rec;
    hcu_la_recurrent_params_init(&rec);
    rec.variant = HCU_LA_VARIANT_KDA;
    rec.flags   = HCU_LA_FLAG_PAGED_INIT_STATE |
                  HCU_LA_FLAG_INIT_STATE_BF16 |
                  HCU_LA_FLAG_INTERMEDIATE_STATE_BF16 |
                  HCU_LA_FLAG_USE_QK_L2NORM;
    rec.batch_size            = B;
    rec.query_tokens_per_seq  = T_q;
    rec.num_query_heads       = Hq;
    rec.num_value_heads       = Hv;
    rec.commit_final_to_pool  = 0;
    rec.num_state_slots       = num_pool_slots;

    rec.d_cache_indices             = d_cache_indices;
    rec.d_parent_token_idx          = d_parent_token_idx;
    rec.q_ptr = d_q; rec.k_ptr = d_k; rec.v_ptr = d_v;
    rec.decay_g_ptr                 = d_g_nat;
    rec.beta_ptr                    = d_beta_bf16;
    rec.state_in_ptr                = d_mamba_pool_bf16;
    rec.o_ptr                       = d_o;
    rec.intermediate_states_out_ptr = d_intermediate_states_bf16;

    assert(hcu_la_recurrent_run(&rec, stream) == HCU_LA_STATUS_SUCCESS);
}

void launch_gdn_super_decode(
    const uint16_t* d_qkvzba, const float* d_a_log, const void* d_dt_bias_bf16,
    void* d_conv_state_bf16, const void* d_conv_w_bf16, const void* d_conv_b_bf16,
    void* d_ssm_pool_vfirst_bf16, const void* d_norm_w_shared_bf16,
    const int32_t* d_cache_indices, void* d_out_bf16,
    int B, int Hq, int Hv, int num_slots, hipStream_t stream)
{
    const int q_dim = Hq * 128;
    const int v_dim = Hv * 128;
    const int conv_dim = 2 * q_dim + v_dim;
    const int row_stride = conv_dim + v_dim + 2 * Hv;

    HcuLaSuperDecodeParams sup;
    hcu_la_super_decode_params_init(&sup);
    sup.batch_size      = B;
    sup.num_query_heads = Hq;
    sup.num_value_heads = Hv;
    sup.num_state_slots = num_slots;
    sup.conv_width      = 4;

    sup.q_ptr = d_qkvzba;
    sup.k_ptr = d_qkvzba + q_dim;
    sup.v_ptr = d_qkvzba + 2 * q_dim;
    sup.z_ptr = d_qkvzba + conv_dim;
    sup.b_ptr = d_qkvzba + conv_dim + v_dim;
    sup.a_ptr = d_qkvzba + conv_dim + v_dim + Hv;
    sup.a_log_ptr         = d_a_log;
    sup.dt_bias_ptr       = d_dt_bias_bf16;
    sup.conv_state_ptr    = d_conv_state_bf16;
    sup.conv_weight_ptr   = d_conv_w_bf16;
    sup.conv_bias_ptr     = d_conv_b_bf16;
    sup.ssm_state_ptr     = d_ssm_pool_vfirst_bf16;
    sup.norm_weight_ptr   = d_norm_w_shared_bf16;
    sup.cache_indices_ptr = d_cache_indices;
    sup.out_ptr           = d_out_bf16;

    sup.q_row_stride_elems = row_stride;
    sup.k_row_stride_elems = row_stride;
    sup.v_row_stride_elems = row_stride;
    sup.z_row_stride_elems = row_stride;
    sup.b_row_stride_elems = row_stride;
    sup.a_row_stride_elems = row_stride;
    sup.out_row_stride_elems         = v_dim;
    sup.conv_state_slot_stride_elems = static_cast<int64_t>(conv_dim) * 3;
    sup.conv_state_dim_stride_elems  = 3;
    sup.conv_state_tok_stride_elems  = 1;
    sup.conv_w_dim_stride_elems      = 4;
    sup.conv_w_tok_stride_elems      = 1;
    sup.ssm_slot_stride_elems        = static_cast<int64_t>(Hv) * 128 * 128;

    assert(hcu_la_super_decode_run(&sup, stream) == HCU_LA_STATUS_SUCCESS);
}
```

---

## 4. 第 2 层：统一 Python 接口包（`hcu_linear_attn`）

`python/hcu_linear_attn/` 通过 `ctypes` 直接调用 `libhcu_linear_attn.so`，并在安装有 PyTorch 时自动注册原生 `torch.library.custom_op`、`FakeTensor`（支持 `torch.compile`）与 Autograd 反向传播；在未安装 PyTorch 的纯 CPU 环境中同样可直接导入以执行 C11 ABI 结构体与契约测试。

### 4.1 动态库加载、打包辅助与 ABI 校验接口

- `load_library(lib_path=None) -> HcuLaLibrary`：解析路径、加载并缓存 `libhcu_linear_attn.so`，自动执行全部 6 个 C11 结构体的运行时 `struct_size`、`HCU_LA_ABI_VERSION == 1` 与字段偏移校验，并通过 `atexit` 注册 `release_caches`。
- `get_library(lib_path=None) -> HcuLaLibrary`：返回当前激活的库句柄（支持 `set_library` 注入桩库）。
- `set_library(lib) -> Optional[Any]` / `clear_library_cache() -> None`：覆盖或清空动态库缓存。
- `discover_library_path(lib_path=None) -> str` / `get_library_path(lib_path=None) -> Path`：解析 `.so` 路径而不加载。
- `get_include_dir() -> Path`：返回包含 `hcu_la_c_api.h` 的头文件目录（Wheel 内置 `hcu_linear_attn/include/` 或源码树 `include/`）。
- `get_build_info() -> Optional[str]`：读取 Wheel 内置 `BUILD_INFO.txt` 构建元信息（源码直跑时返回 `None`）。
- `release_caches() -> None`：显式释放内部复用的缓存（如销毁设备上下文前）。
- `assert_abi_layout() -> None`：校验 64 位 `LP64` 运行环境以及 6 个 C11 结构体的精确字节大小（`112, 80, 344, 424, 288, 280`）与关键字段偏移。
- `resolve_variant(variant) -> HcuLaVariant`：支持枚举、整数或字符串别名（`"gdn"`、`"gated_delta_net"`、`"gated_delta_rule"`、`"kda"`、`"kimi_delta_attention"`、`"mamba2"`、`"ssd"`、`"gdp"`、`"gdn2"`）。
- `resolve_ckpt_mode(mode) -> HcuLaCkptMode`：支持枚举、整数或字符串别名（`"none"` / `"none_recompute"` / `"recompute"` / `"i3"`、`"factors"` / `"factors_only"` / `"i0"`、`"full"` / `"full_with_h"`）。
- `current_hip_stream(device=None) -> int`：零同步提取当前 PyTorch 设备的底层 `hipStream_t` 指针（CPU 返回 `0`）。
- `HcuLaError(RuntimeError)`：C11 接口返回非 `0` 状态时抛出的异常，包含 `.status: int` 与 `.status_name: str`。

---

### 4.2 FLA 兼容训练与融合递推接口

`chunk_gated_delta_rule` 与 `chunk_kda` 默认均采用 `checkpoint_mode=HcuLaCkptMode.NONE_RECOMPUTE`（`I3`，`0 B` 跨层保存因子缓冲），完整支持对 `q, k, v, g, beta, initial_state`（以及 `output_final_state=True` 时的末态梯度 `dht`）求导。在 GDN 无梯度推理场景（`B == 1`）下，从 `mixed_qkv` 切出的 16B 对齐跨步 `[1, T, H, 128]` 视图将自动零拷贝路由至 `hcu_la_fwd_strided_run`。

#### `hcu_linear_attn.chunk_gated_delta_rule` 与 `fused_recurrent_gated_delta_rule`（`GDN`）

```python
def chunk_gated_delta_rule(
    q: Tensor,                              # [B, T, Hq, 128] 或变长 3D [T, Hq, 128]（BF16）
    k: Tensor,                              # [B, T, Hq, 128] 或变长 3D [T, Hq, 128]（BF16）
    v: Tensor,                              # [B, T, Hv, 128] 或变长 3D [T, Hv, 128]（BF16，Hv % Hq == 0）
    g: Tensor,                              # [B, T, Hv] 或变长 2D [T, Hv]（FP32 自然对数衰减）
    beta: Tensor,                           # [B, T, Hv] 或变长 2D [T, Hv]（FP32 更新率）
    scale: Optional[float] = None,          # None -> 1 / sqrt(128)；显式 0.0 -> 字面量 0.0
    initial_state: Optional[Tensor] = None, # [S, Hv, 128, 128] FP32（无梯度推理时亦支持 BF16）
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[Tensor] = None,    # 变长打包累积长度 int64 [S + 1]
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    checkpoint_mode: Union[int, str, HcuLaCkptMode] = HcuLaCkptMode.NONE_RECOMPUTE,
    state_v_first: bool = False,            # False: [S, Hv, K, V]；True: [S, Hv, V, K]
    auto_cp: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    chunk_offsets: Optional[Tensor] = None,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]: ...

def fused_recurrent_gated_delta_rule(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = True,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    cu_seqlens: Optional[Tensor] = None,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    num_xcds: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]: ...
# 稠密 T == 1 无梯度推理直接路由至 0 工作区 hcu_linear_attn::recurrent；
# 训练求导、变长或 T > 1 时自动无缝转发至 chunk_gated_delta_rule。
```

#### `hcu_linear_attn.chunk_kda` 与 `fused_recurrent_kda`（`KDA`）

```python
def chunk_kda(
    q: Tensor,                              # [B, T, Hq, 128] 或变长 3D [T, Hq, 128]（BF16）
    k: Tensor,                              # [B, T, Hq, 128] 或变长 3D [T, Hq, 128]（BF16）
    v: Tensor,                              # [B, T, Hv, 128] 或变长 3D [T, Hv, 128]（BF16，Hv % Hq == 0）
    g: Tensor,                              # [B, T, Hv, 128] 或变长 3D [T, Hv, 128]（FP32 逐通道衰减）
    beta: Tensor,                           # [B, T, Hv] 或变长 2D [T, Hv]（BF16 或 FP32）
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None, # [S, Hv, 128, 128] FP32 或 BF16
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[Tensor] = None,
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    safe_gate: bool = False,
    g_is_cumsum_log2: bool = False,         # False（默认）：g 为逐 token 自然对数 g <= 0；True：块内 log2 前缀和
    checkpoint_mode: Union[int, str, HcuLaCkptMode] = HcuLaCkptMode.NONE_RECOMPUTE,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    chunk_offsets: Optional[Tensor] = None,
    num_xcds: int = 0,
    execution_cu_limit: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]: ...

def fused_recurrent_kda(
    q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = True,
    inplace_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    use_qk_l2norm: Optional[bool] = None,
    l2norm_eps: float = 1e-6,
    safe_gate: bool = False,
    cu_seqlens: Optional[Tensor] = None,
    state_v_first: bool = False,
    host_cu_seqlens: Optional[Sequence[int]] = None,
    num_xcds: int = 0,
) -> Tuple[Tensor, Optional[Tensor]]: ...
# 稠密 1 <= T <= 16 无梯度推理直接路由至 0 工作区 hcu_linear_attn::recurrent；
# 训练求导、变长或 T > 16 时自动无缝转发至 chunk_kda。
```

> **关于 `chunk_mamba2`、`chunk_gdp`、`chunk_gdn2`、`fused_recurrent_gdn2` 的说明**：全部 5 类线性注意力变体（`GDN`、`KDA`、`Mamba-2`、`GDP`、`GDN-2`）均已在 `gfx936`/`gfx938` 上完整支持 PyTorch Autograd、`FakeTensor` / `torch.compile` 与 SGLang `EXTEND` / `DECODE` / `TARGET_VERIFY` 推理（`hcu_la_super_decode_run` 支持 `GDN` 与 `KDA`）。

#### PyTorch Autograd 训练示例

```python
import torch
from hcu_linear_attn import chunk_gated_delta_rule, chunk_kda

device = "cuda"
B, T, Hq, Hv, D = 2, 1024, 8, 16, 128

q = torch.randn(B, T, Hq, D, device=device, dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(B, T, Hq, D, device=device, dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(B, T, Hv, D, device=device, dtype=torch.bfloat16, requires_grad=True)
g_kda = (-torch.rand(B, T, Hv, D, device=device, dtype=torch.float32)).requires_grad_(True)
beta = torch.sigmoid(torch.randn(B, T, Hv, device=device, dtype=torch.bfloat16)).requires_grad_(True)

o, ht = chunk_kda(
    q, k, v, g_kda, beta,
    use_qk_l2norm_in_kernel=True,
    output_final_state=True,
    checkpoint_mode="i3",
)
loss = o.float().square().mean() + ht.square().mean()
loss.backward()
```

---

### 4.3 SGLang 推理接口（`MambaPool` 与 `HybridLinearAttnAdapter`）

#### `MambaPool` 分页状态池封装

```python
@dataclass
class MambaPool:
    ssm_states: Tensor          # [num_slots, Hv, K, V] 或 [num_slots, Hv, V, K]，支持 float32 / bfloat16
    state_v_first: bool = False

    @classmethod
    def allocate(
        cls,
        num_slots: int,
        num_value_heads: int,
        head_dim_k: int = 128,
        head_dim_v: int = 128,
        *,
        dtype: torch.dtype = torch.float32,
        state_v_first: bool = False,
        slot_stride_elems: Optional[int] = None, # 可选偶数槽位步幅（>= Hv * 16384）
        device: Optional[Union[str, torch.device]] = None,
        zero_init: bool = True,
    ) -> "MambaPool": ...
```

#### `HybridLinearAttnAdapter` 与函数式快捷入口（`extend`、`decode`、`target_verify`、`super_decode`）

```python
adapter = HybridLinearAttnAdapter(
    variant="kda",              # "gdn" / HcuLaVariant.GDN 或 "kda" / HcuLaVariant.KDA
    state_v_first=False,
    use_qk_l2norm=True,
    l2norm_eps=1e-6,
    scale=None,
    allow_neg_eigval=False,
    safe_gate=False,
    fuse_beta_sigmoid=False,
    lower_bound=0.0,
    softplus_beta=1.0,
    softplus_threshold=20.0,
    num_xcds=0,
    execution_cu_limit=0,
)
```

1. **`adapter.extend(...) -> Tensor`（Prefill / 混合前缀缓存 Chunked Prefill）**：
   - 接受紧凑 3D `q, k: [T, Hq, 128]`、`v: [T, Hv, 128]`（或 4D `[1, T, ...]`，GDN 下支持直接传入 16B 对齐跨步 `mixed_qkv` 切片零拷贝执行），输出同维度 BF16 `o`，并按 `cache_indices`（`-1` 跳过池读写）**原地更新** `ssm_states`（`MambaPool` 或 4D `Tensor`）。
   - 序列边界支持 `cu_seqlens` 或别名 `query_start_loc`（`int64 [S + 1]`），配合 `host_cu_seqlens` 与 `chunk_offsets` 消除任何 D2H 同步；`has_initial_state`（KDA）支持在核内寄存器直接令未命中缓存槽位 $H_0 = 0$。
2. **`adapter.decode(...) -> Tensor`（`T = 1`，`0 B` 工作区，`0 B` LDS，原生支持 HIP Graph）**：
   - 接受 3D `[B, H, 128]` 或 4D `[B, 1, H, 128]`（含融合 QKV 零拷贝跨步切片），同时支持预计算 `(g, beta)` 与融合门控 `(a=..., b=..., A_log=..., dt_bias=...)`。
3. **`adapter.target_verify(...) -> Tensor`（`T_q in 1..16`，`0 B` 工作区，`0 B` LDS，`KDA`）**：
   - 接受 4D `[B, T_q, H, 128]` 或展平 3D `[B * T_q, H, 128]`（配合 `query_tokens_per_seq=T_q` / `cache_steps=T_q`），支持线性 MTP 链与 EAGLE 草稿树（`parent_token_idx` / `retrieve_parent_token`、`intermediate_states_out` / `intermediate_states_buffer`、默认 `commit_final_to_pool=False`）。
4. **`adapter.super_decode(...)` / `hcu_linear_attn.super_decode(...) -> Tensor`（`T = 1`，4 合 1 融合 V-first GDN 解码）**：
   - `ssm_states` 支持传入 V-first `MambaPool(..., state_v_first=True)` 或 4D `Tensor` `[num_slots, Hv, V=128, K=128]`（BF16/FP32），`conv_state` 支持 `[num_slots, conv_dim, W-1]` 或 `[num_slots, W-1, conv_dim]`，并支持 4 种零拷贝输入视图：`qkvzba`（`[q|k|v|z|b|a]`）、`mixed_qkvz` + `mixed_ba`、`mixed_qkv` + `z,a,b` 或独立 `q,k,v,z,a,b`。返回 `BF16 [B, Hv, 128]`。

顶层函数 `hcu_linear_attn.extend`、`hcu_linear_attn.decode`、`hcu_linear_attn.target_verify` 与 `hcu_linear_attn.super_decode` 提供一致的函数式快捷入口。

#### SGLang + HIP Graph 捕获示例

```python
import torch
from hcu_linear_attn import HybridLinearAttnAdapter, MambaPool

device = "cuda"
Hq, Hv, D = 8, 16, 128
pool = MambaPool.allocate(num_slots=64, num_value_heads=Hv, dtype=torch.bfloat16, state_v_first=True, device=device)
kda = HybridLinearAttnAdapter("kda", state_v_first=True, use_qk_l2norm=True)

cu_seqlens = torch.tensor([0, 64, 160], dtype=torch.int64, device=device)
slots_ext  = torch.tensor([3, 9], dtype=torch.int32, device=device)
has_init   = torch.tensor([0, 1], dtype=torch.uint8, device=device)
q_ext = torch.randn(160, Hq, D, device=device, dtype=torch.bfloat16)
k_ext = torch.randn(160, Hq, D, device=device, dtype=torch.bfloat16)
v_ext = torch.randn(160, Hv, D, device=device, dtype=torch.bfloat16)
g_ext = -torch.rand(160, Hv, D, device=device, dtype=torch.float32)
b_ext = torch.sigmoid(torch.randn(160, Hv, device=device, dtype=torch.bfloat16))

o_ext = kda.extend(
    q_ext, k_ext, v_ext, g_ext, b_ext,
    ssm_states=pool, cache_indices=slots_ext,
    query_start_loc=cu_seqlens, host_cu_seqlens=[0, 64, 160],
    has_initial_state=has_init,
)

B = 4
q_dec = torch.randn(B, Hq, D, device=device, dtype=torch.bfloat16)
k_dec = torch.randn(B, Hq, D, device=device, dtype=torch.bfloat16)
v_dec = torch.randn(B, Hv, D, device=device, dtype=torch.bfloat16)
g_dec = -torch.rand(B, Hv, D, device=device, dtype=torch.float32)
b_dec = torch.sigmoid(torch.randn(B, Hv, device=device, dtype=torch.bfloat16))
slots_dec = torch.tensor([3, 9, -1, -1], dtype=torch.int32, device=device)

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    o_dec = kda.decode(q_dec, k_dec, v_dec, g_dec, b_dec, ssm_states=pool, cache_indices=slots_dec)
graph.replay()
```

---

### 4.4 独立融合归一化量化算子与底层 `torch.library.custom_op`

#### 独立融合归一化与 FP8 量化接口

- `hcu_linear_attn.rmsnorm_gated(x, weight, z=None, *, eps=1e-6, norm_before_gate=True, out=None, stream=None) -> Tensor`：对 `BF16 [..., Hv, 128]` 执行融合逐头 `RMSNormGated`（支持共享 `[128]` 或逐头 `[Hv, 128]` BF16/FP32 `weight`）。
- `hcu_linear_attn.rmsnorm_gated_quant_fp8(x, weight, z=None, *, eps=1e-6, norm_before_gate=True, fp8_dtype=None, fp8_max=None, min_scale=1e-12, out=None, scale_out=None, stream=None) -> Tuple[Tensor, Tensor]`：融合逐头 `RMSNormGated` + 逐 token 动态 FP8 量化（`torch.float8_e4m3fn` 或 `torch.float8_e4m3fnuz`），返回 `(q_out [M, Hv * 128], scale_out [M, 1] FP32)`。
- `hcu_linear_attn.qk_l2norm_fwd(q, k, *, eps=1e-6, output_rstd=False, stream=None)` 与 `hcu_linear_attn.qk_l2norm_bwd(q_norm, k_norm, q_rstd, k_rstd, dq_norm, dk_norm, *, stream=None)`：`BF16 [..., Hq, 128]` 上的独立 FP32 Q/K L2 归一化前向与反向 VJP。

#### 底层 `torch.library.custom_op` 自定义算子

| Custom Op 名称 | Python 导出名 | 原地修改参数 `mutates_args` | 返回值结构 |
| --- | --- | --- | --- |
| `hcu_linear_attn::fwd` | `fwd_op` | `()`（纯函数式，已绑定 Autograd） | `(o, final_state, saved_factor0, saved_factor1, saved_h, cp_h0)`（未启用的可选输出为 0 元素张量） |
| `hcu_linear_attn::bwd` | `bwd_op` | `()` | `(dq, dk, dv, dg, dbeta, dw, dz, dd_skip, dh0)` |
| `hcu_linear_attn::recurrent` | `recurrent_op` | `("state_in", "state_out", "intermediate_states_out")` | `o: BF16 [B, T_q, Hv, V]`（`0 B` 工作区，HIP Graph 安全） |
| `hcu_linear_attn::extend_inplace` | `extend_inplace_op` | `("ssm_states",)` | `o: BF16 [B, T_seq, Hv, V]` |

辅助函数：`hcu_linear_attn.derive_total_chunks(variant, batch_size, num_tokens, num_sequences, householder_steps, is_varlen, total_chunks=0, host_cu_seqlens=None) -> int`。

---

## 5. 内存对齐、别名检查、零额外显存与 HIP Graph 约束

1. **指针与步幅对齐要求**：
   - 标准 PyTorch 张量与 `hipMalloc` 分配（默认 `>= 256 B` 对齐）自动满足全部对齐条件。
   - 使用自定义显存池切片时需保证：
     - `hcu_la_fwd_strided_run` 与跨步 `hcu_la_rmsnorm_gated_*` 的基地址 `16 B` 对齐，且行步幅为 `8` 个 BF16 元素（`16 B`）的整数倍；
     - `HcuLaRecurrentParams` 的 `{q,k,v}_row_stride_elems` 与 `state_slot_stride_elems` 为偶数元素步幅（FP32 状态池基地址 `8 B` 对齐，BF16 状态池 `4 B` 对齐）；
     - GDN 的 `saved_factor0_ptr` / `saved_h_ptr` 基地址 `64 B` 对齐、`saved_factor1_ptr` `8 B` 对齐，以启用 fast32 零拷贝复用；
     - 传入 `*_bind_workspace` 的工作区基地址建议 `256 B` 对齐（内部所有子缓冲区均按 `256 B` 向上对齐切分）。
2. **内存不重叠与原地状态更新规则**：
   - 只读输入之间允许任意别名（例如 `q_ptr == k_ptr`）。
   - 所有可写缓冲区（`o_ptr`、`out_ptr`、`final_state_ptr`、`state_out_ptr`、`intermediate_states_out_ptr`、`saved_*`、`cp_h0_ptr`、全部反向梯度指针与 `workspace_ptr`）与任何输入或其他输出之间**必须在字节区间上严格不重叠**，**唯一合法例外**为：
     - 状态精确原地更新（`FWD` 中 `initial_state_ptr == final_state_ptr`、`Recurrent` 中 `state_in_ptr == state_out_ptr`，或 `SuperDecode` 中原地更新 `conv_state_ptr` / `ssm_state_ptr`），此时要求首末状态元素类型完全一致（`INIT_STATE_BF16 == FINAL_STATE_BF16`），且同一 Batch 内的有效序列映射到**互不相同**的非负 `cache_indices` 槽位。
   - 任何部分区间重叠或 64 位地址加法回绕均会被 `hcu_la_*_validate` 确定性拦截并返回 `HCU_LA_STATUS_INVALID_VALUE`。
3. **零隐式分配与 HIP Graph 捕获约定**：
   - `hcu_la_{fwd,fwd_strided,bwd,recurrent,super_decode}_run`、`hcu_la_rmsnorm_gated_*` 及 `hcu_la_qk_l2norm_*` 内部**零隐式 `hipMalloc` / `hipFree`、零流同步**。
   - 在 `torch.cuda.CUDAGraph` / `hipStreamBeginCapture` 捕获区内执行变长（varlen）算子时，请预先传入 `chunk_offsets` 与 `host_cu_seqlens`（或 `total_chunks`），避免 Python 包装层为推导分块数触发 `cu_seqlens` 的 D2H 拷贝。
