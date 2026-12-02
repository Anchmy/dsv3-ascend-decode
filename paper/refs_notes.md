# refs_notes — 每条参考文献在论文里的落点

配套 `refs.bib`（21 条）。右列写的是"这条被引用的那一句话"，即正文里真正需要它支撑的断言；不是条目简介。

## 1. 模型侧（为什么必须做算子级适配）

| key | 用在哪一句 |
|---|---|
| `deepseek2024v2` | "MLA 把每 token 的 KV 缓存压到 $d_c+d_R^\*$ 维潜向量，并给出 naive 展开与权重吸收两种等价计算形式——后者把 Q/K/V 投影折进 $W^{UK}$，是 Decode 阶段算子形态与 Prefill 完全不同的根源。" |
| `deepseek2024v3` | "V3 在 671B/37B 激活规模上叠加 MLA、无辅助损失的负载均衡 DeepSeekMoE、FP8 混合精度与多 token 预测，因此一次前向同时包含细粒度专家 GEMM、低精度矩阵乘与投机解码三条互不相同的算子族。" |
| `deepseek2025r1` | "R1 沿用 V3 架构且输出长度远大于输入，是现有 Ascend 移植工作报告吞吐时的主 benchmark，其负载形态偏 Decode。" |
| `deepseek2025v32` | "V3.2-Exp 引入 DeepSeek Sparse Attention（lightning indexer 选 top-k + 稀疏注意力），把注意力从稠密 GEMM 改成'索引器打分 + 稀疏 gather'两段式，这直接改变了 Ascend 侧需要新写的算子集合。" |

## 2. 昇腾侧部署事实（厂商口径）

| key | 用在哪一句 |
|---|---|
| `fan2025ascenddeploy` | "华为在 2025 年 5 月的部署最佳实践中给出 A2 与 CloudMatrix384 两套并行方案及其单卡吞吐，并首次公开其 MLA 算子优化（MLAProlog）与量化口径 A8W8C16[厂商自述]。" |
| `huawei2026ascend300ia2` | "官方公开的单芯片口径仅见于 Atlas 300I A2 推理卡规格页：FP16 280 TFLOPS、INT8 560 TOPS、片上 64 GB @1.6 TB/s；BF16 峰值与 L2 容量均未公开。" |
| `ithome2025day0v32` | "V3.2-Exp 发布当日昇腾即宣称 0day 支持，并为 DSA 新增 Lightning Indexer 与 Sparse Flash Attention 两个算子[厂商宣称，经媒体转述，无第三方实测]。" |
| `vllmascend2026quant` | "FP8 权重在 A2/A3 上被启动期直接拒绝（原文：'A2/A3 and Atlas 300I DUO reject such a checkpoint at startup'），故 910B 上的 DeepSeek 部署实际走 W8A8 离线量化 + BF16 计算。" |

## 3. 软件栈（可核查的代码/文档证据）

| key | 用在哪一句 |
|---|---|
| `vllmascend2026repo` | "vLLM-Ascend 以 Ascend C 手写算子为主（`csrc/mla_preprocess`、`csrc/attention`、`csrc/moe`、`csrc/gmm`），同时并存 Triton、TileLang 与 ACLNN 三条执行路径，说明算子覆盖仍靠多后端拼补。" |
| `vllmascend2026dsr1` | "该教程页在 v0.30.0 起被标注停止维护并重定向至 v0.23.0 存档，可用于界定 DeepSeek 系列在 vLLM-Ascend 上的支持窗口。" |
| `mindie2026doc` | "MindIE-LLM 官方文档把 MoE、MLA、MTP、Multi-LoRA 与 W8A8/W8A16/W4A8、INT8 KV cache 列为已支持能力，是华为自研推理栈的能力边界参照。" |
| `mindie2026relnotes` | "MindIE 为 V3.2 Decode 用 Triton 实现的 `rope_forward_triton_siso` 替换 `npu_rotary_mul`、并把 Top-K/Top-P 采样从 PyTorch `softmax+sort` 换成自定义 NPU 算子以降低 TPOT——这条发布说明本身就是'eager 回退曾处于关键路径'的直接证据。" |
| `mindie2026rc1` | "MindIE 直到 2.2.RC1（2025-11-20）才列入 V3.1 推理支持，晚于模型发布三个月，说明 V3.1 的首发载体是 vLLM/SGLang 而非 MindIE。" |
| `cann2026catlass` | "CATLASS 是 CANN 的 C++ 模板库，提供 Block MMAD、Block Scheduler、swizzle/dispatch 策略与 ASWT 自适应滑窗 tiling，并以 zN/nZ 等 layout 标签抽象片上存储格式。" |
| `cann2026catlasssplitk` | "CATLASS 已提供 4 个 K 方向切分模板（`09_splitk`、`22_padding_splitk`、`34_single_core_splitk`、`37_streamk`），因此 Decode GEMM 的 split-K 缺口不在模板层，而在 vLLM-Ascend 的手写算子未走该模板、且部分切分方式仍无库组件。" |
| `cann2026recipes` | "CANN 官方 recipes 仓库为 V3.2-Exp 同时给出 Ascend C、PyPTO 与 TileLang 三套算子实现指南，可作为'同一算子多 DSL 并存'现状的一手证据。" |

## 4. 第三方实测与学术工作

| key | 用在哪一句 |
|---|---|
| `burova2026ascendserving` | "在 8×910B3 上用 vLLM 服务 32B 模型时，端到端一步耗时 120–155 ms 而设备侧执行仅 11–28 ms，说明 Ascend 上的 Decode 瓶颈大量落在主机侧与调度而非算力[实测-第三方]。" |
| `neutron2026sparse` | "910B 上稀疏矩阵乘需要 Cube 与 Vector 引擎协同调度才能相对基线取得 1.26×–7.78× 提升，佐证本文关于向量单元利用率是 MoE/稀疏路径关键约束的判断[实测-第三方]。" |
| `mirage2026npu` | "图级超优化从 CUDA 迁移到 Triton 后端 NPU 时收益不能直接平移，说明面向昇腾的优化必须落到 tiling 与调度这一层，而不能只做图重写。" |
| `tsinghua2025jittor` | "清华计图团队报告在单台 8 卡昇腾服务器上不依赖 PyTorch 完成 R1 推理，并称 DeepSeek-V2 吞吐较 vLLM-Ascend 高 44.0%–90.3%（均值 53%）[第三方宣称，绝对值仅见于图]。" |
| `zhang2025finetp` | "把 O_proj/LM Head/Embedding/稠密 FFN 沿 DP 组切分可省 9.72 GB 显存、TPOT 改善约 2 ms；但 O_proj 因 61 层共 6.67 GB（117 MB/层）而额外两次通信，反而不宜做 TP[实测-贡献者]。" |

## 5. 三处必须在正文里改口的地方（相对 v1 清单）

1. **split-K 不是缺失项。** CATLASS 有 4 个 K 切分模板；痛点应改写为"手写算子未复用模板 + split-K 的归约代价在 Decode 小 batch 下需实测"。
2. **通信收益改口径。** 华为报告原文是"层内并行转换……节点内通信量降低 71%，推理性能提升 10% 以上"（Prefill）；FlashComm 的"25% 通信量 / 10% 性能"是同一节的另一条，别混用。
3. **808 tok/s 属于表格中 MTP 接受率 90% 那一列**（2K+2K）。完整三列是 727 / 765 / 808；1K+2K 三列是 807 / 830 / 876。报告引言里的"723~808"疑为转录误字，引用请用表格值。

## 6. 编译注意

`fan2025ascenddeploy`、`mindie2026doc`、`mindie2026relnotes`、`mindie2026rc1`、`cann2026catlass`、`cann2026catlasssplitk`、`cann2026recipes`、`ithome2025day0v32`、`tsinghua2025jittor`、`zhang2025finetp` 含中文标题，需 XeLaTeX/LuaLaTeX + biber（或 `bibtex8 -W`）；纯 pdflatex + bibtex 会丢字。
