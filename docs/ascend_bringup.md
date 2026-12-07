# 在昇腾上跑一次：租卡、验证、上机清单

这份文档写给"论文已经写完，想用真机验一下"的场景。目标不是跑通 DeepSeek-V3
（671 B 参数，单卡装不下，也用不着），而是把 `ascend_c/` 的三个内核编译通过，
再用一个 GEMM microbenchmark 对照论文 §IV-D 那个 12.4×。

作者本人没有租过卡，下面每一条都标了"为什么"和"怎么确认"，而不是"照做"。

## 0. 要租什么

| 项 | 需要 | 原因 |
|---|---|---|
| 卡型 | **Ascend 910B / 910B2 / 910B2C**（Atlas A2） | 内核按 `dav-c220` 写；310P 是推理卡，架构名不同，编译不过 |
| 卡数 | 1 | 单 step 单卡；MoE 那部分要 EP=8 才有意义，单卡只能验 MLA |
| CANN | ≥ 7.0，越新越好 | 需要 `bisheng`（或 `ccec`）编译器与 `ASCEND_HOME` |
| 权限 | root 或容器内可 sudo | 要装 Python 依赖、写 `LD_LIBRARY_PATH` |
| 访问 | SSH 或 Jupyter 终端 | 全程命令行 |

显存 64 GB，够放一个 7 B 级别的模型；放不下 V3，也不需要。

## 1. 平台与价格

2026-12-02 抓的官网价（[GPU 价网](https://gpuprice.cn/gpu/ascend-910b) 每 6 小时比对一次）：

| 平台 | 写法 | 单卡按量 | 备注 |
|---|---|---|---|
| 极智算 | 910B 专享 | ¥2.15/h | 最便宜，库存未公开 |
| 模力方舟（Gitee AI） | Ascend 910B2C | ¥4.00/h | 当时有 9 张现货，按量 + 小时后付费 |
| 共绩算力 | 昇腾 910B2 | ¥4.20/h | 库存未公开 |
| 天翼云 | 昇腾 910B | ¥38.45/h | 企业级，含服务，个人别买 |
| 猿界算力 | 910B2 × 8 | 包月 ¥18,000 | 折 ¥3.13/卡时，只在要多卡时合适 |

华为云自己也有（ModelArts 的昇腾集群、ECS 的推理卡），按量比这些贵、以包周期为主，
学生认证有时会给额度；如果学校有昇腾集群，先问实验室，通常免费。

下单前问客服这六句，答案决定能不能跑：

1. 卡是 **910B2 还是 910B4**？→ 决定 `npu-smi` 里的型号和 HBM 带宽（B4 是 1.6 TB/s，论文用的就是这个）。
2. 镜像里 **CANN 是哪个版本**？→ `bisheng --version`；7.0 和 8.0 的 `--cce-aicore-arch` 取值不同。
3. 容器里是 **root 吗**，能不能 `apt` / `pip install`？
4. 有没有**外网**？→ 没有的话 `git clone` 会失败，得先在本地打包再传。
5. 计费到哪一步：**关机还收钱吗**？→ 大多数容器实例是"释放"才停，关机照样计费。
6. 数据是**持久盘还是容器内**？→ 容器销毁即丢。

## 2. 进去以后，15 分钟确认环境

```bash
npu-smi info                      # 卡在不在，型号、显存、驱动版本
cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg | head
source /usr/local/Ascend/ascend-toolkit/set_env.sh
which bisheng ccec; bisheng --version
python3 -c "import torch, torch_npu; print(torch.__version__, torch_npu.npu.is_available())"
```

四条都对上再往下走：`npu-smi` 有卡、CANN 目录存在、`bisheng` 在 PATH 里、
`torch_npu` 能看见设备。任何一条不对，换镜像比修环境快。

## 3. 先跑模型，再跑内核

**模型**（五分钟，确认环境没坏，顺便对照论文的数）：

```bash
git clone https://github.com/Anchmy/dsv3-ascend-decode && cd dsv3-ascend-decode
pip install numpy matplotlib
PYTHONPATH=. python experiments/e7_transfer.py   # 910B 那半张表
```

期望：absorbed 4K ≈ 55.2 ms，int8 ≈ 28.1 ms，latent ≈ 57.7 ms。
**注意这是模型输出，不是实测**；跑它只是确认 Python 环境和论文一致，
真正的新信息在下一步。

**内核**（这才是租卡的理由）：

```bash
cd ascend_c && ./build.sh          # 或按 README 里的 cmake 流程
```

第一次构建大概率报签名错误，这是预期内的：那三个 `.cpp` 从没被 `bisheng` 编译过。
修的顺序建议：先让 `fused_mla_decode` 单独过编译（它最短），再 `mla_scan_absorbed`，
最后才是 MoE。

编译通过以后，用一个小 shape 对数值（M=1、N=128、K=256，bf16），
和 `models/reference.py` 的 fp32 结果比相对误差；然后再跑
`7168×2048` 的 GEMM，M ∈ {1, 16, 64, 256}，两种循环序，
看真机上 `nmk` 相对 `mnk` 是不是真的快 12.4×（论文 §IV-D 的预测）。

## 4. 成本

按 ¥4/h 算：编译调试 2–3 小时，microbench 1 小时，**一次 ¥15 上下**。
留一天余量也就 ¥50–100。真正贵的不是钱，是修编译错误的时间。

## 5. 已知的坑

- 容器实例"关机"通常继续计费，试完记得**释放**，不然一夜几十块。
- 镜像里的 CANN 版本决定架构名；`bisheng --version` 报的版本和 `npu-smi` 的驱动版本
  要匹配，不匹配时编译能过、加载会失败。
- 没有外网时，`git clone` 会静默卡住；先在本地 `git bundle` 再传。
- 数据盘不持久，编译产物和日志及时 `scp` 回来。
- 实名认证要身份证；学生账号有的平台能打折。
