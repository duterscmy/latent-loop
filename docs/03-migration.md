# 换集群说明（2026-12-29）

原集群（Arrhenius）的共享空间不够，后续实验换集群做。目前只完成了 0 步等价性测试（[02-experiment-plan.md](02-experiment-plan.md) 第 2 节），
LatentMAS 复现和 Dory2 都还没开始，没有需要搬的大文件。

## 不在 git 里、要重新准备的

```bash
git clone git@github.com:duterscmy/latent-loop.git && cd latent-loop
git clone https://github.com/Gen-Verse/LatentMAS.git third_party/LatentMAS
git -C third_party/LatentMAS checkout 9a9e4d331eb11430bd9e64754c6b252b06d73031
```

| 要什么 | 来源 | 用途 |
|---|---|---|
| Qwen3-4B | `Qwen/Qwen3-4B` | 第一步，复现 LatentMAS |
| Dory2.0-4B，约 8 GB | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` | 第二、三步 |
| NeMo Automodel | [NVIDIA-NeMo/Automodel](https://github.com/NVIDIA-NeMo/Automodel) | Dory2 的 PyTorch 代码，还没试装 |
| Ouro-1.4B-Thinking，约 2.7 GB | `ByteDance/Ouro-1.4B-Thinking` | 只在重跑等价性测试时需要 |

## 环境

- **Ouro 要单独的环境**：transformers 4.54.1、tokenizers 0.21.4、huggingface_hub 0.34.4。不要和 Dory2、Qwen3 的环境混用。
- `scripts/run_ouro.sbatch` 写死了原集群的账号、分区、conda 环境，还借用了 `../llm-merge-loop/.cache` 里的 transformers，换集群后要改。

## 到新集群后的顺序

1. 检查磁盘空间、文件数限额、GPU 型号和 CPU 架构。
2. 按 02 文档第 3 节改 LatentMAS 的代码，用几道 GSM8K 试跑，再跑完整测试。
3. 装 NeMo Automodel，加载 Dory2，先重做等价性测试，再开始第二步。

重跑 Ouro 等价性测试：

```bash
python experiments/zero_step_equivalence.py --model <Ouro 目录> --dtype float32 --loops 4 --out results/zero_step/ouro-l4-fp32.json
```
