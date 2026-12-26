# Kimi-K3.2-Flash 全量权重 SFT（2 节点 A3）

`run_kimi_k32_flash_sft_2node.sh` 是 Kimi-K3.2-Flash（335.41B，45 层 / 576 路由专家）的
**2 节点全量权重 SFT** 启动脚本，沿用 `examples/sft/` 的惯例（`${VAR:-default}` 变量 +
`$@` 追加 Hydra override）。与 gsm8k/vlm 示例的差异：

- **2 节点**：`torchrun --nnodes=2 --node_rank=$NODE_RANK --nproc_per_node=16 --master_addr=...`，
  必须两台各执行一次；
- **容器内执行**（`docker exec`）：运行时是镜像 `wdd-kimi-k3.2-flash-1223:torch213-20261225`
  （torch 2.13 / CANN 9.3.0），容器名默认 `wdd-Kimi-32-flash-sft`；
- **FSDPTurbo 源码优先**：容器内 `PYTHONPATH` 指向 `$SHARE/FSDPTurbo-k32-feat-kimi-k32-flash`
  （镜像里安装的 `fsdp_turbo` 不参与）；
- **并行网格**：FSDP32 / EP32 × E-FSDP1；优化器 `AdamWSwap`（FP32 master + Adam(m,v) 在主机 RAM）。

## 用法

两台宿主机（如 80.5.25.128 / 80.5.25.130，root），同一脚本分别执行：

```bash
# 128（node 0）
NODE_RANK=0 MASTER_ADDR=80.5.25.128 bash examples/sft/kimi_k32_flash/run_kimi_k32_flash_sft_2node.sh
# 130（node 1）
NODE_RANK=1 MASTER_ADDR=80.5.25.128 bash examples/sft/kimi_k32_flash/run_kimi_k32_flash_sft_2node.sh
```

先跑 2 步验证流程：

```bash
MAX_STEPS=2 bash examples/sft/kimi_k32_flash/run_kimi_k32_flash_sft_2node.sh
```

附加任意 Hydra override（都放最后）：

```bash
bash examples/sft/kimi_k32_flash/run_kimi_k32_flash_sft_2node.sh optim.lr=2e-5 trainer.save_freq=100
```

## 环境变量（默认值见脚本头部）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `C` | `wdd-Kimi-32-flash-sft` | 运行时容器名（两台同名） |
| `NODE_RANK` / `NNODES` | `0` / `2` | 节点序号 / 节点数 |
| `MASTER_ADDR` / `MASTER_PORT` | `80.5.25.128` / `29500` | torchrun rendezvous |
| `NPUS_PER_NODE` | `16` | 每节点卡数 |
| `HOST_IP` / `IFACE` | `$MASTER_ADDR` / `enp48s3u1u1` | 双机互通网卡与 IP |
| `MODEL` | `$SHARE/fullw_shim_2node` | 全量权重 auto_map shim 目录 |
| `DATA` | `$SHARE/datasets/countbenchqa/train.parquet` | SFT 数据 |
| `OUT` / `LOG` | `$SHARE/outputs/fullw-sft-2node-a3` / `$SHARE/_logs/...` | 输出目录 / 日志 |
| `VERL_PKG` / `FSDPTURBO_SRC` | `$SHARE/verl` / `$SHARE/FSDPTurbo-k32-feat-kimi-k32-flash` | 运行时源码位置 |
| `MAX_LEN` / `LR` / `CLIP_GRAD` / `TOTAL_EPOCHS` / `SAVE_FREQ` / `MAX_STEPS` | `2048` / `1e-5` / `1.0` / `1` / `-1` / `-1` | 训练超参 |
| `STOP_AT` | 未设 | 可选；设了则 `timeout` 在该时刻兜底终止 |

## cfg/ 目录（k32 专用 config 副本）

`cfg/` 是 `verl/trainer/config/` 的副本（`--config-path=$SCRIPT_DIR/cfg --config-name=sft_trainer_engine`），
**只有 `cfg/engine/fsdp.yaml` 带 Kimi-K3.2-Flash 专用补丁**（相对 verl 原版）：

- `turbo_config.distributed.fsdp_plan.apply_modules`：5 个模块模式
  （`language_model.model.layers.{*}`、`embed_tokens`、`lm_head`、
  `vision_tower.encoder.blocks.{*}`、`mm_projector`）
- `turbo_config.distributed.ep_plan`：`apply_modules` / `apply_efsdp_modules` =
  `language_model.model.layers.{*}.block_sparse_moe.experts`，`dispatcher: all2all`
- `turbo_config.optimizer`：`optimizer_type: AdamWSwap`、`backend: local`、
  `param_prefetch: true`、`clip_grad_keep_on_device: true`
- `turbo_config.memory.recompute: true`

`apply_modules` 的键含 `{*}`，Hydra CLI override 无法表达，所以必须以 config 副本形式携带。

> 注：`optim.optimizer=AdamWSwap`（`verl/workers/config/optimizer.py` 动态 import）在脚本
> CLI 里指定；`turbo_config.optimizer.*` 仅 FSDPTurbo 自带 trainer 读取。

## 前置条件

- 两台宿主机均有运行中的同名容器 `wdd-Kimi-32-flash-sft`（镜像
  `wdd-kimi-k3.2-flash-1223:torch213-20261225`，挂载 `/mnt/share`）；
- `$SHARE/fullw_shim_2node`（全量权重 shim：symlink 184 个 safetensors，`config.json` 补
  `auto_map.AutoModelForImageTextToText`）；
- 两节点 NPU 全空闲（每卡可用 ≥ ~45 GiB）；130 上的 `dsv4_sfb_test` 等占卡任务需先停；
- 共享盘空间充足（checkpoint 写入 `$OUT/global_step_N`，32 rank × ~21 GB）。

## 已验证结果（2026-12-25，MAX_STEPS=2）

```
step:1 - train/loss:12.956 - train/grad_norm:43249.25 - train/lr:1e-05 - train/mfu:0.0
         perf/max_memory_allocated_gb:44.96 - perf/max_memory_reserved_gb:57.00 - perf/cpu_memory_used_gb:1304.44
step:2 - train/loss:11.092 - train/grad_norm:42156.125 - train/lr:1e-05 - train/mfu:0.0
         perf/max_memory_allocated_gb:44.96 - perf/max_memory_reserved_gb:57.00 - perf/cpu_memory_used_gb:1304.79
Saving checkpoint to: $OUT/global_step_2
```
