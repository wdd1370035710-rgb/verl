#!/usr/bin/env bash
# =============================================================================
# Kimi-K3.2-Flash 全量权重 SFT（仅训练）· 2 节点 A3 · 每节点 16 chip（共 32 卡）
#
# 放在 verl/examples/sft/kimi_k32_flash/ 下，沿用 verl sft 示例的惯例：
#   - 全部配置用 shell 变量 + ${VAR:-default} 默认值，`$@` 追加到最后可覆盖任意 Hydra 参数
#   - 入口 `torchrun ... -m verl.trainer.sft_trainer`
#
# 与 gsm8k / vlm 示例的差异（K3.2 全量权重特有）：
#   - 2 节点 torchrun（--nnodes / --node_rank / --master_addr），必须两台各跑一次
#   - 容器内执行（docker exec），因为运行时是镜像 wdd-kimi-k3.2-flash-1223:torch213-20261225
#   - 并行网格 FSDP32 / EP32 × E-FSDP1；优化器 AdamWSwap（FP32 master + Adam(m,v) 驻主机 RAM）
#   - 运行时 PYTHONPATH 指向 FSDPTurbo 源码（相对本脚本定位），容器镜像里的 fsdp_turbo
#     安装版靠边站；引擎/网格用 examples/sft/kimi_k32_flash/cfg 副本
#
# 用法（两台宿主机，root，同一脚本分别执行）：
#   NODE_RANK=0 MASTER_ADDR=80.5.25.128 bash run_kimi_k32_flash_sft_2node.sh
#   NODE_RANK=1 MASTER_ADDR=80.5.25.128 bash run_kimi_k32_flash_sft_2node.sh
#   # 例：只跑 2 步验证流程
#   MAX_STEPS=2 STOP_AT='2026-12-26 08:00:00 +0800' bash run_kimi_k32_flash_sft_2node.sh
# 或直接传 Hydra override（都放 $@ 最后）：
#   bash run_kimi_k32_flash_sft_2node.sh trainer.total_training_steps=100 optim.lr=2e-5
# =============================================================================
set -euo pipefail

# ------------------------- 基本参数（都可用环境变量覆盖） -------------------------
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)     # .../verl
SHARE=${SHARE:-$(cd "${REPO_ROOT}/.." && pwd)}       # $SHARE（其下含 verl/ 与 FSDPTurbo-k32-feat-kimi-k32-flash/）

C=${C:-wdd-Kimi-32-flash-sft}                        # 运行时容器（两台同名）
NODE_RANK=${NODE_RANK:-0}
NNODES=${NNODES:-2}
NPUS_PER_NODE=${NPUS_PER_NODE:-16}
MASTER_ADDR=${MASTER_ADDR:-80.5.25.128}
MASTER_PORT=${MASTER_PORT:-29500}
HOST_IP=${HOST_IP:-$MASTER_ADDR}
IFACE=${IFACE:-enp48s3u1u1}                          # 双机互通管理网卡（80.5.25.x）
# 全量权重（per-expert 布局）+ auto_map shim（symlink 184 分片，config.json 带 AutoModelForImageTextToText）
MODEL=${MODEL:-$SHARE/fullw_shim_2node}
DATA=${DATA:-$SHARE/datasets/countbenchqa/train.parquet}
OUT=${OUT:-$SHARE/outputs/fullw-sft-2node-a3}
LOG=${LOG:-$SHARE/_logs/kimi_k32_flash_sft_2node_$(date +%Y%m%d_%H%M%S).log}
MAX_LEN=${MAX_LEN:-2048}
LR=${LR:-1e-5}
CLIP_GRAD=${CLIP_GRAD:-1.0}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
SAVE_FREQ=${SAVE_FREQ:--1}
MAX_STEPS=${MAX_STEPS:--1}
# 运行时源码位置：默认相对本脚本仓库定位（$SHARE/...），可覆盖
VERL_PKG=${VERL_PKG:-$SHARE/verl}
FSDPTURBO_SRC=${FSDPTURBO_SRC:-$SHARE/FSDPTurbo-k32-feat-kimi-k32-flash}

# ------------------------------- 截止时间（可选） -------------------------------
# 若设置了 STOP_AT（含时区，如 '2026-12-26 08:00:00 +0800'），用 timeout 兜底并在到期前截止。
if [[ -n "${STOP_AT:-}" ]]; then
  remaining=$(( $(date -d "$STOP_AT" +%s) - $(date +%s) ))
  (( remaining > 0 )) || { echo '启动截止时间已过'; exit 1; }
  TIMEOUT_PREFIX=(timeout --signal=TERM --kill-after=20s "${remaining}s")
else
  TIMEOUT_PREFIX=()
fi

# ------------------------------- 网卡/设备环境变量 -------------------------------
export HCCL_IF_IP="$HOST_IP"
export HCCL_SOCKET_IFNAME="$IFACE"
export GLOO_SOCKET_IFNAME="$IFACE"
export TP_SOCKET_IFNAME="$IFACE"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-16666-16766}"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled
export USE_MULTI_BLOCK_POOL=1

# ------------------------------- 启动前自检 -------------------------------
echo "[sft] node_rank=$NODE_RANK/$NNODES master=$MASTER_ADDR:$MASTER_PORT host_ip=$HOST_IP npus=$NPUS_PER_NODE container=$C"
docker ps --format '{{.Names}}' | grep -qx "$C" || { echo "[sft] 容器 $C 未运行"; exit 1; }
docker exec "$C" bash -c "test -d '$MODEL' && test -f '$MODEL/config.json'" \
  || { echo "[sft] 模型目录不存在或缺 config.json: $MODEL"; exit 1; }
docker exec "$C" bash -c "test -f '$DATA'" || { echo "[sft] 数据文件不存在: $DATA"; exit 1; }
docker exec "$C" bash -c "test -f '$VERL_PKG/verl/workers/engine/fsdp/fsdp_turbo_impl.py'" \
  || { echo "[sft] verl(fsdp_turbo) 源码缺失: $VERL_PKG"; exit 1; }
docker exec "$C" bash -c "test -d '$FSDPTURBO_SRC/fsdp_turbo'" \
  || { echo "[sft] FSDPTurbo 源码缺失: $FSDPTURBO_SRC"; exit 1; }

# ------------------------------- 训练入口 -------------------------------
# verl 的 sft_trainer：engine.strategy=fsdp_turbo（2 机 32 卡 FSDP32/EP32），
# 优化器用 AdamWSwap 把 FP32 master + Adam(m,v) 放在主机 RAM。
ARGS=(
  "data.train_files=$DATA"
  "data.val_files=null"
  "data.messages_key=messages"
  "+data.image_key=images"
  "+data.image_patch_size=14"
  "data.micro_batch_size_per_gpu=1"
  # FSDPTurbo 的 data 组大小 = world_size（32），全局 batch 必须 ≥ 它，否则每 DP 分到 0 个样本
  "data.train_batch_size=$((NPUS_PER_NODE * NNODES))"
  "data.max_length=$MAX_LEN"
  "data.use_dynamic_bsz=False"
  "data.num_workers=0"
  "model.path=$MODEL"
  "model.trust_remote_code=true"
  "model.enable_gradient_checkpointing=true"
  "model.use_fused_kernels=false"
  "+model.override_config.attn_implementation=eager"
  "engine=fsdp"
  "engine.strategy=fsdp_turbo"
  "engine.model_dtype=bf16"
  "engine.dtype=bfloat16"
  "engine.param_offload=false"
  "engine.optimizer_offload=false"
  "engine.reshard_after_forward=true"
  "engine.use_torch_compile=false"
  "engine.fsdp_size=$((NPUS_PER_NODE * NNODES))"
  "engine.ulysses_sequence_parallel_size=1"
  # ---- FSDPTurbo 网格：2 机 32 卡 FSDP32 / EP32 × E-FSDP1 ----
  "engine.turbo_config.distributed.fully_shard_parallel_size=$((NPUS_PER_NODE * NNODES))"
  "engine.turbo_config.distributed.tensor_parallel_size=1"
  "engine.turbo_config.distributed.expert_parallel_size=$((NPUS_PER_NODE * NNODES))"
  "engine.turbo_config.distributed.expert_fully_shard_parallel_size=1"
  "engine.turbo_config.distributed.ulysses_parallel_size=1"
  "engine.turbo_config.distributed.fsdp_plan.param_dtype=bf16"
  "engine.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32"
  "engine.turbo_config.distributed.fsdp_plan.output_dtype=bf16"
  "engine.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1"
  "engine.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1"
  # 注：apply_modules（键含 `{*}`）、turbo optimizer（AdamWSwap）与 memory.recompute
  # 无法经 Hydra override 表达，已写入 examples/sft/kimi_k32_flash/cfg 的 config 副本
  # （engine/fsdp.yaml）；本脚本用 --config-path 指向它，可在 CLI 继续覆盖。
  # ---- 优化器：AdamWSwap（状态在主机 RAM） ----
  # verl 的 _build_optimizer 走 optim.optimizer/optim.optimizer_impl 动态 import
  # （engine.turbo_config.optimizer.* 只有 FSDPTurbo 自带 trainer 会读，verl 不读）
  # 注意：AdamWSwap(backend=...) 要的是对象或 None（None 即本地 pin_memory swap），
  # 传字符串 "local" 会在 SwapOptimizerOperate.__init__ 里 set_streams 失败
  # （AttributeError: 'str' object has no attribute 'set_streams'）。
  "optim.optimizer=AdamWSwap"
  "optim.optimizer_impl=fsdp_turbo.memory.swap_optimizer"
  "+optim.override_optimizer_config.param_prefetch=true"
  "engine.turbo_config.optimizer.backend=local"
  "engine.turbo_config.optimizer.param_prefetch=true"
  "engine.turbo_config.optimizer.clip_grad_keep_on_device=true"
  "optim.lr=$LR"
  "optim.clip_grad=$CLIP_GRAD"
  "trainer.default_local_dir=$OUT"
  "trainer.logger=[console]"
  "trainer.total_epochs=$TOTAL_EPOCHS"
  "trainer.save_freq=$SAVE_FREQ"
  "trainer.test_freq=-1"
  "trainer.resume_mode=disable"
  "trainer.n_gpus_per_node=$NPUS_PER_NODE"
  "trainer.nnodes=$NNODES"
)
if [[ "$MAX_STEPS" != "-1" ]]; then ARGS+=("trainer.total_training_steps=$MAX_STEPS"); fi

# 运行时 PYTHONPATH：FSDPTurbo 源码（不用镜像里的 fsdp_turbo 安装包）+ verl 源码
# 容器内路径就是宿主机挂载的 $SHARE/... 路径（容器挂载 /mnt/share:/mnt/share）
# 供应商补丁的 triton_ascend_kernels 源码：镜像里该包的 A2 KDA 反向对
# chunk_kda_bwd_dAv / chunk_kda_bwd_wy_dqkg_fused 传了它们已改名的
# transpose_state_layout 参数，必须先于 editable 安装的副本被导入。
TRITON_KERNELS_SRC="$SHARE/vendor/triton_ascend_kernels_src"
PYTHONPATH_VALUE="$TRITON_KERNELS_SRC:$FSDPTURBO_SRC:$VERL_PKG"

# 容器内用 host 网络，torchrun 走 TCP rendezvous 到 MASTER_ADDR:MASTER_PORT。
mkdir -p "$(dirname "$LOG")"
set -x
"${TIMEOUT_PREFIX[@]}" docker exec \
  -e PYTHONPATH="$PYTHONPATH_VALUE" \
  -e VERL_NAN_PROBE="${VERL_NAN_PROBE:-0}" \
  -e HCCL_IF_IP="$HOST_IP" -e HCCL_SOCKET_IFNAME="$IFACE" -e GLOO_SOCKET_IFNAME="$IFACE" \
  -e TP_SOCKET_IFNAME="$IFACE" -e HCCL_NPU_SOCKET_PORT_RANGE="$HCCL_NPU_SOCKET_PORT_RANGE" \
  -e ASCEND_RT_VISIBLE_DEVICES="$ASCEND_RT_VISIBLE_DEVICES" \
  -e PYTORCH_NPU_ALLOC_CONF="$PYTORCH_NPU_ALLOC_CONF" -e OMP_NUM_THREADS="$OMP_NUM_THREADS" \
  -e TOKENIZERS_PARALLELISM="$TOKENIZERS_PARALLELISM" -e HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
  -e WANDB_MODE="$WANDB_MODE" -e USE_MULTI_BLOCK_POOL="$USE_MULTI_BLOCK_POOL" \
  "$C" bash -lc \
  "ulimit -c 0; cd $VERL_PKG && torchrun --nnodes=$NNODES --node_rank=$NODE_RANK --nproc_per_node=$NPUS_PER_NODE --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT -m verl.trainer.sft_trainer --config-path=$SCRIPT_DIR/cfg --config-name=sft_trainer_engine ${ARGS[*]} $*" \
  > "$LOG" 2>&1 &
set +x

echo "[sft] 已在容器 $C 后台拉起（node_rank=$NODE_RANK），日志: $LOG"
echo "[sft] 停止: docker exec $C pkill -TERM -f verl.trainer.sft_trainer"

tail -n 50 "$LOG"
