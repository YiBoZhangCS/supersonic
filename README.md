# SuperSonic · K2 全身运动跟踪

仿真研究。复用 HybridRobotics SuperMimic 的 GenCoord、MuJoCo Warp、世界模型、运动编码和 BPTT。第一阶段只训练 motion；VR、VLA、WAM 与硬件控制不在本阶段内。

服务器使用 `conda activate /usr/local/anaconda3/envs/supermimic`。本仓从根目录 `python -m supersonic...` 运行；公共环境不依赖私有源码、个人数据或 editable 安装。上游 SuperMimic `278681ec185fe031a30c63b17cd6ca0eb9102f1b`，mjlab_research `379c55e88b1dec73f93943e524a879b2ebbf45c5`，按前者 uv.lock 装运行依赖，再从这两个 SHA 构建 wheel。建议设置 `PYTHONNOUSERSITE=1`、`WANDB_MODE=offline`。

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement. 资产、原始数据、衍生轨迹、权重和视频均留在获准目录。

## 2026-12-13 · 运行入口

正式 Run `k2-nominal-02` 在 server-zhe 的单张 RTX PRO 6000 Blackwell 运行，预算 320,000 迭代。当前进度以 Run 的 `metrics.jsonl` 为准。参见[评估与差异](docs/评估.md)、[逐关节参数](docs/执行器.md)。控制器未通过最终验收。

```bash
ssh server-zhe
source /usr/local/anaconda3/etc/profile.d/conda.sh
conda activate supermimic
export PYTHONNOUSERSITE=1 WANDB_MODE=offline MUJOCO_GL=egl
export SS=/data3/zhangyibo/supersonic
export K2_XML="$HOME/research/runtime/legacy/Psi0-subtree-20261203/rl_model/resources/models/full_body/1230-URDF-version-fixed.xml"
export TRAIN_SHA=e5d875d81a074af2ead87757306a056c2f00a2ce
export EVAL_SHA=7ff583a0a3db9b73b941a0954e4dea947fbbd81f
export WEB_SHA=b3e971b007b3c612924cd3c3f5fd4d6bbe5a085a
export RUN="$SS/runs/k2-nominal-02"
python -I -m pip check
python -I -c 'import torch,mujoco,mjlab,supermimic.tasks;print(torch.__version__,mujoco.__version__,mjlab.__file__)'
tail -n 2 "$RUN/metrics.jsonl"
tail -n 2 "$SS/logs/formal02-gpu.csv"
```

公共环境 Python 3.13.18、PyTorch 2.15.0+cu132、MuJoCo Core/Warp 4.0.1、Warp 1.19.0、ONNX Runtime 1.32.0。安装清单见 `$SS/logs/public-env.freeze`。新建等价环境时在新前缀安装 conda-forge `python=3.13 pip`，从官方两个固定版本非 editable 构建 wheel。用 SuperMimic 的 `uv export --frozen --no-emit-project --no-emit-package mjlab --no-dev` 安装锁定依赖，然后安装上述 wheel、pytest 和 onnxruntime；不要再次覆盖公共环境。公共环境只提供上游依赖，私有任务在各自 Git worktree 运行。

## 数据

既有 `$SS/raw/soma_uniform` 来自共享压缩包，只解包一次。当前目录 `catalog-v2`、`ik02` 和 `pack02` 均已完成；重建请使用新目录。脚本不会重下载源数据。

```bash
cd "$HOME/research/runtime/supersonic-$TRAIN_SHA"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export REBUILD="$SS/rebuild-$(date +%Y%m%d-%H%M%S)"
python -m supersonic.catalog /data3/shared/BONES-SEED/metadata/seed_metadata_v004.csv "$SS/raw" "$REBUILD/catalog"
python -m supersonic.batch "$K2_XML" "$SS/raw" "$REBUILD/catalog/catalog.jsonl" "$REBUILD/ik" --workers 24
python -m supersonic.pack "$REBUILD/ik" "$REBUILD/pack" "$REBUILD/catalog/catalog.jsonl"
```

同版本中断后重跑 batch 原命令，依据逐条回执跳过已完成项；转换代码、清单或模型哈希改变会拒绝混写。故障条目也有回执，输入修复后使用新输出目录。v004 的 `filename` 对应物理文件，不能改用 `move_name`。Uniform BVH 的 Root/Hips 位置通道替代 offset，Y-up cm 转 Z-up m，内禀 ZYX，先源频率 FK 再低通重采样。按腿长、肩肘腕各段和髋宽映射，足接触约束加双臂 IK、关节限位、接触雅可比避碰、地面校正；运动学核验用 MuJoCo。按 actor_uid 与 take_org_name 分别哈希（seed 1213、各约 5% 留出），两者都留出才进入 test，交叉单列，先切分再做质量判断。原件与镜像同组。训练包只包含合格的 train。`motion_ends` 为不含末位的边界；四元数 wxyz，世界系根速度，关节 rad、rad/s，训练按 50 Hz 采样。

## 验证、训练与恢复

运行前核实 GPU 空闲、共享负载、磁盘和现有 tmux。下列 GPU 号是本轮记录。测试使用独立新目录。正式 Run 尚在运行时不要重复启动。

```bash
cd "$HOME/research/runtime/supersonic-$TRAIN_SHA"
export CUDA_VISIBLE_DEVICES=3 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m supersonic.smoke G1 "$SS/raw/g1.npz" "$SS/runs/new-g1"
python -m supersonic.smoke K2 "$SS/raw/standwalk.npz" "$SS/runs/new-k2" --asset "$K2_XML"
# 新正式实验；实际执行用 ss-formal02 专属 tmux 和独立日志
python -u -m supersonic.train K2 "$SS/pack02" "$SS/runs/new-nominal" --asset "$K2_XML"
# 仅在原进程确实退出、恢复包完整且版本一致时使用
python -u -m supersonic.train K2 "$SS/pack02" "$RUN" --asset "$K2_XML" --resume
```

每 100 步及若干早期点写指标；500 步、之后每 5,000 步和结束时写 `actor-XXXXXX.pt`，同目录原子更新 `resume.pt`。保存 WM、Actor/Critic、归一化、Adam、replay、RSI、动作与历史、控制时钟、物理状态、随机化字段和 Torch CPU/CUDA RNG。`d3` 诊断已跨进程从 22 步恢复至 44 步；未证逐位等价。意外中断可能留下超过最后恢复点的旧指标，恢复前保留旧日志副本并按最后完整 checkpoint 分段分析。活动 Run 的退出码和日志在 `$SS/logs/formal02.{exit,log}`。需停止时先核实会话及已落盘 checkpoint，再 `tmux send-keys -t ss-formal02 C-c`；中断不额外保存。

## 留出评估与 Demo

```bash
# 500、5k、50k、160k 已在 $EVAL_SHA 完成，不重跑。以下仅用于最终 320k。
# 先核实退出码、物理卡与 EGL 编号、评估会话和目录；不复用已占用的其他任务资源。
export FINAL_EVAL_SHA=23cce4579ea4c5c59370b311f5c94b642b021da3
cd "$HOME/research/runtime/supersonic-$FINAL_EVAL_SHA"
export CUDA_VISIBLE_DEVICES=3 MUJOCO_EGL_DEVICE_ID=3 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
STEP=320000
test "$(cat "$SS/logs/formal02.exit")" = 0 && test -s "$RUN/actor-$STEP.pt" && \
  test ! -e "$SS/evals/formal02-$STEP" && \
  python -u -m supersonic.rollout "$SS" "$K2_XML" "$RUN/actor-$STEP.pt" "$SS/evals/formal02-$STEP" --videos 6 --physical-return
```

服务已在 `ss-demo` 中运行。仅在停止后重启：

```bash
cd "$HOME/research/runtime/supersonic-$WEB_SHA"
tmux new-session -d -s ss-demo -c "$PWD" 'exec /usr/local/anaconda3/envs/supermimic/bin/python -m supersonic.demo /data3/zhangyibo/supersonic --port 8731 >> /data3/zhangyibo/supersonic/logs/demo.log 2>&1'
```

停止网站（不影响训练）：`tmux send-keys -t ss-demo C-c`。

服务只在服务器本机 `127.0.0.1:8731` 监听。开发机隧道若断开，运行 `ssh -NT -L 127.0.0.1:8731:127.0.0.1:8731 server-zhe`，打开 [Demo](http://127.0.0.1:8731/)。本次后台隧道可由 `ssh -S ~/research/runtime/supersonic/demo.sock -O exit server-zhe` 单独关闭。网站每 30 秒读取 Run 指标和已完成的 `evals/*/report.json`；原始 BVH、模型、NPZ 和私有文件不作为静态目录发布。后续完整留出建议选 5k、50k、160k、320k，同一 checkpoint 不重复启动；每次用新目录。网页有诊断与正式两类选择。

### 固定回放上的 World Model 检查

`evals/formal02-160000/wm-horizons.json` 已有 50k 与 160k 的对比。以 160k 的同一份训练回放诊断模型误差，不是独立留出成绩。最终训练完成并核实 `resume.pt` 保存步为 320000 后，**只追加评估最终模型**，不重算早期模型。核对所有报告的 `sample_sha256` 相同。此处不启用 GPU，也不恢复或写入训练进程。

```bash
cd "$HOME/research/runtime/supersonic-59557c031baec6d292b3acbd1839b8ed1e23ee61"
D="$SS/evals/formal02-160000"
CUDA_VISIBLE_DEVICES='' TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  python -m supersonic.wm_eval "$D/resume-160000.pt" "$RUN/resume.pt" \
  --seed 1213 --out "$SS/evals/formal02-320000/wm-horizons.json"
```

同一命令也支持用 `$SS/evals/formal02-050000/wm-050000.pt` 和 `$D/wm-160000.pt` 替换第二个输入，指定一个全新输出路径以复核早期对比。详见[评估记录](docs/评估.md)。

## 依据

- [SuperMimic 论文，附录 A–F](https://arxiv.org/abs/2610.28480) 与 [官方代码](https://github.com/HybridRobotics/supermimic/tree/278681ec185fe031a30c63b17cd6ca0eb9102f1b)。
- [mjlab 论文](https://arxiv.org/abs/2601.22074) 与 [训练所需的研究版](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5)。
- [SONIC](https://arxiv.org/abs/2511.07820) 及 [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda) 的过滤、统一表征与 VLA 工作流。当前未引入 FSQ 或在线指令分支。
- [SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter/tree/cbdb2b494a2af82137bf9b6f15122d60167281c4) 的 BVH 通道、缩放、足底约束和关节表。K2 采用独立的 NumPy 批量阻尼最小二乘适配器，不是官方随附机器人。
