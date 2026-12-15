# SuperSonic · K2 全身运动跟踪

**当前阶段为 K2 悬吊采集准备。** 双腿 PD+CST、双肩 CSP 及联动前台程序已在本机编译，现场启停与跟踪待验证。230k 仅作影子推理。 复用 SuperMimic GenCoord、MuJoCo Warp、运动编码和 BPTT。先对齐 Body30 参考、执行和反馈，再接入 VR / VLA / WAM。带动力实验必须另行完成现场安全确认。

- [实机部署、三段采集与日志分析](docs/实机部署.md) · [仿真参数与真机差异](docs/仿真参数.md) · [230k 报告与训练审计](docs/评估.md) · [逐轴参数及不确定性](docs/执行器.md) · [Demo（本机隧道）](http://127.0.0.1:8731/)
- 当前候选是 **230,000 步**，不是快速轮次的短测权重。独立留出跑完 337/337，双腕 P95 中位 16.85 cm；36 条超过 50 cm。仅供仿真、离线回放及只读影子验证，不能据此使能。

服务器使用 `conda activate /usr/local/anaconda3/envs/supermimic`。本仓从根目录 `python -m supersonic...` 运行；公共环境不依赖私有源码、个人数据或 editable 安装。上游 SuperMimic `278681ec185fe031a30c63b17cd6ca0eb9102f1b`，mjlab_research `379c55e88b1dec73f93943e524a879b2ebbf45c5`，按前者 uv.lock 装运行依赖，再从这两个 SHA 构建 wheel。建议设置 `PYTHONNOUSERSITE=1`、`WANDB_MODE=offline`。

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement. 资产、原始数据、衍生轨迹、权重和视频均留在获准目录。

## 2026-12-14 · 运行入口

`k2-nominal-02` 已主动停止，原 Run 只读保留。末条日志 230,700，旧代码没有中断保存，最后 700 步不能恢复。服务器 `archives/k2-nominal-02-230000` 的完整恢复包已在原 SHA、另一张同型号 GPU 上加载验证。长训监控已暂停；无自动续训。

```bash
ssh server-zhe
source /usr/local/anaconda3/etc/profile.d/conda.sh
conda activate supermimic
export PYTHONNOUSERSITE=1 WANDB_MODE=offline MUJOCO_GL=egl
export SS=/data3/zhangyibo/supersonic
export K2_XML="$HOME/research/runtime/legacy/Psi0-subtree-20261203/rl_model/resources/models/full_body/1230-URDF-version-fixed.xml"
export TRAIN_SHA=e5d875d81a074af2ead87757306a056c2f00a2ce
export EVAL_SHA=7ff583a0a3db9b73b941a0954e4dea947fbbd81f
export WEB_SHA=3358680a70ba6f697974d442a1cb73b3ee71928f
export RAPID_SHA=ec0769b94e2cb0cc0c2602247408ddadc893b6b4
export ARC="$SS/archives/k2-nominal-02-230000"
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

## 快速训练与恢复

不因有空卡就重复 nominal。待执行器响应有证据后，每轮只改已辨识的因素。完整 `pack02`（96,002 条、187.56 h）逐块校验，网络、4096 环境、Replay、0.4 更新比、Adam、WM 多步、Actor 32 步 BPTT、Critic、噪声及采样不变。`rapid` 是新版非诊断默认值：40,000 步，余弦按原相对进度在 31,250 步到达 3%；10k / 20k / 30k / 40k 各留一份完整恢复包、Actor、ONNX 和留出报告。单卡预计约 3.2 h，另计初始化和最后一次 CPU 评估。预留至少 30 GiB 写盘空间。

以下命令从上方服务器环境继续，在专用终端或独立 tmux 内执行。先核对 GPU 使用权、共享负载和磁盘，显式设置 `GPU`、`CAL`（有证据的标定文件）。没有标定别构造假文件；需做明确的 nominal 对照时省去 `--calibration`。每个对照单独命名。

```bash
cd "$HOME/research/runtime/supersonic-$RAPID_SHA"
nvidia-smi; df -h "$SS"; git status -sb
export CUDA_VISIBLE_DEVICES="${GPU:?指定已获准的空闲物理卡}" RUN_ID=rapid-cal01
export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
bash scripts/round.sh --warm-actor "$ARC/actor-230000.pt" --calibration "${CAL:?指定已核验文件}"
```

- 去掉 `--warm-actor` 即从零开始。仅迁移兼容的 Actor（含其归一化状态）；WM、Critic、优化器、Replay、RSI 和时间从零开始。更换关节含义、零位、scale 或观测语义时先检查可迁移性，默认改为从零。切勿用旧 WM/Replay 拟合已变的动力学。
- 每次 `logs/$RUN_ID-*.{train,pid,gpu.csv,eval,eval.exit}`；`runs/$RUN_ID/{config.json,metrics.jsonl,resume.pt,training.exit}`。核对 PID、命令、工作目录和 Run 后，向已输出 `begin` 的训练 **Python 子进程** 发送一次 `SIGTERM`，等待原子保存与 `paused.json`。退出 0 也可能只是正常暂停。不要 kill -9、清理旧文件或截断归档。相同 SHA、物理参数、数据与环境才可 `bash scripts/round.sh --resume --calibration "$CAL"`；nominal 恢复省去标定。`--resume` 放第一位，勿再传 warm actor。
- 独立 CPU 队列与训练并行；`runs/$RUN_ID/evals/010000/` 等目录含 `actor.sha256`、`motion.onnx` 和 `report.json`，验证全部 337 个动作键、长度、计分步和训练身份。失败保留 `.partial-*`，训练结束且无 worker 后可用 `CUDA_VISIBLE_DEVICES='' python -m supersonic.rapid "$SS" "$SS/runs/$RUN_ID" "$K2_XML"` 补评，不会自动覆盖已有报告。四个报告均完成才算完成一轮。Demo 按轮次汇总；需要录像或新的交接包见部署手册。
- `runs/rapid-smoke-230k-01` 是全数据的 **21 → 51 步恢复诊断**，不是一个 40k 结果，不拿其权重做部署。`--profile full` 仍为 320k、250k 余弦、500 步及每 5k 保存。待主要差异解决后才另开新 Run 使用。

### 仅供日后恢复旧的 320k 基线

旧 `e5d875d` 的恢复身份含代码 SHA、GPU 型号和环境；仅在确有必要回到旧 nominal 时使用，绝不在原目录续写。下列准备命令只建立隔离副本，不启动训练。

```bash
(cd "$ARC" && sha256sum -c SHA256SUMS) || exit 1
cd "$HOME/research/runtime/supersonic-$TRAIN_SHA"
RECOVER="$SS/runs/recover-230000-$(date +%s)"; mkdir -m700 "$RECOVER" || exit 1
cp --reflink=auto "$ARC"/{config.json,resume.pt} "$RECOVER/"
python -c 'import json,sys;print("".join(x for x in sys.stdin if json.loads(x)["step"] <= 230000),end="")' <"$ARC/metrics.jsonl" >"$RECOVER/metrics.jsonl"
# 仅在决定恢复旧基线、预检资源后：
# CUDA_VISIBLE_DEVICES="$GPU" TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -u -m supersonic.train K2 "$SS/pack02" "$RECOVER" --asset "$K2_XML" --resume
```

## 留出评估与 Demo

500、5k、50k、160k（`7ff583a`）及 230k（`23cce45`，含物理回报）已评估，勿重复。230k 的原始结果在 `$SS/evals/formal02-230000`，额外四组视频与六组高频数据在 `$SS/field/230000`；包含三条团队诊断的新版交接包在 `$SS/field/team-230000-v2`。真实仿真从首帧初始化，之后只对照参考做 FK，Policy 侧通过力矩和物理积分推进。Demo 只发布汇总与白名单视频。

服务已在 `ss-demo` 中运行。仅在停止后重启：

```bash
cd "$HOME/research/runtime/supersonic-$WEB_SHA"
tmux new-session -d -s ss-demo -c "$PWD" 'exec /usr/local/anaconda3/envs/supermimic/bin/python -m supersonic.demo /data3/zhangyibo/supersonic --port 8731 >> /data3/zhangyibo/supersonic/logs/demo.log 2>&1'
```

停止网站（不影响训练）：`tmux send-keys -t ss-demo C-c`。

服务只在服务器本机 `127.0.0.1:8731` 监听。开发机隧道若断开，运行 `ssh -NT -L 127.0.0.1:8731:127.0.0.1:8731 server-zhe`，打开 [Demo](http://127.0.0.1:8731/)。本次后台隧道可由 `ssh -S ~/research/runtime/supersonic/demo.sock -O exit server-zhe` 单独关闭。网站每 30 秒读取 Run 指标和已完成的 `evals/*/report.json`；原始 BVH、模型、NPZ 和私有文件不作为静态目录发布。网页有诊断与正式两类选择。

### 固定回放上的 World Model 检查

`evals/formal02-160000/wm-horizons.json`、`$ARC/wm-horizons.json` 已对齐 50k、160k 和 230k；绝非独立留出。仅同动力学可用 `59557c0` 版 `supersonic.wm_eval`、`--seed 1213`、160k 的 `resume-160000.pt` 作共同输入，核对 `sample_sha256`。更改执行器后必须从新物理域重采，不能沿用这些转移当新域证据。

## 依据

- [SuperMimic 论文，附录 A–F](https://arxiv.org/abs/2610.28480) 与 [官方代码](https://github.com/HybridRobotics/supermimic/tree/278681ec185fe031a30c63b17cd6ca0eb9102f1b)。
- [mjlab 论文](https://arxiv.org/abs/2601.22074) 与 [训练所需的研究版](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5)。
- [SONIC](https://arxiv.org/abs/2511.07820) 及 [GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda) 的过滤、统一表征与 VLA 工作流。当前未引入 FSQ 或在线指令分支。
- [SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter/tree/cbdb2b494a2af82137bf9b6f15122d60167281c4) 的 BVH 通道、缩放、足底约束和关节表。K2 采用独立的 NumPy 批量阻尼最小二乘适配器，不是官方随附机器人。
