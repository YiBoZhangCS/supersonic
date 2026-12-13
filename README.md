# SuperSonic · K2 全身运动跟踪

仿真研究。复用 HybridRobotics SuperMimic 的 GenCoord、MuJoCo Warp、世界模型、运动编码和 BPTT。第一阶段只训练 motion；VR、VLA、WAM 与硬件控制不在本阶段内。

服务器使用 `conda activate /usr/local/anaconda3/envs/supermimic`。本仓从根目录 `python -m supersonic...` 运行；公共环境不依赖私有源码、个人数据或 editable 安装。上游 SuperMimic `278681ec185fe031a30c63b17cd6ca0eb9102f1b`，mjlab_research `379c55e88b1dec73f93943e524a879b2ebbf45c5`，按前者 uv.lock 装运行依赖，再从这两个 SHA 构建 wheel。建议设置 `PYTHONNOUSERSITE=1`、`WANDB_MODE=offline`。

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement. 资产、原始数据、衍生轨迹、权重和视频均留在获准目录。
