# MATRiX XGB 四足机器人平地速度跟踪

这个项目将 MATRiX XGB 的 MuJoCo 模型接入 mjlab 的 Go1 平地速度跟踪任务，用 PPO 训练 12 个关节的位置控制策略。策略根据 48 维观测（含机身线速度）跟踪平移和转向指令。训练和回放共用任务名 `Mjlab-Velocity-Flat-XGB`。

## 环境与模型检查

以下命令从本项目根目录运行。本机检查模型时使用了 Python 3.13、mjlab 1.6.0、MuJoCo 3.16.0、PyTorch 2.14.0 和 rsl-rl-lib 5.5.1。

已有 mjlab 环境时，激活环境并执行：

```bash
export XGB_PYTHON="$(command -v python)"
"$XGB_PYTHON" checks/check_model.py
```

新环境可用 Git 和 uv 在项目旁安装本实验使用的 mjlab 源码版本：

```bash
git clone https://github.com/mujocolab/mjlab.git ../mjlab
git -C ../mjlab checkout 8bb2bc9e187797689ec82c78c35019afd2fd0376
(cd ../mjlab && uv sync --python 3.13)
export XGB_PYTHON="$(cd ../mjlab && pwd)/.venv/bin/python"
"$XGB_PYTHON" checks/check_model.py
```

检查脚本会编译模型，打印总质量、关节顺序、PD 增益和碰撞配置，并模拟维持默认关节姿势 2 秒后的接触情况。仓库随附 MJCF 和 17 个 STL 网格，可直接加载。若要从原始 MATRiX 资源重新生成，`prepare_assets.py` 依赖原工程的目录布局，在已有 `manifest.json` 时会停止。

## 训练

在配置好 mjlab GPU 训练环境后，可先用少量并行环境走通训练流程：

```bash
bash run_train.sh --env.scene.num-envs 16 --agent.max-iterations 2
```

正式训练运行 `bash run_train.sh`。脚本默认启动 4096 个并行环境，使用 TensorBoard 记录指标。PPO 默认训练 10000 次迭代，每个环境每轮采样 24 步，每 50 次迭代保存一次检查点。可用 `--agent.seed` 指定随机种子（默认 42）。脚本优先使用上面设置的 `XGB_PYTHON`，未设置时使用原实验路径 `/mnt/mjlab/.venv/bin/python`。

日志和检查点位于 `logs/rsl_rl/xgb_flat_cc/<运行目录>/`。在训练环境中运行以下命令查看曲线：

```bash
"$XGB_PYTHON" -m tensorboard.main --logdir logs/rsl_rl/xgb_flat_cc
```

## 回放与评估

将下面的路径替换为训练产生的实际检查点：

```bash
CKPT="logs/rsl_rl/xgb_flat_cc/<运行目录>/model_<迭代编号>.pt"
"$XGB_PYTHON" play.py Mjlab-Velocity-Flat-XGB --checkpoint-file "$CKPT"
"$XGB_PYTHON" checks/eval_tilt.py "$CKPT"
```

回放时关闭随机推搡和策略观测噪声。倾角评估对站立、前进、后退、侧移、转向和指令切换等工况分别运行 16 次，输出机身倾角、倾角超过 20° 的时间占比、跌倒计数和平面速度误差。输出中的 `in` 和 `OUT` 参照原 3000 次迭代实验的指令范围，评估其他检查点时应结合对应的训练课程解读。

## 机器人与策略配置

| 文件 | 配置内容 |
| --- | --- |
| `xgb_cc/xgb_constants.py` | 质量约 14.315 kg。各关节使用位置控制，kp = 20、kd = 0.7、力矩上限 28 N·m，动作缩放为 0.25。初始机身高度 0.34 m，每条腿的 ABAD、HIP、KNEE 初始角分别为 0、0.8、−1.5 rad。 |
| `xgb_cc/env_cfgs.py` | 基于 mjlab 速度任务设置平面地形、足端接触与高度传感器、摩擦随机化和奖励。机身倾角超过 70° 时终止回合。 |
| `xgb_cc/rl_cfg.py` | Actor 和 critic 各使用三层隐藏层（512、256、128），采用 ELU 激活和观测归一化。 |
| `xgb_cc/assets/` | 适配后的机器人 XML、网格和记录资源 SHA-256 的清单。 |
