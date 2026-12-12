# AquaDojo

水下视觉语言导航仿真原型：MuJoCo 以 100 Hz 驱动水下机器人，Abyssal Garden 原生 WebGPU 以 20 Hz 输出前视图像。上游代码及许可证位于 `third_party/abyssal-garden/`。

## 长程任务试验

旧版 20 个短距离任务及其专用采集/评测入口已移除。新的 20 项设计见 [任务设计 v2](docs/abyssal_garden_tasks_v2.md)；目前已注册 20 条长程候选路线，但尚不是完整的 v2 任务评测。

安装并生成单个前视 MP4（不生成 HDF5）：

```bash
uv sync --extra mujoco
uv run python scripts/AquaDojo/collect_long_route_pilot.py --task T01 --seed 2 --output datasets/abyssal_v2_pilots/T01_seed2.mp4
```

批量录制候选路线可运行 `uv run python scripts/AquaDojo/collect_long_route_batch.py --seed 0 --output-dir datasets/abyssal_v2_candidates_seed0`；每项写入 MP4、JSON 和批次状态，录制失败的片段标记为 partial。

加入 `--verify-stages` 可逐项检查方向门、目标观察和终点驻留；观察阶段使用真实画面与移除目标后的渲染差分。物理调试专用的 `--physics-only --verify-stages --assume-visible` 会假定目标可见，结果不代表视觉验证。T01 的多 seed 方向门示例可用 `scripts/AquaDojo/collect_canyon_stages.py --seed 0 --output ...mp4` 复现。

`MujocoAbyssalEnv.step()` 的 `success` 是明确限定在阶段条件与已加载碰撞代理上的训练信号；`success_scope` 标明范围，`benchmark_success` 仍为 `null`，因为完整物体碰撞和部分任务语义尚未验收。

任务参数支持 `T01` 至 `T20`。输出旁的 JSON 保存采样参数、路线和实际碰撞结果；输出路径不可覆盖。可用 `--physics-only` 在不生成视频的情况下预检候选路线。当前 seed 0 的 20 个专家 episode 已完成真实渲染阶段检查；seed 1、2 共 40 个 episode 通过了假定可见的物理阶段预检，尚未全部完成真实渲染多 seed 验证。T16 由于跨越三个区域默认最多 12,000 步，其余任务默认 9,000 步。

T01 和 T17 依据 seed 采样有明显转弯的峡谷路线，并在起终点连线上放置碰撞岩石；生成器同时检查地形和附近原生静态物体代理。其他任务也会按 seed 调整起点、部分路线、初始航向、附近岩石、相机位姿、浑浊度和亮度；T19/T20 还改变水流方向和强度。不保证每个 seed 都可行。原生海床仍是同一张固定地图。试验运行记录 `route_completed` 表示到达候选航点及终点驻留，并非 benchmark 成功；环境接口还记录方向门和近似可见性阶段，尚未完成全部任务语义和碰撞验收。

20 个 seed 0 视频和结果位于 `datasets/abyssal_v2_verified_full_seed0/`，T01 多 seed 示例位于 `datasets/abyssal_v2_canyon_stages/`。地形使用上游密度场生成的 0.75 m 体素代理；任务岩石及尺寸不小于 0.5 的原生静态岩石、珊瑚和海绵使用球形代理；原生沉船使用凸包代理。海藻、较小装饰及动态生物仍没有碰撞，以上代理也只能近似视觉几何。相机跟随机器人姿态，所有画面由原生 WebGPU 渲染；需要可访问的本地回环端口、Chrome WebGPU 和 `assets/scenes/abyssal_garden/` 下的密度网格、实例及网格文件。专家使用路线真值，并非 VLA 策略评测。

当前长程专家主要跟踪预设或按 seed 采样并检查净空的航点，使用固定前视距离与速度、航向反馈；通用二维 A* 存在但没有作为长程任务的实时重规划器。它不具备基于相机发现新障碍并动态避障的能力。运动速度上限和观察驻留会影响视频中的行驶时间，而真实视频采集速度还受 WebGPU 渲染影响。观察阶段复用同一物理状态的完整帧进行检测和视频编码，仍需额外渲染隐藏目标的画面。

## 项目结构

- `task/AquaDojo/tasks/long_route_pilot.py`：20 条候选路线及 seed 随机化；`stage_monitor.py` 提供方向门和阶段驻留检查。渲染器可用有无目标的画面差分近似检测目标可见性，但尚未通过全面遮挡和物体识别测试。
- `env/backends/`：MuJoCo 动力学、碰撞代理和原生 WebGPU 图像。
- `env/planner_manager/`：路径规划与跟踪。
- `src/eval_client/`：策略接口；v2 的视觉、方向门和阶段评测尚未完成。
- `assets/scenes/abyssal_garden/`：上游场景的本地密度网格及历史场景资产。
- `datasets/`：本地生成的视频与历史结果；不纳入版本控制。
