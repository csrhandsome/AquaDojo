# AquaDojo

水下视觉语言导航仿真与数据采集原型。当前迁移方向是 Python 控制 MuJoCo 刚体动力学，使用 [Abyssal Garden](https://github.com/Noniv/abyssal-garden) 原生 WebGPU 场景提供前视 RGB。上游源码和 MIT 许可证保存在 `third_party/abyssal-garden/`，Isaac 实验代码和已有采集结果保留。

## 当前实验性 MuJoCo 闭环

`env/backends/mujoco_env.py` 提供 `reset` / `step` / `close` 接口，复用 T05 seed 任务、平面规划器和 HDF5 格式。动作 `[surge, heave, yaw]` 映射为机器人坐标系中的推力和力矩，MuJoCo 以 100 Hz 步进；每 5 步由 Python 请求一次前视图像，渲染动画时间取仿真时间。记录的图像、状态和时间戳位于动作执行之前。

安装 MuJoCo 并在支持 WebGPU 的 Chromium 环境中运行：

```bash
uv sync --extra mujoco
uv run python scripts/AquaDojo/collect_mujoco_abyssal.py --seed 0 --steps 400 --output datasets/mujoco_t05/episode_seed_0000.hdf5
```

采集需要可访问的本地回环端口、Chrome WebGPU 和场景密度文件 `assets/scenes/abyssal_garden/full_terrain.density`。输出路径不可覆盖。渲染器直接读取原项目源码并在内存中注入相机、任务物体和 GPU 纹理回读；不会修改上游 shader 文件。

目前只接入 T05，seed 改变任务布局，原始场景本身不随 seed 变化。任务岩石使用球形碰撞代理；局部地形使用上游 0.75 m 密度网格生成的体素盒体，分别统计地形和任务物体接触；离开局部碰撞区域会终止 episode。相机跟随机器人完整姿态。视觉任务物体、体素表面和碰撞代理只是近似，场景中的动态资产与其他装饰物没有碰撞，不应将结果视为全场景碰撞安全或完整 benchmark 的证据。

本机已完成真实 WebGPU + MuJoCo T05 seed 0 采集：248 帧、320×180，达到目标，局部地形及任务岩石接触均为零。结果见 `datasets/mujoco_t05_fullpose_seed0/` 的 HDF5 和 MP4。环境需要本地回环端口以及可用的 Chromium WebGPU 设备；本机 NVIDIA 驱动版本不匹配，因此该次运行不能作为 GPU 加速性能基准。

若已有 XPolicy 兼容服务，可使用以下入口运行 T05 策略闭环（尚未连接真实 VLA 服务验证）：

```bash
uv run python scripts/AquaDojo/eval_mujoco_abyssal.py --host localhost --port 9999 --seed 1000
```

## 现有模块

- `task/AquaDojo/tasks/`：20 个 seed 任务生成器；多数任务尚未适配新后端。
- `env/planner_manager/`：路径规划和路径跟踪；`env/controller_manager/`：PID 控制器。
- `src/data_collection/`：HDF5 写入器；`src/eval_client/`：策略接口与原有评测。
- `scripts/AquaDojo/collect_isaac_smoke.py`：保留的独立 Isaac 实验采集入口；其通用环境后端尚未实现。
- `datasets/isaac_t05_native_v2/`：此前的 Isaac T05 轨迹、原生视频和 WebGPU 参考视频。
- `converter/` 保留通用 GLB 到 USD 转换工具；历史场景资产未接入新后端。
