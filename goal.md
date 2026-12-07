# AquaDojo 项目目标

以 MuJoCo 物理和 Abyssal Garden WebGPU 渲染为优先架构。当前实现与限制见 [README](README.md)。以下任务和数据规范是目标，尚未全部在新后端验证。

## 三、20 个 Task、机器人接口与 HDF5 规范

### 1. 5 大能力维度 × 4 任务 = 20 Tasks（`task/AquaDojo/tasks/`）
- **Dimension 1: Basic Navigation**（`move_forward`, `turn_and_approach`, `ascend_to_target`, `descend_to_target`）
- **Dimension 2: Obstacle Avoidance**（`avoid_single_rock`, `navigate_coral_field`, `pass_narrow_gap`, `go_over_obstacle`）
- **Dimension 3: Visual Grounding**（`find_color_target`, `find_object_target`, `spatial_target`, `compositional_target`）——同场景同起点，依赖语言指令区分目标与轨迹
- **Dimension 4: Long-Horizon**（`visit_two_waypoints`, `follow_pipeline`, `inspect_and_return`, `multi_stage_navigation`）
- **Dimension 5: Robustness**（`low_visibility_navigation`, `low_light_navigation`, `cross_current_navigation`, `variable_current_navigation`）

### 2. 统一水下机器人（`configs/robot/rov_3dof.yml`）
- **Action (3-D)**：$a_t = [u_{\mathrm{surge}}, u_{\mathrm{heave}}, u_{\mathrm{yaw}}] \in [-1, 1]^3$
  - 物理推力/力矩映射：$F_x = u_{\mathrm{surge}} F_{x,\max}$，$F_z = u_{\mathrm{heave}} F_{z,\max}$，$\tau_z = u_{\mathrm{yaw}} \tau_{z,\max}$
- **State (13-D)**：`pos_xyz(3) + quat_wxyz(4) + lin_vel(3) + ang_vel(3)`（训练 VLA 时可按需屏蔽目标真值，仅保留本体可观测量）
- **Camera (1 路前视)**：`front_rgb`（20 Hz）

### 3. HDF5 数据格式（`src/data_collection/hdf5_writer.py`）
```text
episode_000001.hdf5
├── observations/
│   ├── images/front_rgb   [T, H, W, 3]
│   ├── state              [T, 13]
│   └── depth              [T, H, W] (可选)
├── action                 [T, 3]
├── applied_wrench         [T, 6]
├── timestamp              [T]
├── reward                 [T]
├── done                   [T]
└── metadata/              (task_id, scene_id, seed, language_instruction, start_pose, goal_pose, environment_config, success)
```

### 4. 统一评测指标（`src/eval_client/evaluation/evaluator.py`）
- `Success Rate ↑`、`SPL ↑`、`Task Progress ↑`、`Collision Rate ↓`、`Final Distance ↓`、`Control Effort ↓`
- 按 5 个能力维度分别统计并取平均分；兼容 `BaseAdapter` 与 `XPolicyAdapter`（`XPolicyLab` WebSocket / 本地策略）。

---

## 待完成工作

- 在支持 WebGPU 的服务器验证固定时间渲染、采集和 HDF5 对齐。
- 将地形和任务物体的碰撞几何与视觉场景对齐，并验证接触统计。
- 逐步适配 20 个任务、多 seed 规划和语言条件，接入策略闭环评测。
- 完成训练与测试 seed 隔离、数据质量验证及规模化采集。
