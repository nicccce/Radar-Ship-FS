# 海面雷达目标识别强化学习特征选择系统（Radar-RL-FS）

本代码库为海面雷达目标（舰船与角反射器）识别任务中的**强化学习特征选择与海况自适应特征组合**交付工程，完整实现并封装了单智能体共线性感知策略（`CD-GRPO-FS`）、分层物理域多智能体协同策略（`HD-MARL-FS`）及海况条件自适应策略网络（`SSC-GRPO-FS` / `SSC-HD-MARL-FS`），同时保留了既有强化学习基线框架（`MARLFS`、`GNN-PPO`、`IRFS`）、经典传统特征选择基线（`MI Top-K`、`F-test`、`mRMR`、`L1-Lasso`、`RFE`、单特征准确率排序）以及与结题报告 **2.2.5 实验验证** 各表一一对应的实验配置文件与图表生成脚本。

---

## 一、目录结构

```text
Radar-RL-FS/
├── README.md                          # 本说明文档
├── run.py                             # 统一命令行入口（按配置文件复现各实验/生成图表）
├── pyproject.toml                     # 项目构建与 pytest 配置
├── requirements.txt                   # Python 依赖清单
├── configs/                           # 与结题报告最终各表一一对应的实验配置文件
│   ├── e1_binary_clean.json           # E1 干净二分类全局对比（表 2-9 / 表 2-10 / 附表 C-1）
│   ├── e1_binary_noise.json           # E1 含噪二分类全局对比（表 2-10 / 附表 C-2）
│   ├── e1_stability.json              # E1 分条件 Bootstrap 稳定性（表 2-11）
│   ├── e2_e3_sixclass.json            # E2 独立六分类与 E3 冗余度（表 2-14 / 2-15 / 2-16）
│   ├── e6_env_slices.json             # E6 分环境切片（表 2-18）与六分类迁移（表 2-13）
│   ├── e7_seastate_high_low.json      # E7 高低海况自适应对比（表 2-20）
│   ├── e7_seastate_4level.json        # E7 四档有效波高含噪自适应对比（表 2-21）
│   ├── e8_mlp_classifier.json         # E8 深度分类器 MLP 对比（表 2-22）
│   ├── e9_common_input.json           # E9 共同输入与开源时序模型对比（表 2-24）
│   └── v16n/                          # 既有 RL 基线与传统方法 TOML 配置
├── docs/
│   ├── method_overview.md             # 强化学习特征选择方法技术文档（第 2.2.4 节）
│   └── experimental_validation.md     # 实验验证与对比分析文档（第 2.2.5 节）
├── data/
│   └── v3_261202/                     # 四极化舰船与角反射器仿真数据集（干净/含噪/元数据/E9输入）
├── src/
│   ├── rl_fs/                         # 本文强化学习特征选择核心算法包
│   │   ├── cd_grpo_fs.py              # CD-GRPO-FS：共线性与低秩协同感知自回归指针 GRPO
│   │   ├── hd_marl_fs.py              # HD-MARL-FS：分层物理域注意力通信多智能体与 Owen 反事实信度分配
│   │   ├── ssc_grpo_fs.py             # SSC-GRPO-FS：海况条件 FiLM 调制自适应策略网络
│   │   ├── evaluators.py              # 位掩码并行缓存评估器（LR / 3折CV / 海况 / CUDA批并行MLP）与基线接口
│   │   ├── dataset.py                 # 数据加载、七大物理域映射与分层划分
│   │   └── metrics.py                 # 逻辑回归、3种子 ReportMLP、冗余度、Kuncheva 指数与 Wilson CI
│   ├── radar_ship_fs/                 # 既有单智能体图指针 RL（GNN-PPO）与统一基线框架
│   ├── engine/                        # 既有多智能体 RL（MARLFS / IRFS）引擎
│   ├── state/                         # 特征关联图与 GCN 状态编码器
│   ├── reward/                        # 预算与个性化奖励模块
│   ├── trainers/                      # 下游分类器与决策树特征重要性模块
│   └── data/                          # 既有数据加载与分层切分模块
├── experiments/
│   ├── run_suite.py                   # 配置驱动统一实验调度引擎
│   ├── plot_figures.py                # 结题报告 2.2.5 实验对比图生成脚本（300 DPI PNG）
│   └── plot_flowcharts.py             # 算法框架流程图生成脚本（PNG + 可编辑 SVG）
├── results/
│   ├── metrics/                       # 各实验（E1~E9）结构化评估指标 JSON
│   ├── tables/                        # 最终对比结果汇总表（Markdown）
│   └── figures/                       # 最终高清实验对比图与方法架构图（PNG/SVG）
└── tests/                             # 单元测试套件（含既有框架测试与交付包冒烟测试）
```

---

## 二、核心算法简介

1. **`CD-GRPO-FS`**（`src/rl_fs/cd_grpo_fs.py`）
   - 基于共线性与低秩协同矩阵（$S = UV^\top$）的自回归指针策略网络；
   - 采用无 Critic 的组相对策略优化（GRPO）降低价值估计方差，结合多样性精英归档（Niching Archive）自模仿（SIL）及 LOO 引导的 1-Swap / 2-Swap 局部精修；
   - 奖励函数融合分类识别精度、ROC-AUC、Hinge 软约束冗余折扣与物理域覆盖熵，并基于位掩码哈希实现多核并行缓存评估。
2. **`HD-MARL-FS`**（`src/rl_fs/hd_marl_fs.py`）
   - 将 75 维雷达特征按物理机理划分为 7 大物理域（时域、频域、时频域、非线性域、分数阶变换域、极化统计域、极化相关域），由顶层预算分配器与 7 个跨物理域注意力通信智能体协同决策；
   - 基于 Leave-One-Domain-Out（Owen）反事实边际贡献进行物理域级信度分配。
3. **`SSC-GRPO-FS` / `SSC-HD-MARL-FS`**（`src/rl_fs/ssc_grpo_fs.py`）
   - 将有效波高 $H_s$ 与海面风速等环境观测编码为条件向量 $e$，经 `ConditionEncoder + FiLM` 调制注入策略网络 $\pi_\theta(S \mid e)$，实现不同海况条件下最优特征组合的自适应切换。

---

## 三、环境准备

推荐使用 Python 3.10+ 环境（支持 CPU 直接运行，E8/E9 深度分类器实验推荐使用 CUDA GPU 加速）：

```bash
pip install -r requirements.txt
```

运行单元测试验证环境与核心模块：

```bash
pytest tests/test_rl_fs_delivery.py -v
```

---

## 四、快速开始与实验复现

### 1. 查看全部可用实验配置

```bash
python run.py --list
```

### 2. 结题报告各表与实验配置对应关系

| 报告位置 | 实验内容 | 配置文件 | 复现命令 |
| :---: | :--- | :--- | :--- |
| 表 2-9 / 表 2-10 / 附表 C-1 | E1 干净二分类多预算特征选择对比 | `configs/e1_binary_clean.json` | `python run.py --config configs/e1_binary_clean.json` |
| 表 2-10 / 附表 C-2 | E1 含噪二分类多预算特征选择对比 | `configs/e1_binary_noise.json` | `python run.py --config configs/e1_binary_noise.json` |
| 表 2-11 | E1 分条件 Bootstrap 重复抽样稳定性 | `configs/e1_stability.json` | `python run.py --config configs/e1_stability.json` |
| 表 2-14 / 表 2-15 / 表 2-16 | E2 独立六分类与 E3 特征冗余度分析 | `configs/e2_e3_sixclass.json` | `python run.py --config configs/e2_e3_sixclass.json` |
| 表 2-13 / 表 2-18 | E6 分环境条件切片与二分类向六分类迁移 | `configs/e6_env_slices.json` | `python run.py --config configs/e6_env_slices.json` |
| 表 2-20 | E7 高低海况分组自适应特征选择（干净/含噪） | `configs/e7_seastate_high_low.json` | `python run.py --config configs/e7_seastate_high_low.json` |
| 表 2-21 | E7 四档有效波高含噪工况自适应对比 | `configs/e7_seastate_4level.json` | `python run.py --config configs/e7_seastate_4level.json` |
| 表 2-22 | E8 深度分类器（特征向量 → MLP）对比 | `configs/e8_mlp_classifier.json` | `python run.py --config configs/e8_mlp_classifier.json --device auto` |
| 表 2-24 | E9 共同输入与开源时序模型对比 | `configs/e9_common_input.json` | `python run.py --config configs/e9_common_input.json --device auto` |

> 默认数据集路径为 `data/v3_261202`，可通过 `--data-dir <PATH>` 或环境变量 `RADAR_DATA_DIR` 指定；实验输出默认保存至 `results/runs/`（可通过 `--out-dir <PATH>` 覆盖）。

### 3. 一键运行实验套件与生成图表

```bash
# 运行核心二分类与海况自适应套件（E1 + E6 + E7）
python run.py --suite core --device auto

# 运行完整 E1~E9 套件
python run.py --suite all --device auto

# 重新生成实验对比图（输出至 results/figures/）
python run.py --plot-figures

# 重新生成方法架构流程图 PNG/SVG（输出至 results/figures/）
python run.py --plot-flowcharts
```

### 4. 运行既有 RL 基线框架（MARLFS / GNN-PPO / 传统基线）

`src/` 与 `configs/v16n/` 保留了前期多智能体强化学习（`IRFS` / `MARLFS`）、图指针强化学习（`GNN-PPO`）及统一基线评测模块，可直接调用，例如：

```bash
python src/run_unified_baselines.py --config configs/v16n/unified.toml
python src/run_irfs.py --config configs/v16n/research_baseline.toml
```

---

## 五、开源协议（License）

本项目采用 **[GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE)** 强传染性开源协议发布：

- 任何对本项目的修改、二次开发、分发或通过网络/服务端提供部署调用，均须在相同 **AGPL-3.0** 协议下公开完整对应源代码，并保留原始版权声明与修改说明；
- 如需用于闭源商业集成或非 AGPL 授权场景，请提前联系作者获取书面商业许可。
