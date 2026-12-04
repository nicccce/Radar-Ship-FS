# 2.2.4 海况自适应强化学习特征选择方法

2.2.3 节介绍的可微分特征选择（DFS）借助连续软门松弛与可学习性估计，能够以较低计算代价实现多域雷达特征的端到端联合筛选，在统一静态场景下有效兼顾了特征压缩与冗余抑制。在此基础上，面向更严苛的固定特征预算部署与多变海况自适应识别需求，离散组合优化方向仍有进一步深化与互补的空间：一方面，连续软门松弛以批次统计可学习性作为优化代理，在精确约束离散预算 $|S|=K$ 以及直接对齐特定下游分类器（如逻辑回归或深度多层感知机）的组合识别回报方面仍有提升余地；另一方面，海面有效波高 $H_s$ 与风速 $U$ 的变化会引起海杂波散射特性与各物理域信噪比分布迁移，静态选出的单一特征子集难以在全部海况下同时保持最优，亟需构建能够依据海况上下文动态调整特征组合的自适应决策机制。此外，现有通用强化学习特征选择框架（如扁平式多智能体 MARLFS[27]、交互式扩展 IRFS[28] 以及基于 Actor-Critic 的 GNN-PPO 等）直接迁移至雷达多域特征场景时，仍面临高维联合动作空间探索困难、多智能体信度分配不清及价值网络估计方差较高等共性挑战。

为此，作为对 2.2.3 节连续可微范式的离散化补充与海况自适应拓展，本节将固定预算下的多域雷达特征组合优化形式化为有限时域无放回上下文马尔可夫决策过程（Contextual MDP），在统一的复合识别回报与高效位掩码（Bitmask）缓存评估架构下，提出两套互补的改进强化学习方法：
1. **协同去冗余策略优化（CD-GRPO-FS / SSC-GRPO-FS）**：面向高精度识别与多海况实时部署，采用单智能体共线性-协同感知自回归指针策略、特征级线性调制（FiLM）海况条件编码、无 Critic 组相对策略优化（GRPO）、多盆地生态位自模仿学习（SIL）及策略引导并行留一法（LOO）交换精修；
2. **分层物理域多智能体（HD-MARL-FS / SSC-HD-MARL-FS）**：面向电磁散射物理可解释性与极低冗余需求，依据表 2-7 的七大物理域构建“顶层预算协调—底层物理域注意力通信”双层协作拓扑，引入留一域（Leave-One-Domain-Out, LODO / Owen）反事实信度分配机制，破解合作多智能体搭便车难题。

---

## 2.2.4.1 问题建模与复合回报设计

### （1）固定预算上下文马尔可夫决策过程建模

设经零方差过滤后的有效候选雷达特征全集为 $\mathcal{F} = \{f_0, f_1, \dots, f_{N-1}\}$（对应 2.2.2 节定义，干净版 $N=74$，含噪版 $N=73$）。依据表 2-7 的雷达电磁散射物理机制，$\mathcal{F}$ 被划分为 $M=7$ 个互不相交的物理域子空间 $\mathcal{D}=\{D_1, D_2, \dots, D_7\}$，依次对应时域（D1）、频域（D2）、时频域（D3）、非线性域（D4）、分数阶变换域（D5）、极化统计域（D6）与极化相关域（D7），记特征 $f_i$ 所属物理域映射为 $d(i)\in\{1,\dots,M\}$。给定特征维度预算 $K$（$1 \le K < N$）与海面环境上下文向量 $e \in \mathcal{E}$，最优特征组合选择问题定义为寻求使下游复合识别回报最大化的 $K$ 维离散子集：

$$
S^*(e) = \arg\max_{\substack{S \subseteq \mathcal{F} \\ |S| = K}} R(S, e) \tag{2-12}
$$

由于直接求解式（2-12）需遍历 $\binom{N}{K}$ 个离散组合，属典型 NP-hard 组合优化问题，本文将其建模为有限时域无放回上下文马尔可夫决策过程 $\mathcal{M} = \langle \mathcal{E}, \mathcal{S}, \mathcal{A}, \mathcal{P}, R, K \rangle$：
- **环境上下文 $\mathcal{E}$**：表征当前观测海况工况，核心物理向量为 $e = (H_s, U)$，其中风速由有效波高按海杂波物理耦合关系 $U = 6.35\sqrt{H_s}$ 换算（实际编码时拼接归一化数值与工况指示向量）；在固定全局工况下，上下文 $e$ 退化为常值。
- **状态空间 $\mathcal{S}$**：在 $t = 1, \dots, K$ 的序贯构造过程中，第 $t$ 步决策前的状态由当前已选特征子集 $S_t \subseteq \mathcal{F}$（满足 $|S_t| = t-1$ 且初始 $S_1 = \varnothing$，为书写简明，后文亦用 $S_{g,<t}$ 表示第 $g$ 条轨迹第 $t$ 步前已选集合）及海况上下文 $e$ 共同刻画。
- **动作空间与无放回约束 $\mathcal{A}$**：第 $t$ 步的合法动作集合为尚未入选的候选特征集 $\mathcal{A}(S_t) = \mathcal{F}\setminus S_t$，策略网络对所有已选特征 $i \in S_t$ 置 $-\infty$ 屏蔽，从结构上严格保证无重复采样与精确预算 $|S| = K$。
- **状态转移 $\mathcal{P}$**：确定性集合扩展转移，执行动作 $a_t \in \mathcal{A}(S_t)$ 后更新为 $S_{t+1} = S_t \cup \{a_t\}$；经 $K$ 步采样终止并形成完整候选特征子集 $S = \{a_1, \dots, a_K\}$。
- **稀疏终末回报 $R$**：仅在轨迹终止时评估完整 $K$ 维子集 $S$ 在上下文 $e$ 下的复合识别回报 $R(S, e)$，中间步骤回报均为 0，从而避免局部贪心即时奖励对高阶特征协同组合的误导。

### （2）训练侧多视图统计先验与特征结构刻画

为向策略网络提供稳健的冷启动偏置与结构化感知输入，并严格防范测试集信息泄漏，所有先验统计量均仅在对应训练侧拟合数据上离线提取。对海况工况 $e$ 下的标准化训练特征矩阵，融合四类互补统计视角——互信息（MI）、单因素方差分析 $F$ 统计量（ANOVA F-test）、$L_1$ 正则化逻辑回归系数幅值（L1-Lasso）及极端随机树（ExtraTrees）非线性特征重要性，各自经极差归一化至 $[0,1]$ 后加权构成多视图特征先验向量 $p(e) \in [0,1]^N$：

$$
p_i(e) = 0.25\,\tilde{I}_i(e) + 0.15\,\tilde{F}_i(e) + 0.30\,\tilde{w}_i^{(L_1)}(e) + 0.30\,\tilde{g}_i^{(\mathrm{ET})}(e), \quad i = 0, \dots, N-1 \tag{2-13}
$$

其中 $\tilde{I}_i(e)$、$\tilde{F}_i(e)$、$\tilde{w}_i^{(L_1)}(e)$ 与 $\tilde{g}_i^{(\mathrm{ET})}(e)$ 分别表示第 $i$ 维特征的归一化互信息、方差分析得分、$L_1$ 稀疏回归权重幅值与树集成重要性；记 $\tilde{p}_i(e)$ 为对 $p(e)$ 进一步作 $z$-score 标准化后的先验得分。同时，基于训练数据预计算特征间 Pearson 相关系数矩阵 $R(e) \in [-1,1]^{N\times N}$（对角元素置零，即 $R_{ii}(e)=0$）。对于任意候选子集 $S$（$|S|\ge 2$），定义其子集内平均绝对相关系数（线性冗余度）$\bar{\rho}_S$ 与归一化物理域覆盖熵 $H_{\mathrm{dom}}(S)$ 分别为：

$$
\bar{\rho}_S = \frac{2}{|S|(|S|-1)} \sum_{\substack{i < j \\ f_i, f_j \in S}} |R_{ij}(e)| \tag{2-14}
$$

$$
H_{\mathrm{dom}}(S) = -\frac{1}{\ln M} \sum_{m : c_m(S) > 0} \frac{c_m(S)}{|S|} \ln \frac{c_m(S)}{|S|} \tag{2-15}
$$

式中 $c_m(S) = |\{f_i \in S \mid d(i) = m\}|$ 表示子集 $S$ 在第 $m$ 个物理域内所选特征的数量。$H_{\mathrm{dom}}(S) \in [0,1]$ 越接近 1，表明所选特征在七大物理域上的分布越均衡。

### （3）复合识别回报函数与并行位掩码评估

在海面雷达目标识别任务中，若对子集冗余度施加无下限的强线性惩罚，易迫使策略牺牲关键强判别特征以换取极端低相关性，压低识别精度上限；反之若缺乏冗余约束，则易导致高共线性特征扎堆。为此，对应图 2-9 与图 2-10 中位掩码缓存并行评估模块的回报计算，本文构造带 Hinge 软冗余约束的多目标复合识别回报函数：

$$
R(S, e) = \mathrm{Acc}(S, e) + 0.55\,\mathrm{BAcc}(S, e) + \lambda_{\mathrm{auc}}\,\mathrm{AUC}(S, e) - \lambda_r \max\big(0,\, \bar{\rho}_S - 0.22\big) - 0.008\,\bar{\rho}_S + \lambda_h\,H_{\mathrm{dom}}(S) \tag{2-16}
$$

式中：$\mathrm{Acc}(S,e)$、$\mathrm{BAcc}(S,e)$ 与 $\mathrm{AUC}(S,e)$ 分别对应下游分类器在子集 $S$ 上的分类准确率、平衡准确率与受试者工作特征曲线下面积（ROC-AUC）；$\bar{\rho}_S$ 为式（2-14）定义的子集平均绝对相关系数，通过 Hinge 软约束项 $\max(0, \bar{\rho}_S - 0.22)$ 将冗余有效压制在 $0.22$ 以下，同时配合微小线性项 $-0.008\,\bar{\rho}_S$ 在高精度平局时优先选择更低冗余子集；$H_{\mathrm{dom}}(S)$ 为式（2-15）定义的归一化物理域覆盖熵。标准评估配置下取 $\lambda_{\mathrm{auc}} = 0.25$、$\lambda_r = 0.35$、$\lambda_h = 0.012$。

在工程评估协议与加速实现上，环境评估模块采用两项核心机制：
1. **严格训练侧隔离与分类器对齐接口**：特征选择阶段严格遵循训练侧拟合原则，标准化器（`StandardScaler`）及下游分类器仅拟合训练侧数据；主协议采用与 2.2.3 节一致的 $L_2$ 正则化逻辑回归（$C=1.0$，L-BFGS 求解器）作为反馈评估器。针对深度非线性分类器（如多层感知机 MLP）对齐任务，进一步采用训练侧分层 3 折交叉验证（3-Fold Out-of-Fold）批并行评估器，利用等价的纯 cuDNN 分组一维卷积 `Conv1d(groups = 3B)` 在单次 GPU 运算中同时完成 $B$ 个候选子集共 $3B$ 个独立 MLP 的训练与验证，彻底杜绝测试集泄漏并显著提升搜索吞吐。
2. **$O(1)$ 位掩码哈希缓存与多线程并发**：将任意无序子集 $S$ 映射为唯一整型位掩码 $m(S) = \sum_{i \in S} 2^i$ 作为哈希表主键，实现 $O(1)$ 查表去重；对批次中未命中的新子集通过多线程池并发评估，大幅压缩强化学习采样与局部精修的重复计算开销。

---

## 2.2.4.2 协同去冗余策略优化（CD-GRPO-FS / SSC-GRPO-FS）

本节提出主力单智能体方法——**协同去冗余策略优化（CD-GRPO-FS）**及其海况条件自适应扩展 **SSC-GRPO-FS**。如图 2-9 所示，整体架构由三大闭环阶段构成：**阶段 ① 特征先验与海况编码**（离线多视图先验提取与海况条件 FiLM 调制）、**阶段 ② 协同去冗余自回归指针策略 $\pi_\theta(S \mid e)$**（动态共线性与域饱和感知、海况调制低秩特征协同矩阵、上下文指针打分与无放回自回归组采样）以及**阶段 ③ GRPO 优化与局部精修**（位掩码缓存并行评估、无 Critic 组相对策略优化、生态位精英归档自模仿与并行 LOO 交换精修）。

![图 2-9 CD-GRPO-FS / SSC-GRPO-FS 总体架构图](../results/figures/fig_method1_cd_ssc_grpo_fs.png)

*图 2-9 CD-GRPO-FS / SSC-GRPO-FS 总体架构图*

### （1）海况条件编码与 FiLM 调制

对应图 2-9 阶段 ① 中的“海况条件 FiLM 调制（SSC）”与阶段 ② 中的“低秩特征协同矩阵”，为使单一策略网络联合掌握多海况条件下的最优特征组合规律，并在部署推理期按实时海况零重训切换特征子集，本文引入特征级线性调制（FiLM）[31] 条件编码分支。给定海况物理向量 $e = (H_s, U)$（风速由有效波高换算 $U = 6.35\sqrt{H_s}$，实现中与工况指示编码拼接为 $d_e$ 维输入），首先经双层 SiLU 条件编码器映射为紧凑隐表征 $z_e \in \mathbb{R}^{32}$：

$$
z_e = \mathrm{ConditionEncoder}(e) = \mathrm{SiLU}\Big(W_{c2}\,\mathrm{SiLU}\big(W_{c1} e + b_{c1}\big) + b_{c2}\Big) \in \mathbb{R}^{32} \tag{2-17}
$$

随后，四个独立的 FiLM 线性调制头由 $z_e$ 实时生成四组海况条件参数：特征偏置 $\beta_{\mathrm{feat}}(z_e) \in \mathbb{R}^N$、物理域偏置 $\beta_{\mathrm{dom}}(z_e) \in \mathbb{R}^M$、动态相关抑制权重 $\lambda_{\mathrm{corr}}(z_e) \in \mathbb{R}_+$ 及低秩协同门控 $g_{\mathrm{syn}}(z_e) \in \mathbb{R}^r$：

$$
\begin{aligned}
\beta_{\mathrm{feat}}(z_e) &= W_f z_e + b_f, & \beta_{\mathrm{dom}}(z_e) &= W_d z_e + b_d \\
\lambda_{\mathrm{corr}}(z_e) &= \mathrm{softplus}\big(\lambda_0 + w_c^\top z_e\big), & g_{\mathrm{syn}}(z_e) &= W_s z_e + b_s
\end{aligned} \tag{2-18}
$$

在此基础上，为显式捕获雷达跨物理域特征之间的高阶非线性互补关系，构造由海况门控 $g_{\mathrm{syn}}(z_e)$ 调制的对称低秩特征协同矩阵 $S_{\mathrm{syn}}(z_e) \in \mathbb{R}^{N \times N}$（嵌入矩阵 $U, V \in \mathbb{R}^{N \times r}$，秩 $r=8$），并计算第 $t$ 步候选特征 $i$ 相对已选子集 $S_t$ 的平均协同互补得分 $\bar{s}_i(S_t, z_e)$：

$$
U_e = U \odot \big(\mathbf{1} + 0.5\tanh g_{\mathrm{syn}}(z_e)\big), \qquad S_{\mathrm{syn}}(z_e) = \frac{U_e V^\top + V U_e^\top}{\sqrt{r}} \odot (\mathbf{1} - \mathbf{I}_N) \tag{2-19}
$$

$$
\bar{s}_i(S_t, z_e) = \frac{1}{|S_t|} \sum_{j \in S_t} S_{\mathrm{syn}, ij}(z_e) \tag{2-20}
$$

（初始步 $S_1 = \varnothing$ 时置 $\bar{s}_i = 0$）。当面向单一全局工况执行固定特征选择时，移除海况条件编码分支并将上述条件偏置与门控置零，策略网络即平滑退化为非条件主力版本 **CD-GRPO-FS**。

### （2）自回归指针策略 Logits 融合与无放回组采样

对应图 2-9 阶段 ② 中的“上下文指针打分网络”与“无放回自回归组采样（$t = 1 \to K$）”。在第 $t$ 步构造子集时，网络提取每维候选特征的动态状态统计量——与已选集合的最大绝对相关 $\max_{j \in S_t}|R_{ij}(e)|$、平均绝对相关、所属物理域当前已选占比 $r_{d(i)} = c_{d(i)} / K$、高阶协同得分 $\bar{s}_i(S_t, z_e)$ 及采样进度——并与静态先验、物理域独热编码及海况投影向量拼接，送入三层 SiLU 上下文网络输出非线性修正量 $\Delta_{\mathrm{ctx}}(i, S_t, z_e)$。由此，第 $t$ 步未入选候选特征 $i \notin S_t$ 的综合指针打分（Logits）定义为：

$$
\begin{aligned}
\ell_t(i \mid S_t, e) &= \ell_{\mathrm{base}, i} + w_p\,\tilde{p}_i(e) + \beta_{\mathrm{feat}, i}(z_e) + \beta_{\mathrm{dom}, d(i)}(z_e) + \Delta_{\mathrm{ctx}}(i, S_t, z_e) \\
&\quad + \gamma_s\,\bar{s}_i(S_t, z_e) - \lambda_{\mathrm{corr}}(z_e)\max_{j \in S_t}|R_{ij}(e)| - \lambda_{\mathrm{dom}}\,r_{d(i)}
\end{aligned} \tag{2-21}
$$

式中 $\ell_{\mathrm{base}, i}$ 为可学习共享基础亲和度，$\tilde{p}_i(e)$ 为归一化多视图先验（融合 MI、F-test、L1 与 ExtraTrees），$\gamma_s$ 为协同增益系数，$\lambda_{\mathrm{dom}} > 0$（实现中经 $\mathrm{softplus}$ 参数化以保持非负）为物理域饱和抑制系数；对所有已选特征 $i \in S_t$ 置 $-\infty$ 屏蔽，以确保严格无放回采样。

在温度系数 $\tau_t$ 控制下，策略每轮对每个海况工况并行执行 $G$ 条长度为 $K$ 的无放回自回归采样，并累积各步条件对数概率得到整条轨迹的对数概率：

$$
a_t \sim \mathrm{Categorical}\big(\mathrm{Softmax}(\ell_t / \tau_t)\big), \qquad \log \pi_\theta(S_g \mid e) = \sum_{t=1}^{K} \log \pi_\theta(a_{g, t} \mid S_{g, <t}, e) \tag{2-22}
$$

为兼顾全局探索与精细收敛并跳出早熟局部最优，采样温度采用**双周期余弦退火重启调度**（记总迭代轮数为 $T$，半程分割点 $T_h = \lfloor T/2 \rfloor$）：

$$
\tau_{\mathrm{iter}} = \begin{cases}
\tau_{\min}^{(1)} + \dfrac{\tau_{\max}^{(1)} - \tau_{\min}^{(1)}}{2}\left(1 + \cos\left(\pi \dfrac{\mathrm{iter}-1}{T_h - 1}\right)\right), & 1 \le \mathrm{iter} \le T_h \\[10pt]
\tau_{\min}^{(2)} + \dfrac{\tau_{\max}^{(2)} - \tau_{\min}^{(2)}}{2}\left(1 + \cos\left(\pi \dfrac{\mathrm{iter}-T_h-1}{T - T_h - 1}\right)\right), & T_h < \mathrm{iter} \le T
\end{cases} \tag{2-23}
$$

迭代中段的温度重启能够促使策略基于前半程已学得的协同矩阵 $S_{\mathrm{syn}}$ 探索全新的高回报特征组合盆地。

### （3）无 Critic 组相对优势（GRPO）与多盆地生态位自模仿

对应图 2-9 阶段 ③ 中的“GRPO 策略优化”与“生态位精英归档”。在离散特征组合搜索中，状态空间规模庞大且终末回报非光滑，传统 PPO[29] 依赖独立 Critic 价值网络估计状态基线，极易引入高方差价值偏差。借鉴无 Critic 组相对策略优化（GRPO）[30]，本文对旧策略 $\pi_{\theta_{\mathrm{old}}}$ 在同一海况工况 $e$ 下采样得到的 $G$ 条轨迹回报 $\{R_g^{(e)}\}_{g=1}^G$ 直接执行组内标准化，构造零基线偏差的组相对优势 $A_g^{(e)}$ 及轨迹级重要性采样比率 $r_g(\theta)$：

$$
A_g^{(e)} = \frac{R_g^{(e)} - \mu_G^{(e)}}{\sigma_G^{(e)} + \epsilon}, \qquad r_g(\theta) = \exp\Big(\log \pi_\theta(S_g \mid e) - \log \pi_{\theta_{\mathrm{old}}}(S_g \mid e)\Big) \tag{2-24}
$$

式中 $\mu_G^{(e)}$ 与 $\sigma_G^{(e)}$ 分别为同工况组内回报均值与标准差，$\epsilon = 10^{-5}$ 为数值稳定项（实现中对对数比率截断于 $[-6, 6]$ 以防止梯度溢出）。对应的截断策略优化损失为：

$$
\mathcal{L}_{\mathrm{GRPO}}^{\mathrm{clip}}(\theta) = -\frac{1}{G} \sum_{g=1}^{G} \min\Big(r_g(\theta)\,A_g^{(e)},\; \mathrm{clip}\big(r_g(\theta),\, 1-\varepsilon,\, 1+\varepsilon\big)\,A_g^{(e)}\Big) \tag{2-25}
$$

其中 $\varepsilon = 0.2$ 为信任域裁剪阈值。为在在线策略更新中保留高回报稀疏精英并避免单一精英引发模式坍塌，针对各工况维护**多盆地生态位精英归档 $\mathcal{A}_{\mathrm{elite}}$**：按回报降序贪心筛选彼此满足 $\mathrm{Jaccard}(S_a, S_b) = |S_a \cap S_b| / |S_a \cup S_b| \le 0.72$ 的代表性精英子集，保留多个结构互补的最优盆地。进一步结合自模仿学习（SIL）[32]（更新前对各无序子集 $S^*$ 施加随机排列以消除序列顺序偏置）与策略熵正则 $\mathcal{H}(\pi_\theta)$，联合最小化总优化目标：

$$
\mathcal{L}_{\mathrm{SIL}}(\mathcal{A}_{\mathrm{elite}}) = -\frac{1}{|\mathcal{A}_{\mathrm{elite}}|} \sum_{S^* \in \mathcal{A}_{\mathrm{elite}}} \frac{1}{K} \log \pi_\theta(S^* \mid e) \tag{2-26}
$$

$$
\mathcal{L}(\theta) = \mathcal{L}_{\mathrm{GRPO}}^{\mathrm{clip}}(\theta) + \alpha\,\mathcal{L}_{\mathrm{SIL}}(\mathcal{A}_{\mathrm{elite}}) - \beta\,\mathcal{H}(\pi_\theta) \tag{2-27}
$$

在多海况联合训练（SSC-GRPO-FS）中，对全部训练海况工况 $e \in \mathcal{E}_{\mathrm{train}}$ 取式（2-27）的均值联合反向传播，每轮执行 $E_{\mathrm{ppo}} = 3$ 次 Adam 更新并辅以范数上限为 2.0 的梯度裁剪。

### （4）策略引导并行 LOO 局部交换精修

对应图 2-9 阶段 ③ 中的“并行 LOO 精修”及底部橙色虚线反馈闭环：强化学习负责全局搜索与盆地定位，而精细邻域寻优交由策略引导的并行留一法（Leave-One-Out, LOO）交换模块完成。每隔 $I_{\mathrm{swap}} = 6$ 轮（以及半程与终段），对精英归档子集 $S$ 执行三步精修：
1. **并行 LOO 弱位诊断**：并发评估全部 $K$ 个单特征消融子集 $\{S \setminus \{f_p\}\}_{p=1}^K$，按边际回报降幅 $\delta_p = R(S, e) - R(S \setminus \{f_p\}, e)$ 升序识别最弱特征位；
2. **策略-协同候选排序**：固定保留子集 $S_{\mathrm{kept}}$，依据策略网络已学得的条件亲和度 $\hat{\ell}_f(e)$ 与协同矩阵 $S_{\mathrm{syn}}(z_e)$，对全部未入选特征 $f \in \mathcal{F}\setminus S$ 按式（2-28）降序筛选高潜力替换候选：
   $$
   \mathrm{score}(f \mid S_{\mathrm{kept}}, e) = \hat{\ell}_f(e) + \eta_s\,\bar{s}_f(S_{\mathrm{kept}}, z_e) - \eta_r \max_{j \in S_{\mathrm{kept}}} |R_{fj}(e)| + \eta_p\,p_f(e) \tag{2-28}
   $$
3. **1-Swap 精准替换与 2-Swap 跳鞍点**：常规周期执行 1-Swap 并行替换；在迭代半程 $T_h$ 与终段 $T$，对多样化生态位精英进一步执行 **2-Swap 联合块交换**——同时剔除贡献最弱的成对特征位，并从式（2-28）头部候选中过滤 $|R_{a_1, a_2}(e)| > 0.78$ 的高相关冗余对后并行测试互补特征对，有效跨越单点替换局部鞍点。精修获得的更优子集实时回写 $\mathcal{A}_{\mathrm{elite}}$，并在下一轮借由 $\mathcal{L}_{\mathrm{SIL}}$ 蒸馏回策略网络，构成“策略全局引导 $\leftrightarrow$ 局部精修反哺”双向闭环。

CD-GRPO-FS / SSC-GRPO-FS 的完整训练与推理流程见算法 4。

**算法 4　CD-GRPO-FS / SSC-GRPO-FS 特征选择流程**

| 行号 | 伪代码 |
| :---: | :--- |
| **输入** | 各海况训练数据集及评估器 $\{(\mathcal{D}_{\mathrm{tr}}^{(e)}, \mathrm{Eval}_e)\}_{e \in \mathcal{E}_{\mathrm{train}}}$，海况向量 $\{e\}$，物理域映射 $d(\cdot)$，特征预算 $K$，总轮数 $T$，组规模 $G$，超参数 $(\eta, \varepsilon, \alpha, \beta, I_{\mathrm{swap}})$ |
| 1 | 对各 $e \in \mathcal{E}_{\mathrm{train}}$ 在训练侧离线提取多视图先验 $p(e)$ 与相关矩阵 $R(e)$；初始化策略参数 $\theta$ 与空精英归档 $\mathcal{A}_{\mathrm{elite}}(e) \leftarrow \varnothing$ |
| 2 | **for** $\mathrm{iter} = 1$ **to** $T$ **do** |
| 3 | &emsp;按式（2-23）更新双周期余弦采样温度 $\tau_{\mathrm{iter}}$ |
| 4 | &emsp;**for** 每个海况工况 $e \in \mathcal{E}_{\mathrm{train}}$ **do** |
| 5 | &emsp;&emsp;经式（2-17）～（2-22）无放回并行采样 $G$ 条轨迹 $\{S_g^{(e)}\}_{g=1}^G$，记录旧策略对数概率 $\log\pi_{\theta_{\mathrm{old}}}(S_g^{(e)}\mid e)$ |
| 6 | &emsp;&emsp;经 Bitmask 缓存多线程并行计算复合回报 $R(S_g^{(e)}, e)$（式（2-16）），更新归档 $\mathcal{A}_{\mathrm{elite}}(e)$ |
| 7 | &emsp;&emsp;按式（2-24）计算海况组内相对优势 $A_g^{(e)}$；按 $\mathrm{Jaccard}\le 0.72$ 抽取多样化生态位精英并随机置换序列 |
| 8 | &emsp;**end for** |
| 9 | &emsp;**for** $u = 1$ **to** $E_{\mathrm{ppo}}$ **do** |
| 10 | &emsp;&emsp;按式（2-25）～（2-27）计算多海况联合损失 $\mathcal{L}(\theta)$，执行梯度裁剪（$\|\nabla\|_2 \le 2.0$）与 Adam 参数更新 |
| 11 | &emsp;**end for** |
| 12 | &emsp;**if** $\mathrm{iter} \bmod I_{\mathrm{swap}} = 0$ **then** 对最优精英按式（2-28）执行并行 LOO 1-Swap 精修并回写 $\mathcal{A}_{\mathrm{elite}}$ |
| 13 | &emsp;**if** $\mathrm{iter} \in \{\lfloor T/2 \rfloor, T\}$ **then** 对 Top 生态位精英执行 LOO 2-Swap 联合块交换与终段抛光并回写 $\mathcal{A}_{\mathrm{elite}}$ |
| 14 | **end for** |
| **输出** | 训练完成的条件策略网络 $\pi_{\theta^*}(S \mid e)$ 与各工况最优 $K$ 维低冗余特征子集 $S^*(e)$（部署期按实时海况 $e$ 零重训切换） |

---

## 2.2.4.3 分层物理域多智能体（HD-MARL-FS / SSC-HD-MARL-FS）

尽管单智能体指针策略 CD-GRPO-FS 能够全局权衡所有候选特征，但在雷达物理机理分析与极低冗余约束场景下，显式建构跨物理域的预算配额分配与域间协作机制具有更强的可解释性与结构化去冗余优势。针对传统 MARLFS[27] 为全部 $N$ 个特征各建独立智能体导致的维度灾难与信度崩塌问题，本节提出**分层物理域多智能体方法（HD-MARL-FS）**及其海况自适应扩展 **SSC-HD-MARL-FS**。如图 2-10 所示，整体架构由三大闭环阶段构成：**阶段 ① 特征先验与物理域解耦**、**阶段 ② 分层协同与跨物理域注意力通信**（顶层预算协调智能体 $\pi_\phi$ + 底层七大物理域注意力智能体 $\{\pi_{\psi_m}\}_{m=1}^7$）以及**阶段 ③ 反事实信度与协同精修**（联合子集评估、LODO / Owen 反事实信度分配、生态位精英反解自模仿与跨物理域 LOO 精修）。

![图 2-10 HD-MARL-FS / SSC-HD-MARL-FS 总体架构图](../results/figures/fig_method2_hd_marl_fs.png)

*图 2-10 HD-MARL-FS / SSC-HD-MARL-FS 总体架构图*

### （1）面向雷达散射机理的七大物理域解耦

对应图 2-10 阶段 ① 中的“海况工况与域先验解耦”。依据表 2-7 中 75 维特征的电磁散射物理归属，将全部有效特征自然解耦为 $M=7$ 个物理域子空间 $\mathcal{F}_m = \{f_i \in \mathcal{F} \mid d(i)=m\}$，各域容量记为 $C_m = |\mathcal{F}_m|$（干净版对应容量依次为 20、11、7、7、2、15、12；含噪版时域因索引 12 零方差容量为 19）。统计各域前两强特征的平均先验得分 $p_m = \frac{1}{\min(2, C_m)} \sum_{j=1}^{\min(2, C_m)} p_{(j)}^{(m)}$ 作为域级冷启动先验。由此，原本 $N$ 个智能体无序博弈的扁平拓扑被重构为**“1 个顶层物理域预算协调智能体 $\pi_\phi$ + 7 个底层物理域注意力智能体 $\{\pi_{\psi_m}\}_{m=1}^7$”**的层次化协作多智能体系统，大幅压缩了单智能体动作空间规模并显式保留了雷达电磁散射物理结构。

### （2）顶层预算协调与底层跨物理域共享注意力通信

对应图 2-10 阶段 ② 的双层协同决策架构，每条轨迹按“顶层配额分配 $\rightarrow$ 底层共享注意力通信采样 $\rightarrow$ 联合子集拼接”流程协同生成 $K$ 维特征组合：

1. **顶层物理域预算协调智能体 $\pi_\phi$**：在 $K$ 步配额分配中，结合由域先验 $p_m$ 初始化的可学习域偏好打分 $\ell_{\mathrm{dom}, m}$ 与饱和衰减项逐域分配预算配额，同时引入容量上限硬掩码防止超额分配：
   $$
   s_m = \frac{\ell_{\mathrm{dom}, m} - \mathrm{softplus}(\lambda_{\mathrm{sat}})\,c_m}{\tau_t}, \qquad \text{若 } c_m \ge C_m \text{ 则 } s_m = -\infty \tag{2-29}
   $$
   式中 $c_m$ 为当前已分配给第 $m$ 个物理域的配额计数，$\lambda_{\mathrm{sat}}$ 为可学习饱和衰减系数。经 $K$ 步自回归采样后，输出满足严格容量与总预算约束的整数配额向量 $\mathbf{k} = (k_1, \dots, k_7)$，恒满足 $\sum_{m=1}^{7} k_m = K$，并分发至底层七大物理域智能体。

2. **底层注意力通信物理域智能体 $\{\pi_{\psi_m}\}_{m=1}^7$**：为避免各域智能体独立盲选导致跨物理域强相关特征重复入选，本文构建**共享跨物理域注意力总线**，维护全局可学习特征键矩阵 $K_{\mathrm{global}} \in \mathbb{R}^{N \times d_c}$（通信维度 $d_c = 8$）；各物理域智能体 $m$ 分别持有本地亲和度 $\ell_{m} \in \mathbb{R}^{C_m}$、本地查询矩阵 $Q_m \in \mathbb{R}^{C_m \times d_c}$、通信增益标量 $\gamma_m$ 与跨域相关抑制参数 $\lambda_m$。当第 $m$ 个物理域智能体执行域内特征采样时，实时观测前置已选全局上下文 $S_{<m}$（包含前置域智能体及本域前序步骤已入选特征），基于共享全局键均值上下文 $\bar{k}(S_{<m})$ 计算“本地亲和度 + 注意力跨域协同 $-$ 跨域最大相关抑制”步进打分：
   $$
   \bar{k}(S_{<m}) = \frac{1}{|S_{<m}|} \sum_{j \in S_{<m}} K_{\mathrm{global}, j} \tag{2-30}
   $$
   $$
   \ell_m(i \mid S_{<m}) = \ell_{m, i} + \gamma_m\,\frac{Q_{m, i} \cdot \bar{k}(S_{<m})}{\sqrt{d_c}} - \mathrm{softplus}(\lambda_m) \max_{j \in S_{<m}} |R_{ij}| \tag{2-31}
   $$
   将本域已选特征屏蔽为 $-\infty$ 后按温度 $\tau_t$ 无放回采样 $k_m$ 维特征 $S_{g,m}$，最终七域结果拼接形成联合子集 $S_g = \bigcup_{m=1}^{7} S_{g, m}$。

### （3）LODO / Owen 反事实信度分配与双层同步优化

对应图 2-10 阶段 ③ 中的“LODO 反事实信度”、“双层策略更新”与“生态位精英归档”。在合作式多智能体强化学习中，若直接将团队联合回报 $R_{\mathrm{joint}}(S_g)$ 等权分配给全部 7 个物理域智能体，贡献微弱甚至引入噪声的物理域会因其他强域的高贡献而“搭便车”。借鉴合作博弈论中面向先验联盟结构的 Owen 值思想[33]，本文设计**留一域反事实信度分配（Leave-One-Domain-Out, LODO）**：在每轮采样的 $G$ 条合作轨迹中聚焦回报排名前 4 的精英合作样本 $\mathcal{G}_{\mathrm{top}}$，逐域移除第 $m$ 个物理域子集 $S_{g,m}$（当 $k_{g,m}>0$ 且 $S_g \setminus S_{g,m} \neq \varnothing$ 时），计算该域的反事实边际贡献 $\Delta_{g,m}$ 与混合个体回报 $r_{g,m}$：

$$
\Delta_{g, m} = R_{\mathrm{joint}}(S_g) - R\big(S_g \setminus S_{g, m}\big), \qquad r_{g, m} = 0.6\,R_{\mathrm{joint}}(S_g) + 0.4\,\Delta_{g, m} \tag{2-32}
$$

（其余非 Top-4 或未激活样本取 $r_{g,m} = R_{\mathrm{joint}}(S_g)$）。随后，顶层预算协调智能体与底层七大物理域智能体分别执行组内与域内标准化优势估计：

$$
A_g^{\mathrm{coord}} = \frac{R_{\mathrm{joint}}(S_g) - \mu_G}{\sigma_G + \epsilon}, \qquad A_{g, m} = \frac{r_{g, m} - \mu_{G, m}}{\sigma_{G, m} + \epsilon} \tag{2-33}
$$

式中 $\mu_G, \sigma_G$ 为组内联合回报的均值与标准差，$\mu_{G,m}, \sigma_{G,m}$ 为第 $m$ 个域智能体组内混合回报的均值与标准差。对应顶层与底层策略梯度损失为 $\mathcal{L}_{\mathrm{coord}}(\phi) = -\frac{1}{G}\sum_{g=1}^G A_g^{\mathrm{coord}}\log\pi_\phi(\mathbf{k}_g)$ 与 $\mathcal{L}_{\mathrm{agents}}(\{\psi_m\}, K_{\mathrm{global}}) = -\frac{1}{G}\sum_{g=1}^G \sum_{m:k_{g,m}>0} A_{g,m}\log\pi_{\psi_m}(S_{g,m} \mid S_{g,<m})$。同时，从 $\mathrm{Jaccard}\le 0.75$ 生态位精英归档 $\mathcal{A}_{\mathrm{elite}}$ 中抽取代表性全局子集 $S^*$，反向解析为目标物理域配额 $\mathbf{k}^*$ 与各域动作 $\{S_m^*\}_{m=1}^7$ 构造双层自模仿损失 $\mathcal{L}_{\mathrm{SIL}}(\mathbf{k}^*, \{S_m^*\})$，联合最小化总损失：

$$
\mathcal{L}\big(\phi, \{\psi_m\}, K_{\mathrm{global}}\big) = \frac{1}{K}\Big(\mathcal{L}_{\mathrm{coord}}(\phi) + \mathcal{L}_{\mathrm{agents}}\big(\{\psi_m\}, K_{\mathrm{global}}\big)\Big) + \alpha\,\mathcal{L}_{\mathrm{SIL}}\big(\mathbf{k}^*, \{S_m^*\}\big) \tag{2-34}
$$

此外，每 6 轮迭代及终段执行**跨物理域协同 LOO 精修**：并行 LOO 消融定位最弱特征位，汇总全部 7 个物理域智能体的本地亲和度、统计先验与最大相关惩罚筛选跨物理域替换候选，突破单域局部最优并将优解回写归档 $\mathcal{A}_{\mathrm{elite}}$。在海况自适应扩展版本 **SSC-HD-MARL-FS** 中，依据观测海况路由向量 $e = (H_s, U)$ 分别适配各海况工况下的物理域预算配额与跨域注意力协作策略，使七大物理域在不同海况下的动态迁移规律具有高度可解释性。完整流程见算法 5。

**算法 5　HD-MARL-FS / SSC-HD-MARL-FS 特征选择流程**

| 行号 | 伪代码 |
| :---: | :--- |
| **输入** | 训练数据及评估器 $\mathrm{Eval}_e$，七大物理域划分 $\{\mathcal{F}_m\}_{m=1}^7$ 与容量 $\{C_m\}$，特征预算 $K$，总轮数 $T$，组规模 $G$，通信维度 $d_c$ |
| 1 | 离线提取多视图先验 $p(e)$、各域 Top-2 先验 $p_m$ 与相关矩阵 $R(e)$；初始化顶层协调智能体 $\pi_\phi$、七域注意力智能体 $\{\pi_{\psi_m}\}_{m=1}^7$、共享键矩阵 $K_{\mathrm{global}}$ 及精英归档 $\mathcal{A}_{\mathrm{elite}}$ |
| 2 | **for** $\mathrm{iter} = 1$ **to** $T$ **do** |
| 3 | &emsp;按双周期余弦调度更新采样温度 $\tau_{\mathrm{iter}}$ |
| 4 | &emsp;**for** $g = 1$ **to** $G$ **do** |
| 5 | &emsp;&emsp;顶层协调智能体 $\pi_\phi$ 按式（2-29）自回归分配 $K$ 步，输出配额向量 $\mathbf{k}_g = (k_{g,1},\dots,k_{g,7})$ |
| 6 | &emsp;&emsp;初始化全局上下文 $S_{g,<1} \leftarrow \varnothing$；**for** $m = 1$ **to** $7$ **do** 底层智能体 $\pi_{\psi_m}$ 按式（2-30）～（2-31）读取共享键 $K_{\mathrm{global}}$ 无放回采样 $k_{g,m}$ 维特征 $S_{g,m}$，更新 $S_{g,<m+1} \leftarrow S_{g,<m} \cup S_{g,m}$ **end for** |
| 7 | &emsp;**end for** |
| 8 | &emsp;经 Bitmask 缓存并行评估 $G$ 个联合子集 $S_g = \bigcup_{m=1}^7 S_{g,m}$ 得 $R_{\mathrm{joint}}(S_g)$，更新归档 $\mathcal{A}_{\mathrm{elite}}$ |
| 9 | &emsp;选取组内 Top-4 精英合作轨迹，按式（2-32）并行执行 LODO 反事实域消融计算 $\Delta_{g,m}$ 与混合个体回报 $r_{g,m}$ |
| 10 | &emsp;按式（2-33）计算顶层优势 $A_g^{\mathrm{coord}}$ 与底层优势 $A_{g,m}$；抽取 $\mathrm{Jaccard}\le 0.75$ 精英反解为 $(\mathbf{k}^*, \{S_m^*\})$，按式（2-34）同步更新 $(\phi, \{\psi_m\}, K_{\mathrm{global}})$ |
| 11 | &emsp;**if** $\mathrm{iter} \bmod 6 = 0$ **or** $\mathrm{iter} = T$ **then** 执行跨物理域并行 LOO 精修并回写归档 $\mathcal{A}_{\mathrm{elite}}$ |
| 12 | **end for** |
| **输出** | 满足严格总预算 $|S^*|=K$ 且跨物理域低冗余的最优特征组合 $S^*(e)$ 及对应七域配额向量 $\mathbf{k}^*(e)$ |

---

## 2.2.4.4 超参数配置、复杂度分析与方法对比

### （1）超参数配置

为保证实验可复现性并与 2.2.3 节表 2-8 保持规范一致，表 2-9 汇总了两套强化学习特征选择方法在基准仿真数据集上的核心网络结构与优化超参数配置。

**表 2-9 强化学习特征选择方法超参数配置**

| 配置类别 | 配置项 | CD-GRPO-FS | SSC-GRPO-FS | HD-MARL-FS / SSC-HD-MARL-FS |
| :--- | :--- | :--- | :--- | :--- |
| **网络结构** | 策略隐层 / 潜表征维度 | 上下文网 `in→56→28→1` (SiLU) | 条件编码 `d_e→32→32`；上下文网 `56→28→1` | 顶层协调 + 7 域智能体；共享通信维 $d_c=8$ |
| **网络结构** | 高阶协同 / 调制模块 | 对称低秩协同矩阵秩 $r=8$ | 低秩协同 $r=8$ + 4 组 FiLM 条件头 | 全局共享键 $K_{\mathrm{global}}\in\mathbb{R}^{N\times 8}$ + 域查询 $Q_m$ |
| **回报函数** | 识别与冗余权重 | $\lambda_{\mathrm{auc}}=0.25,\,\lambda_r=0.35,\,\lambda_h=0.012$，Hinge 阈值 $0.22$ | 同左（各海况独立评估器） | 同左（联合回报 0.6 + LODO 边际贡献 0.4） |
| **采样与优化** | 迭代轮数 $T$ / 组规模 $G$ | $T=38$，$G=22$（跨预算课程热启动） | $T=32\sim 34$，$G=20\sim 22$（多海况联合） | $T=24\sim 30$，$G=14\sim 16$ |
| **采样与优化** | 优化器 / 学习率 / 梯度裁剪 | Adam / $0.038$ / $\|\nabla\|_2 \le 2.0$ | Adam / $0.032$ / $\|\nabla\|_2 \le 2.0$ | Adam / $0.045$ / $\|\nabla\|_2 \le 2.0$ |
| **采样与优化** | 策略更新 / 裁剪 / 温度调度 | $E_{\mathrm{ppo}}=3$，$\varepsilon=0.2$，双周期余弦重启 | $E_{\mathrm{ppo}}=3$，$\varepsilon=0.2$，双周期余弦重启 | 双层同步更新，双周期余弦重启 |
| **正则与归档** | 自模仿 $\alpha$ / 熵系数 $\beta$ / 生态位阈值 | $\alpha=0.20$，$\beta=0.014$，$\mathrm{Jaccard}\le 0.72$ | $\alpha=0.22$，$\beta=0.012$，$\mathrm{Jaccard}\le 0.72$ | $\alpha=0.22$，$\mathrm{Jaccard}\le 0.75$ |
| **局部精修** | LOO 交换周期与策略 | 每 6 轮 1-Swap；半程及终段 2-Swap（$|R|\le 0.78$） | 每 6 轮及终段条件 LOO 1-Swap | 每 6 轮及终段跨物理域协同 LOO 交换 |

### （2）计算复杂度与工程部署效率分析

从算法时间复杂度与硬件部署特性两方面分析本节方法的可行性：
1. **策略网络前向与采样复杂度**：在 CD-GRPO-FS / SSC-GRPO-FS 中，单轮采样 $G$ 条长度 $K$ 的特征轨迹，核心开销为步进相关性与低秩协同矩阵乘积，复杂度为 $O(G K N^2)$；在 HD-MARL-FS 中，顶层分配与底层域内注意力通信的复杂度为 $O(G K d_c N)$。鉴于雷达手工特征维数 $N \approx 75$、$K \le 37$、$G \le 24$，单轮神经网络前向与反向传播在普通 CPU 上仅需数毫秒，远低于下游分类器评估耗时。
2. **环境反馈评估与缓存加速**：设单次下游分类器拟合与验证耗时为 $T_{\mathrm{eval}}$。暴力枚举需 $\binom{N}{K} T_{\mathrm{eval}}$（如 $N=74, K=16$ 时 $\binom{74}{16} \approx 2.6 \times 10^{15}$），完全不可行；本节方法总采样轨迹数为 $T \cdot G$，辅以周期性 LOO 局部精修，经 $O(1)$ 位掩码哈希缓存剔除重复子集与多线程并发，单预算全流程实际唯一子集评估次数控制在数千次量级，且在非线性 MLP 反馈对齐场景下借助 GPU 分组卷积批并行 `Conv1d(groups=3B)` 可进一步实现 30 倍以上加速。
3. **推理部署开销**：模型训练完毕后，特征选择策略在在线部署阶段**无需重新训练与下游反复拟合**。针对固定工况直接复用冻结的 $K$ 维特征索引；针对时变海况，SSC-GRPO-FS 仅需依据实时估计的海况参数 $e=(H_s, U)$ 执行一次自回归前向推断（复杂度 $O(K N^2)$，耗时小于 $1\text{ ms}$），即可零重训切换至当前海况下的最优精简特征组合，下游线性分类器仅需 $K+1$ 个参数（例如 $K=10/16$ 时仅 $11/17$ 个参数），完全满足舰载/机载雷达边缘端轻量化实时识别需求。

### （3）各类特征选择方法理论机理综合对比

将 2.2.3 节介绍的单特征准确率排序、可微分特征选择（DFS），前期开源强化学习基线（MARLFS、GNN-PPO）与本节提出的两套改进强化学习框架进行系统理论对比，汇总于表 2-10。

**表 2-10 雷达多域特征选择方法理论机理与特性对比**

| 对比维度 | 单特征准确率排序（2.2.3.2） | 可微分特征选择 DFS（2.2.3.1） | 开源 MARLFS[27]（对比基线） | 开源 GNN-PPO（对比基线） | CD-GRPO-FS / SSC-GRPO-FS（方法一） | HD-MARL-FS / SSC-HD-MARL-FS（方法二） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **优化范式** | 过滤/单变量包裹排序 | 连续软门松弛 + 梯度下降 | $N$ 独立 DQN 扁平多智能体 | 单智能体图编码 + Actor-Critic | 单智能体协同指针 + 无 Critic GRPO | 七域分层多智能体 + 注意力通信 |
| **离散目标对齐** | 仅对齐单特征边际精度 | 间接（可学习性代理损失） | 直接（下游分类器回报） | 直接（下游分类器回报） | 直接（复合识别回报 + Hinge 软约束） | 直接（联合回报 + LODO 边际贡献） |
| **特征预算控制** | 精确指定 $K$ | 间接（需扫描稀疏系数 $C$） | 难以精确约束（需超额惩罚） | 支持定长交换或约束 | 严格无放回掩码精确控制 $|S|=K$ | 顶层协调配额严格满足 $\sum k_m=K$ |
| **高阶协同建模** | 无（逐维独立评分） | 隐式（交替三角投影） | 弱（智能体间无显式通信） | 局部图邻域聚合 | 显式海况调制对称低秩协同矩阵 $S_{\mathrm{syn}}$ | 跨物理域共享注意力键总线 $K_{\mathrm{global}}$ |
| **冗余抑制机制** | 无（易扎堆强相关特征） | 隐式稀疏惩罚（全局均值约束） | 全局相关性扣分 | 局部相关性特征输入 | 步进最大相关屏蔽 + Hinge 阈值 + 2-Swap 去重 | 顶层域饱和衰减 + 底层跨域最大相关屏蔽 |
| **方差与信度控制** | 确定性 5 折交叉验证 | 确定性软门梯度 | 共享全局回报，易搭便车 | 依赖 Critic 估计，组合方差大 | 无 Critic 组内相对标准化 + 生态位 SIL | 顶层全局标准化 + 底层 LODO / Owen 反事实信度 |
| **海况自适应能力** | 静态（需分海况重算） | 静态（需分海况重训） | 静态（无环境条件输入） | 静态（无环境条件输入） | **单模型 FiLM 条件调制，推理期零重训切换** | **七域物理配额按海况自适应重构，物理可解释强** |
| **工程定位** | 传统单变量性能基线 | 连续可微联合选择基准 | 开源多智能体 RL 参照 | 开源单智能体 RL 参照 | **高精度识别与多海况实时部署主力方案** | **极低冗余与跨物理域机理解析协同方案** |

综上，本节提出的 CD-GRPO-FS / SSC-GRPO-FS 与 HD-MARL-FS / SSC-HD-MARL-FS 从“单智能体全局低秩协同”与“分层物理域注意力协作”两条互补技术路径出发，在延续多域联合选择主线的基础上，与 2.2.3 节连续可微特征选择形成“连续高效筛选—离散精准寻优与海况自适应”的有机互补，同时有效缓解了既有开源强化学习方法在动作空间规模、Critic 方差与多智能体信度分配方面的瓶颈。下一节将在统一的 6912 场景多条件四极化仿真数据集与评估规范下，对 DFS、传统特征选择方法、开源强化学习基线、开源深度时序模型及本节所提强化学习方法开展系统实验验证。

---

## 附：本节拟增补参考文献（建议接续原报告 `[26]` 顺延编号）

- [27] Liu K, Fu Y, Wang P, et al. Automating Feature Subspace Exploration via Multi-Agent Reinforcement Learning[C]//Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD). New York: ACM, 2019: 207-215.
- [28] Fan W, Liu K, Liu H, et al. Interactive Reinforcement Learning for Feature Selection with Decision Tree in the Loop[J]. IEEE Transactions on Knowledge and Data Engineering, 2023, 35(2): 1624-1636.
- [29] Schulman J, Wolski F, Dhariwal P, et al. Proximal Policy Optimization Algorithms[EB/OL]. arXiv:1707.06347, 2017.
- [30] Shao Z, Wang P, Zhu Q, et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models[EB/OL]. arXiv:2402.03300, 2024.
- [31] Perez E, Strub F, De Vries H, et al. FiLM: Visual Reasoning with a General Conditioning Layer[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2018, 32(1): 3942-3951.
- [32] Oh J, Guo Y, Singh S, et al. Self-Imitation Learning[C]//Proceedings of the 35th International Conference on Machine Learning (ICML). PMLR, 2018, 80: 3878-3887.
- [33] Owen G. Values of Games with a Priori Unions[M]//Mathematical Economics and Game Theory. Berlin: Springer, 1977: 76-88.
