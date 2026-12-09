# D3. 复合物几何特征、原子策略与信息泄漏控制

## 1. 核心规则

复合物输入是结构，不代表所有 native
原子坐标都可以无条件输入。逆折叠时，待设计 residue 的 sidechain/base
coordinates 往往直接暴露 native identity 或其构象。

因此使用 task-aware atom policy：

  --------------------------------------------------------------------------------
  位点状态                Protein 可用原子         RNA 可用原子
  ----------------------- ------------------------ -------------------------------
  待设计                  N、CA、C、O、虚拟 CB     P、C4'、C1'、O4'、C2'
                                                   等糖磷酸/核糖骨架

  固定且序列可见          可用可靠全原子，包括     可用可靠全原子，包括 base
                          sidechain                

  序列隐藏                仅不泄漏身份的骨架原子   仅不泄漏身份的糖磷酸/核糖骨架

  unknown/缺失            有效原子 mask            有效原子 mask
  --------------------------------------------------------------------------------

**主模型默认采用 design-safe backbone/sugar-phosphate geometry。**
固定已知 partner 的全原子上下文作为 `known_partner_full_context`
条件单独启用，并与 geometry-only 分开报告。

## 2. 两种界面定义必须分离

### `I_eval`：native all-heavy-atom interface label

-   用于评价分层、train loss 分层和描述数据；
-   主阈值 `<5.0 Å`；
-   仅由 native 结构离线计算；
-   不把 native design-site sidechain/base coordinates
    或由其推导的原子级化学信息输入模型。

### `G_safe`：模型输入的稀疏跨分子图

-   根据当前 TaskSpec 的 atom policy 构建；
-   对待设计位点只使用允许的骨架/糖磷酸原子；
-   仅使用当前任务实际可获得的结构信息；
-   不把 `I_eval` 的全原子接触对直接复制为模型 edge list。

两者不同是有意设计：`I_eval` 用于知道哪些位点在 native complex
中属于界面；`G_safe` 用于模拟设计时真正可用的结构证据。

## 3. 单侧几何输入

### 3.1 Protein prior

ProteinMPNN 原生输入优先使用 N、CA、C、O，虚拟 CB
由骨架构造。ProteinMPNN 自己的 residue graph、RBF 和 neighbor encoding
保持官方实现，不在 adapter 中重复计算其全部单侧几何。

### 3.2 RNA prior

RNA-only MPNN 使用独立原子集合和 mask。主输入采用 P、C4'、C1'、O4'、C2'
等核糖/糖磷酸骨架原子。可选加入由可信二级结构注释得到的 base-pair
graph，但必须明确其来源和是否在推理时可获得。

不得把待设计 RNA 位点的 native base ring atom coordinates
作为普通输入特征。

## 4. 局部坐标系

用于构造旋转不变的跨边方向信息。

Protein residue i： - 原点 `o_P = CA_i`； -
`e1_P = normalize(C_i - CA_i)`； -
`v = (N_i - CA_i) - dot(N_i - CA_i,e1_P)e1_P`； -
`e2_P = normalize(v)`； - `e3_P = cross(e1_P,e2_P)`。

RNA nucleotide j： - 原点 `o_R = C1'_j`； -
`e1_R = normalize(C4'_j - C1'_j)`； -
`v = (P_j - C1'_j) - dot(P_j - C1'_j,e1_R)e1_R`； -
`e2_R = normalize(v)`； - `e3_R = cross(e1_R,e2_R)`。

若所需原子缺失或向量退化，frame mask=0，方向特征置零并保留
mask。不能用随机方向填充。

相对位移：

`d_ij = o_R - o_P`

局部投影：

`d_P = R_P^T d_ij`\
`d_R = R_R^T (-d_ij)`

相对 frame orientation：

`Q_ij = R_P^T R_R`

这些量在整体刚体旋转下保持相应不变性；实现后仍需用随机旋转/平移单元测试验证。

## 5. 跨分子候选边

主版本采用稀疏候选图：

-   anchor P：虚拟 CB（若不可用则 CA）；
-   anchor R：C1'；
-   备选距离：CA--C1'、CB\*--P、CA--C4'；
-   若任一有效 anchor 距离不超过 12 Å，则进入候选集；
-   每个 protein residue 最多保留最近 16 个 RNA neighbors；
-   每个 RNA nucleotide 最多保留最近 16 个 protein neighbors；
-   取两个方向 top-K 的并集，并建立双向消息索引；
-   不同 complex 的 edge index 必须严格隔离。

12 Å 和 K=16 是首版工程默认值，不是生物物理定律。只允许用
train/validation 统计检查边覆盖率和截断率；测试集不用于选阈值。建议报告
K=8/16/32 和 10/12/14 Å 的小型敏感性分析，主结果固定一个配置。

## 6. 跨边原始特征

每条 edge `(i,j)` 可构建：

1.  四组 anchor distance：CB*--C1'、CA--C1'、CB*--P、CA--C4'；
2.  每组距离 16 个 Gaussian RBF；
3.  Protein local displacement `d_P`：3 维；
4.  RNA local displacement `d_R`：3 维；
5.  relative frame matrix `Q_ij`：9 维；
6.  atom/frame validity masks；
7.  可用的 atom-role/element pair category；
8.  是否使用 full fixed-partner context 的 policy bit。

几何原始向量经方向独立的 edge projection 映射到
`d_adapter=128`。若某项特征不可用，必须置零并带 mask，不能把缺失当成距离
0。

主版本不把"氢键、盐桥、π--π stacking"直接作为已发生的 interaction
label。它们需要可靠原子、化学类型、质子化状态和明确判据。首版只输入可复现的几何/原子角色信息；显式化学相互作用作为后续可选特征并单独验证。

## 7. 设计位点和固定位点的 atom policy

对于局部设计任务，原子可用性按 residue/nucleotide mask 动态决定：

``` text
if design_mask[position] == 1:
    use design-safe backbone atoms only
else:
    if sequence_visible[position] == 1:
        full reliable atom context may be used
    else:
        use design-safe backbone atoms only
```

-   Protein design residue：不使用 native sidechain coordinates；
-   RNA design nucleotide：不使用 native base ring coordinates；
-   固定 partner 且序列已知：允许 full atom context，但该任务必须标记
    `known_partner_full_context`；
-   geometry-only：即使文件里有 full atoms，也只使用 design-safe atoms。

该策略必须同时应用于 edge membership 和 edge features；不能只屏蔽
feature、却仍用 native sidechain/base distance 决定是否建边。

## 8. Interface neighborhood 与 correction mask

adapter 只对至少有一条有效跨分子边的节点产生
cross-message。没有跨边的节点 `delta_logits=0`，保留单侧 prior。

另外记录： - `interface_degree_P/R`； - 每侧有边节点比例； - 每个节点
degree 分布； - edge truncation rate； - 无效 frame 比例； -
full-context 与 safe-context 边数差异。

`I_eval` 可能比 `G_safe` 的节点覆盖更大，二者差异必须报告，不得用
`I_eval` mask 强行把 native atom 信息塞回模型。

## 9. 坐标扰动与数据增强

-   仅在 train 使用轻微 coordinate noise；
-   首轮可从 0.1 Å 标准差开始验证，不能默认对所有原子独立加大噪声；
-   同一 residue 的原子扰动应保持合理局部几何，必要时采用 residue-level
    rigid jitter；
-   不对 val/test 做随机增强；
-   刚体旋转和平移用于单元测试，不是必须的数据增强；
-   每个增强样本保留原始 complex ID 和 augmentation seed。

## 10. 缓存

缓存 key：

`complex_id + structure_hash + task_atom_policy_hash + geometry_config_hash`

缓存内容： - parsed coordinates/masks； - local frames/frame masks； -
candidate edge index； - raw edge geometry； - projected edge
feature（若投影层固定；训练中投影层更新时不能缓存投影结果）。

训练时如果 edge projection
可学习，只缓存原始几何向量，不缓存其可学习投影输出。

## 11. 几何验收测试

-   整体随机旋转/平移后距离不变；
-   局部 frame 特征符合预期；
-   设计位点删除 sidechain/base atoms 后，`G_safe` 不依赖它们；
-   hidden RNA base identity 改变但 backbone 不变时，geometry-only
    feature 不变；
-   hidden protein sidechain 改变但 backbone 不变时，geometry-only
    feature 不变；
-   missing atom mask 不产生 NaN；
-   edge index 无跨 batch 污染；
-   top-K 截断统计正确；
-   `I_eval` 与 `G_safe` 明确分开保存。
