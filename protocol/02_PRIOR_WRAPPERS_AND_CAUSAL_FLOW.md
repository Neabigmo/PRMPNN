# D2. 两个预训练 MPNN 的接入、模块 I/O 与因果数据流

## 1. 设计原则

ProteinMPNN 和 RNA-only MPNN 内部结构不必相同。统一的是 wrapper
contract，不是强迫两个模型共享网络。

两侧独立： - 原子/残基词表； - encoder； - decoder； - hidden
projection； - token embedding； - cross-message 函数； - logits
head； - loss 与 metric。

只有稀疏 interface graph 负责跨侧交换信息。

## 2. 输入张量与 mask

### 2.1 Protein

  -----------------------------------------------------------------------
  Tensor                  Shape                   含义
  ----------------------- ----------------------- -----------------------
  `X_P`                   `[B,Lp,4,3]`            N/CA/C/O 坐标

  `X_P_mask`              `[B,Lp,4]`              原子有效 mask

  `S_P_target`            `[B,Lp]`                native AA
                                                  label，仅监督/teacher
                                                  forcing 来源

  `S_P_visible`           `[B,Lp]`                当前可见 token

  `M_P_valid`             `[B,Lp]`                有效残基

  `M_P_design`            `[B,Lp]`                1=待设计，0=固定

  `rank_P`                `[B,Lp]`                解码顺序
                                                  rank；固定位点为 -1

  `chain_P`               `[B,Lp]`                chain label

  `res_idx_P`             `[B,Lp]`                链内/结构残基索引
  -----------------------------------------------------------------------

ProteinMPNN 的官方 encoder 通常从结构特征得到 `h_V, h_E, E_idx`；`h_V`
是结构编码，不是已经考虑所有 native sequence 的概率。概率必须通过遵守
decode order 的 decoder 得到。

### 2.2 RNA

  Tensor          Shape           含义
  --------------- --------------- ------------------------------
  `X_R`           `[B,Lr,Ar,3]`   RNA 允许输入的原子坐标
  `X_R_mask`      `[B,Lr,Ar]`     原子有效 mask
  `S_R_target`    `[B,Lr]`        native A/C/G/U label
  `S_R_visible`   `[B,Lr]`        当前可见 token
  `M_R_valid`     `[B,Lr]`        有效核苷酸
  `M_R_design`    `[B,Lr]`        1=待设计，0=固定
  `rank_R`        `[B,Lr]`        解码顺序 rank；固定位点为 -1
  `chain_R`       `[B,Lr]`        RNA chain label
  `res_idx_R`     `[B,Lr]`        链内索引

RNA prior 主版本采用 NA-MPNN 风格 MPNN 架构，但训练数据为 RNA-only，输出
head 为 4 类 A/C/G/U。若实现中保留 unknown/pad
token，它们必须从有效输出类别和 loss 中 mask。

## 3. Wrapper 标准接口

``` python
class PriorOutput:
    h_struct       # [B,L,d_side] structure-only encoder state
    h_decode       # [B,L,d_side] current causal decoder state
    logits         # [B,L,V_side] prior logits for current task/order
    log_probs      # [B,L,V_side]
    valid_mask     # [B,L]
    visible_mask   # [B,L]
```

推荐 API：

``` python
out = prior.forward_teacher_forced(
    structure=...,
    target_tokens=...,
    visible_mask=...,
    decode_rank=...,
    design_mask=...,
    valid_mask=...,
)
```

``` python
sample = prior.sample(
    structure=...,
    fixed_tokens=...,
    design_mask=...,
    decode_order=...,
    temperature=...,
    seed=...,
)
```

``` python
score = prior.score_sequence(
    structure=...,
    sequence=...,
    decode_order=...,
    visible_policy=...,
)
```

`forward_teacher_forced` 必须返回与当前 decode order 一致的条件
logits；`sample` 必须真正逐步采样；`score_sequence` 不能把某一次 order
的结果称为 order-independent marginal probability。

## 4. ProteinMPNN 接入

官方代码重点位置： - `training/model_utils.py` -
`training/training.py` -
`model_utils.py`（推理仓库版本，按实际仓库布局）

优先复用： - 官方 `featurize`； - `ProteinMPNN.encode(feature_dict)`； -
原始 neighbor index 和 decoder causal mask； - 官方 `W_out`
输出类别映射。

需要增加一个 wrapper hook，在 decoder 的最终线性输出前暴露
`h_decode`。如果不修改原模型，可在 wrapper 内复制/封装 decoder
逻辑，但必须用 parity test 验证和官方输出一致。

禁止： - 把 encoder `h_V` 直接当作 sequence logits； - 把一个固定
teacher-forced logits 张量缓存后用于所有 decode orders； - 忽略
`chain_mask`、`mask`、`decoding_order`； - 在 adapter 训练时意外更新
prior 参数。

## 5. RNA-only MPNN 接入

RNA prior 采用 NA-MPNN 的 MPNN/几何编码结构作为实现基础，但必须是
RNA-only prior：

-   训练数据仅来自指定 gRNAde RNA-only 数据版本；
-   输入仅包含 RNA chains；
-   输出类别为 A/C/G/U；
-   RNA token embedding 与 Protein token embedding 分开；
-   RNA 的 backbone/糖磷酸原子定义独立；
-   不将蛋白质节点或复合物跨边放入 RNA prior 预训练；
-   记录修饰核苷酸映射与 unknown mask。

NA-MPNN 官方代码可参考： - `na_model_utils.py` - `na_data_utils.py` -
`design_model.json` - `inference/model_utils.py`

gRNAde 可参考： - `src/models.py` - `src/layers.py` -
`src/data/featurizer.py`

这里的目标是借用可复用的几何/MPNN实现思路，不是把 gRNAde 或 NA-MPNN
checkpoint 直接称为 RNA-only prior。RNA prior 的训练配置、数据版本和
checkpoint 必须独立登记。

## 6. 两侧结构表示与 decoder 表示

每侧输出两类 hidden：

-   `H_struct`：只由当前允许的结构特征计算；不含待预测 native token；
-   `H_decode`：当前侧自回归 decoder state，允许读取本侧
    fixed/previously decoded tokens，不允许读取当前目标 token或未来
    token。

适配器对当前预测位置使用本侧 `H_decode`，对侧使用 `H_struct`
加上明确可见的 partner token embedding。这样既保留本侧 autoregressive
context，又不需要将对侧完整 teacher-forced decoder state 无条件传入。

## 7. 对侧 token 的可见性规则

每个位点状态只有三种：

1.  `FIXED_VISIBLE`：任务指定固定，token 在整个设计过程中可见；
2.  `DECODED_VISIBLE`：在当前 decode step 之前已经生成，可见；
3.  `HIDDEN`：待设计但尚未生成，不可见。

对侧 token embedding：

`u_j = Emb_side(S_j) * visible_j`

并将 `visible_j` 作为独立标志输入消息函数。隐藏位点只提供结构
hidden，不提供 native token embedding。

对于 joint autoregressive order，跨边可见性：

-   预测 protein 位点 i 时，RNA 位点 j 仅当 `rank_R[j] < rank_P[i]` 或 j
    是 fixed visible 才可见；
-   预测 RNA 位点 j 时，protein 位点 i 仅当 `rank_P[i] < rank_R[j]` 或 i
    是 fixed visible 才可见。

不能因为训练中拥有完整 native sequences，就把所有 partner tokens
一次性输入 adapter。

## 8. Adapter 的精确数据流

先独立投影：

`Z_P = LN_P(W_P(H_P_struct))`\
`Z_R = LN_R(W_R(H_R_struct))`

本侧 decoder state 另投影：

`D_P = W_DP(H_P_decode)`\
`D_R = W_DR(H_R_decode)`

对每条跨边 `(i,j)`，几何表示为 `e_ij`。Protein 接收 RNA 的消息：

`m_P(i) = Aggregate_j phi_PR(D_P[i], Z_R[j], e_ij, u_R[j], visible_R[j])`

RNA 接收 Protein 的消息：

`m_R(j) = Aggregate_i phi_RP(D_R[j], Z_P[i], e_ij, u_P[i], visible_P[i])`

两个 `phi`、attention score、LayerNorm、update MLP 和 gate
全部独立，不共享参数。

更新：

`D_P_cross = D_P + gate_P * update_P(m_P, D_P)`\
`D_R_cross = D_R + gate_R * update_R(m_R, D_R)`

输出：

`delta_L_P = head_P(D_P_cross) -> [B,Lp,20]`\
`delta_L_R = head_R(D_R_cross) -> [B,Lr,4]`

`L_P_adapted = L_P_prior + delta_L_P`\
`L_R_adapted = L_R_prior + delta_L_R`

无效位置和无跨边位置的 delta 置零。最终输出不做共享 softmax。

## 9. 参数冻结与训练模式

Stage B 主方案： - prior 参数 `requires_grad=False`； - prior 设为
`eval()`； - prior forward 使用 `torch.no_grad()`，只将 detached
hidden/logits 交给 adapter； - adapter 的 P/R 两侧参数分别登记； -
训练期间检查 prior 参数 hash 未改变。

注意：若使用 `torch.no_grad()`，确保 adapter 仍然有梯度；只对 prior
forward 包 no_grad，不要把 adapter forward 一起包进去。

## 10. 缓存边界

可缓存： - 结构解析与原子 mask； - prior `H_struct`； - 单侧 neighbor
graph； - `G_safe` 的 edge index 与几何属性； - interface masks。

不可作为通用缓存： - 依赖 decode order 的 prior logits； -
依赖当前已生成 token 的 decoder state； - 依赖 partner visible mask 的
cross message； - 某一次采样的 token embedding。

缓存 key 至少包含
`complex_id + structure_hash + atom_policy_hash + prior_checkpoint_hash + featurizer_version`。

## 11. 必须通过的 parity/leakage 单元测试

1.  wrapper 与原模型相同输入、相同 decode order 时 logits
    一致（预设容差，如 FP32 `atol=1e-5`，AMP 单独放宽并记录）；
2.  冻结 prior 参数 hash 不变；
3.  adapter 零初始化时 `L_adapted == L_prior`；
4.  修改当前 target token，不应改变该 target 的输入/预测；
5.  修改 future token，不应改变 earlier target logits；
6.  修改 hidden partner token，不应改变 geometry-only/partial 条件下当前
    target；
7.  fixed partner token 修改可以改变相应 cross-message；
8.  不同 batch complex 不产生跨样本边；
9.  missing atom 不产生 NaN；
10. 两侧 vocab 和 mask 不串扰。
