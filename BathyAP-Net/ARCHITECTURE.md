# BathyAP-Net（Bathymetry-Aware Acoustic Propagation Network）：四个论文功能模块与代码边界

> 本次版本变更仅统一网络名称及相关路径。**四模块是功能边界，不是新增的四个 `nn.Module` 包装器**。原有权重键名、网络算子、参数数量与同结构checkpoint的兼容性均保持不变。所有核心实现仍在 `bathyap_net/model.py`；`BathyAPNet.forward()` 按 M1 → M2 → M3 → M4 调用。

```text
原始 SSP [B,50] ─────┐
                     ├─ M1/EFE 双分支环境特征编码 ───────────────┐
地形 [B,61,61] ───────┘  ├─ SSP全局向量 [B,192]                │
                          ├─ 多尺度地形特征 (61,31,16)^2       │
                          └─ 地形全局向量 [B,192]              │
                                                              ▼
原始地形 ──────────────────── M2/DPF 方向感知路径构建与融合
                                ├─ 方位路径经FiLM调制 [B,9,128,250] ─┐
                                ├─ context [B,256] ───────────────┐  │
                                └─ bottom_ray [B,9,250] ─────────┐│  │
                                                                  ││  ▼
                                                                  ││ M3/CAI
                                                                  ││ 周期性局部卷积 + 角度MLA
                                                                  ││  ↓ [B,9,128,250]
                                                                  ▼▼  ▼
                                                            M4/MTR 多尺度TL重建
                                                                   ↓
                                                       归一化TL [B,9,200,250]
                                                                   ↓
                                                          predict_db(): dB
```

| 模块 | 对应源代码 | 输入 → 输出 | 功能边界 |
| --- | --- | --- | --- |
| **M1 / EFE** (Environmental Feature Encoding) | `SSPEncoder` + `BathyEncoder`；主网络 `_module1_encode_environment()` | SSP、Bathymetry → SSP全局特征、多尺度地形特征、地形全局特征 | **只编码环境**，不采样方位，不生成TL。 |
| **M2 / DPF** (Directional Path-Aware Fusion) | `DirectionalPathEncoder` + `global_context` + `film`；`_module2_fuse_directional_paths()` | M1环境特征 + 原始地形 → FiLM调制路径、`context`、`bottom_ray` | **只建立方向路径与多模态条件融合**，不执行跨方位注意力。 |
| **M3 / CAI** (Cross-Azimuth Interaction) | `AngularInteraction` + `AngularLatentAttention`；`_module3_interact_azimuths()` | `[B,9,128,250]` → 同形状特征 | **只执行9个方位间交互**，不重建接收深度维。 |
| **M4 / MTR** (Multi-Scale TL Reconstruction) | `context_proj`、`path_skip`、`start`、`base`、`up1`/`up2`/`up3`、`tail`、`_coords`；`_module4_reconstruct_tl()` | M3增强路径 + M2旁路环境特征 → `[B,9,200,250]` | **负责深度–距离TL场重建**，9方位共用解码参数。 |

### 模块之间的联系和旁路

1. **M1 → M2**：SSP全局向量、地形多尺度特征和地形全局向量作为M2的输入；M2还读取原始地形以保留物理水深信息。M1的地形分支先归一化，但路径采样时使用原始米制地形，与原实现完全一致。
2. **M2 → M3**：`path` 在FiLM条件调制之后进入M3。M3先通过周期性局部卷积建立邻近方位联系，再在**每个距离位置**通过低秩MLA融合9个方位；输出形状不变。
3. **M2 → M4（旁路）**：`context` 和中心传播路径海底水深 `bottom_ray` 不通过M3，而是供M4的全局环境投影和坐标通道使用。**`bottom_ray`不是 `bottom_depth_index` 掩码数据**。
4. **M3 → M4**：方位增强后的路径表示在M4被视作9份共享权重的二维场解码任务，经过`25×32 → 50×63 → 100×125 → 200×250`四个尺度输出归一化TL；`predict_db()`只负责把归一化输出转换回dB。

### 四模块以外的训练约束

水体掩码属于**训练和评价策略**，不是前向传播的第五个模块：`bathyap_net/data.py`提供原始样本编号，`bathyap_net/metrics.py`从`bottom_depth_index`生成有效水体掩码，`train.py`和`evaluate_BathyAP_Net.py`按掩码计算误差。SSP缺测处理位于M1内部，与TL水体掩码是两种不同的掩码。

**本次名称修改说明**：项目目录、Python包、主类、`MODEL_ARCHITECTURE`、训练/评估元信息、运行结果默认路径、Slurm脚本及文档测试统一为BathyAP-Net；保留`MODEL_CONFIG`、全部子模块参数名、FiLM公式、MLA配置、坐标、标准化、动态水体掩码、损失函数与训练/评价计算过程。`BathyAPNet`的模型`state_dict`仍可严格加载改名前**同一20.14M网络**保存的权重。

---

# BathyAP-Net：架构与实现细节

只包含 **BathyAP-Net** 一种网络，无可选的旧规模模型。

## 参数与设计

- 可训练参数：**20,144,116**。
- 扩容来源：低分辨率解码残差堆栈从5块加深至9块，新增 `AngularLatentAttention` 模块。
- 实现位置：`bathyap_net/model.py`。
- 9方位先通过周期性深度卷积交互，再经新增低秩角度注意力完成双向全方位交互。

## MLA改造细节

1. 每个传播距离位置单独进行9方位注意力，避免构造 `(9×250)^2` 大型全局注意力矩阵。
2. Q低秩64，KV低秩64；K/V从同一压缩潜在变量解码。
3. 4头注意力，每头内容维度32、解耦RoPE维度16，值维度32。
4. 位置键 `k_rotary` 在头之间共享，位置查询 `q_rotary` 每头独立。
5. 以40°递增的**物理角度**构建整数谐波周期性RoPE，使360°与0°相同；使用双向SDPA（不是因果注意力）。
6. 保留路径输入的残差旁路，`residual_scale=0.1` 初始化提升稳定性。

这属于**借鉴DeepSeek的MLA思想进行的任务特化实现**，不是原样复用其语言生成实现。TL预测不是语言生成，**没有KV-cache加速的假设**。

## 对训练的影响

- SSP、地形、TL的shape和样本编号方式均不变。
- Masked MSE/MAE/RMSE的水体掩码实现不变。
- 本次仅修改网络命名，**无需重新训练已经完成的同结构20.14M模型**；网络参数结构不同的旧规模权重仍不能直接续训。
- 与原模型公平比较时固定数据划分、掩码、训练轮数与指标；注意新模型有效batch size、学习率和吞吐量。
- 同一批训练集标准化统计可复用，不能复用旧网络的optimizer state。

## 训练性能优化说明

本版本保持20,144,116个参数、MLA结构和所有模型权重键不变。固定坐标缓存、训练中按优化器更新窗口归约有效水体点数、验证分组向量化、减少checkpoint重复序列化，均不改变输入输出维度或目标函数的定义。

双GPU默认使用每GPU Batch Size为4，梯度累积为1，有效Batch Size为8。修改Batch Size会影响每个epoch的优化器更新次数，因此不能只凭某一轮Epoch速度或损失判断收敛质量。
