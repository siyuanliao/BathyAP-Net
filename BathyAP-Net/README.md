# BathyAP-Net (Bathymetry-Aware Acoustic Propagation Network)

本工程是 **BathyAP-Net（Bathymetry-Aware Acoustic Propagation Network，海底地形感知声传播网络）** 的PyTorch训练、评估与绘图代码。该版本在上传的原始代码基础上**只统一更新网络命名及相关路径/标识**，不修改算法、模型结构、训练策略或数据接口；可训练参数量仍为 **20,144,116**。

网络采用面向9个物理方位的三路径地形采样、SSP条件融合、周期性方位卷积及低秩多头潜在注意力（**MLA：Multi-head Latent Attention**），最终重建水体传播损失矩阵。MLA是网络内部模块，**不是网络名称**，因此保留`AngularLatentAttention`及其权重参数键。网络设计细节见 `ARCHITECTURE.md`。

## 0. 论文对应的四个功能模块（源码已明确标注）

网络按 **M1/EFE 环境编码 → M2/DPF 方向路径构建与FiLM融合 → M3/CAI 跨方位交互 → M4/MTR 多尺度TL重建** 四个功能阶段组织。`bathyap_net/model.py` 的类注释与 `BathyAPNet.forward()` 中的四个 `_module*_...` 方法明确划定输入输出边界；`ARCHITECTURE.md` 给出对应的层名、路径旁路和数据流。

这是**网络名称统一**，不是新模型或重新设计：保留原有 `self.ssp`/`self.bathy`/`self.path`/`self.angular`/`self.angular_mla` 等属性名和注册顺序，模型权重 `state_dict` 的键名与结构保持不变。水体掩码仍属于训练/评价机制，不属于四个前向模块。

## 1. 网络与输入输出

| 模块 | 固定规格 |
| --- | --- |
| SSP编码 | 50层 + 有效层标记 + 深度坐标；1D残差CNN（48/96/192通道）与掩码注意力池化 |
| 海底地形编码 | 61×61，2D残差CNN（48/96/192通道） |
| 方向采样 | 9个方位 × 3条地形路径 × 250个传播距离点 |
| 条件融合 | SSP/地形全局上下文 + FiLM |
| 原有角度交互 | 周期性卷积 `AngularInteraction` |
| 新增DeepSeek式角度交互 | **`AngularLatentAttention`**：4注意力头，Q/KV低秩64，内容特征32维/头，旋转位置特征16维/头，V为32维/头；双向9方位注意力 |
| TL解码 | 256通道、**9**个低分辨率残差块；上采样至200×250 |
| 输出 | 预测 `[B,9,200,250]`，`predict_db()` 转为dB |

**输入：** `SSP [B,50]` (float32, 允许NaN)；`Bathymetry [B,61,61]` (米, 向下为正)。

**MLA的关键机制：** 联合低秩K/V压缩、Q低秩压缩、与内容分离的旋转角度位置编码（RoPE）。本任务采用**物理方位角的周期旋转编码**，使0°/360°等价。在各传播距离位置，9个方位的表示可以互相融合。对非自回归水声回归任务而言，不宣称有LLM推理中的 KV-cache 收益。

**数据有效性：** SSP缺测采用有效层掩码，TL训练和评估必须使用动态水体掩码：`source_idx = sample_id % 121`，`z_idx <= bottom_depth_index[source_idx,angle,range]`，同时剔除真实TL中的NaN/Inf。`bottom_depth_index`**不是模型输入**；只用于损失与指标。

## 2. 文件与数据布局

```text
experiment_root/
├── dataset/                               # 与工程文件夹同级
│   ├── inputs_r2.npy                     # [18876,9,200,250] TL整数，读取后/100=dB
│   ├── ssp_r2.npy                        # [18876,50]
│   ├── bathymetry_r2.npy                # [18876,61,61]
│   ├── bottom_depth_index_r2.npy        # [121,9,250]
│   ├── ssp_depth_m_r2.npy               # [50]
│   └── ssp_valid_count_r2.npy           # [18876]
└── BathyAP-Net/
    ├── train.py
    ├── evaluate_BathyAP_Net.py
    ├── evaluate_single_3d_BathyAP_Net.py
    ├── plot_BathyAP_Net_TL_range_curves.py
    ├── plot_predicted_tl_9slices.py
    ├── inspect_dataset.py
    ├── bathyap_net/
    ├── tests/
    ├── run-bathyap-net-1gpu.sh
    └── run-bathyap-net-2gpu.sh
```

如实际文件名不同，请更改相关读取路径；当前延续你现有数据集 `_r2` 命名。原始样本顺序：经度最快，随后纬度、月份和年份；时间划分：前11年训练（15,972），第12年验证（1,452），第13年测试（1,452）。**这是时间泛化测试，不是未知空间位置测试。**

## 3. 环境与代码自检

Python 3.10+；PyTorch 2.2+（需要 `torch.nn.functional.scaled_dot_product_attention`）。请依据超算驱动选择正确的CUDA版PyTorch。

```bash
cd experiment_root/BathyAP-Net
pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m bathyap_net.model
python inspect_dataset.py --data-dir ../dataset --sample-id 17424
```


### 本次命名迁移自检

- CPU（PyTorch 2.10.0）下全部 17 项单元测试通过，包括前向、反向、优化器更新、掩码、命名、默认路径及误差导出测试。
- 与改名前的原始源码比对：模型计算实现仅变更名称，数据和指标计算文件逐字节一致。原模型的合成权重可严格载入新类，使用相同权重及合成输入时两者 CPU 预测逐元素一致（最大绝对差为 0）。
- 本次未使用真实数据集、已训练权重或 GPU/Slurm 环境重新运行完整训练。外部历史结果文件不在本工程内，不会被自动修改。

## 4. 双RTX 4090 GPU训练

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --epochs 150 \
  --batch-size 4 \
  --grad-accum 1 \
  --workers 4 \
  --amp bf16
```

`--batch-size` 为**每张GPU的微批大小**，`--grad-accum` 为累积步数。双GPU有效Batch Size为 **4×2×1=8**。训练脚本与`train.py`默认值均为`--batch-size 4 --grad-accum 1`，即使不传这两个参数也采用相同设置。

双RTX 4090建议先确认**正式反向传播时的显存峰值**。若24GB显存不足，可先尝试`--batch-size 2`，或者添加`--gradient-checkpointing`（会增加重算开销）。Slurm默认脚本每张GPU配置4个DataLoader工作进程，双GPU申请12个CPU核心。

训练只使用训练集统计量进行标准化；首次扫描TL文件可能耗时且消耗I/O。如数据与既有实验**完全相同**，可用 `--stats-from /path/to/previous/stats.json` 复用训练统计量。

**名称修改没有改变模型可训练参数、注册子层属性或`state_dict`键名。** 已有相同20.14M结构的checkpoint可以通过`--resume /原实验路径/last.pt`续训（须保持统计量和数据一致）；也可以把旧权重文件复制到新的输出目录后续训。新的默认路径是`runs/bathyap_net/`，例如`--resume runs/bathyap_net/last.pt`。参数结构不同的历史15.36M版本仍不兼容。**不会自动搬迁旧实验目录。** 旧 checkpoint 中原有名称元信息不会被自动改写；按相同结构续训后新保存的 checkpoint 使用新名称。直接评估旧 checkpoint 时，报告及新导出文件也采用新名称。外部脚本若依赖旧包名或误差文件名，需同步更新。

注意：当从已有checkpoint续训时，**原有优化器和学习率调度器的状态会恢复**，改变Batch Size会影响后续优化轨迹。为了公平比较训练速度及精度，建议保存当前实验结果后再做新配置的独立实验。

如果TL原始整数数组用特殊值代表无效值，可传 `--tl-invalid-raw <整数>`，使该值不参与统计和损失。如何判定需依据你的真实数据编码。

## 5. 评估与作图

```bash
python evaluate_BathyAP_Net.py --split test --full-split --batch-size 4 --amp auto
python evaluate_BathyAP_Net.py --split test --export-ids 17424,17600 --batch-size 4
```

完整测试集的MAE、RMSE以**有效水体区域内的dB**计算，报告各方位、深度和距离分段结果。单样本三维评价使用 `evaluate_single_3d_BathyAP_Net.py`；距离曲线使用 `plot_BathyAP_Net_TL_range_curves.py`；九方位二维切片使用 `plot_predicted_tl_9slices.py`。各脚本的用户参数区可设置数据、权重及输出目录。逐样本误差文件为 `runs/bathyap_net/evaluation/BathyAP_Net_sample_errors.npz`。

## 5.1 原代码保留的训练优化

1. **减少CUDA同步：** 移除SSP编码器每次前向时的GPU标量检查，改为在数据集读取阶段检查有效SSP；训练按实际有效水体点数归一化，累积窗口结束时才同步点数。
2. **复用固定坐标：** 4个解码尺度的深度、距离坐标及角度正弦余弦预先缓存，不在每次前向时重复生成。
3. **批量计算评价指标：** 距离5段、深度4段的误差改为`reshape+sum`，避免逐段重复构建索引；分布式验证集中同步分组指标。
4. **避免重复写入权重：** 每个epoch只序列化一次`last.pt`；验证误差改善时，用硬链接保存`best.pt`（不支持时自动回退为文件复制）。新一轮`last.pt`替换后，历史最佳权重仍然独立保留。
5. **优化器：** 在GPU及PyTorch支持时自动采用融合AdamW；默认关闭梯度检查点以避免重复计算，显存紧张时仍可手动开启。
6. **保持科学定义：** 本次改名未改变MLA模块参数、动态水体掩码、Masked MSE以及按有效水体点聚合的MAE/RMSE。

**关于速度：** 已通过CPU与双进程分布式合成数据测试，但未在你的RTX 4090真实数据训练环境完成新旧版本的Epoch耗时基准测试，不能保证固定倍数加速。可对比`history.csv`中的`seconds`字段及训练集每秒样本数。

## 6. 科学与计算限制

- 局部地形±60km、路径采样0–50km、TL深度坐标0–4000m只是代码当前设定；真实网格如不同，必须按物理数据修改。
- 低秩MLA增加跨方位表达能力，但9个方位只有9个采样角度；对精度的实际贡献与误差改善需要消融实验验证。
- 输入和目标中的NaN/Inf必须依照有效掩码处理，所有误差按水体有效网格点汇总，不能先按batch取RMSE再取平均。
- 跨方位注意力使用PyTorch SDPA，需正确安装支持的PyTorch版本。混合精度BF16只适用于支持BF16的GPU（RTX4090支持）。
- 已通过合成数据的CPU前向/反向和双进程DDP测试；**未在你的18876组真实样本或双RTX4090上完成训练及显存峰值基准测试。**

## 7. 参考

- DeepSeek-V2: <https://arxiv.org/abs/2405.04434>
- DeepSeek-V3 Technical Report: <https://arxiv.org/abs/2412.19437>
- 本模型采用其中MLA的低秩Q/KV及解耦旋转位置表示思想，并针对周期性9方位回归进行了实现改编。
