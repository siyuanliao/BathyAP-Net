"""统一管理项目目录、共享数据目录和默认运行输出目录。

目录约定（与运行命令所在的工作目录无关）：
experiment_root/
├── dataset/              # 所有网络共享的六个 .npy 文件
└── BathyAP-Net/       # 本网络代码、权重和训练结果
    └── runs/bathyap_net/
"""
from pathlib import Path

# 由本文件的位置反推工程目录，而不是使用当前工作目录（os.getcwd）。
PROJECT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_DATA_DIR = PROJECT_DIR.parent / "dataset"

DEFAULT_OUTPUT_DIR = PROJECT_DIR / "runs" / "bathyap_net"
DEFAULT_CHECKPOINT = DEFAULT_OUTPUT_DIR / "best.pt"
