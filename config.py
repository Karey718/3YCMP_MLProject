from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class DataConfig:
    file_path: str = "FHT_embedding_data.xlsx"

    # 原始表结构
    s_cols: List[int] = field(default_factory=lambda: [1, 2])
    x_a_start_col: int = 3
    x_a_dim: int = 64
    x_e_dim: int = 8
    y_dim: int = 48

    # 划分比例
    val_size: float = 0.2
    test_size: float = 0.2
    random_state: int = 42

    # 分层抽样策略
    enable_stratified_split: bool = True
    stratify_min_count: int = 3

    remove_all_zero_rows: bool = False
    y_positive_threshold: float = 0.0
    use_excel_header_names: bool = True

    # S 空间编码（RBF + Fourier）
    s_rbf_num_centers: int = 16
    s_rbf_gamma: float = 1.0
    s_fourier_num_frequencies: int = 8
    s_fourier_sigma: float = 1.0


@dataclass
class TrainConfig:
    seed: int = 42
    deterministic: bool = True
    batch_size: int = 64
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.3
    decision_threshold: float = 0.5
    early_stop_patience: int = 8
    num_workers: int = 0

    # 标签不确定性适应：对负类降权 + 非对称聚焦
    negative_weight: float = 0.35
    asymmetric_gamma_neg: float = 2.0
    asymmetric_gamma_pos: float = 0.0
    asymmetric_clip: float = 0.05

    # 全局阈值搜索
    enable_threshold_search: bool = True
    threshold_search_start: float = 0.1
    threshold_search_end: float = 0.9
    threshold_search_step: float = 0.02
    threshold_search_metric: str = "macro_f1"


@dataclass
class MultiTaskConfig:
    alpha_reg: float = 0.2
    beta_cls: float = 0.8


@dataclass
class OutputConfig:
    output_dir: str = "outputs"
    route_report_dir: str = "outputs/route_reports"
    summary_dir: str = "outputs/summaries"
    topk_dir: str = "outputs/topk_selections"


ROUTES: Dict[str, Dict] = {
    # 基础路线
    "X_a_to_Y": {
        "input_key": "X_a",
        "mode": "classifier",
    },
    "X_a_to_X_eY": {
        "input_key": "X_a",
        "mode": "multitask",
    },
    "X_a_to_X_e_to_Y": {
        "input_key": "X_a",
        "mode": "two_stage",
    },

    "SX_a_to_Y": {
        "input_key": "SX_a",
        "mode": "classifier",
    },
    "SX_a_to_X_eY": {
        "input_key": "SX_a",
        "mode": "multitask",
    },
    "SX_a_to_X_e_to_Y": {
        "input_key": "SX_a",
        "mode": "two_stage",
    },

    "X_e_to_Y": {
        "input_key": "X_e",
        "mode": "classifier",
    },

    "X_e_g1_to_Y": {
        "input_key": "X_e_g1",
        "mode": "classifier",
    },
    "X_e_g2_to_Y": {
        "input_key": "X_e_g2",
        "mode": "classifier",
    },

    "SX_e_to_Y": {
        "input_key": "SX_e",
        "mode": "classifier",
    },
    "SX_e_g1_to_Y": {
        "input_key": "SX_e_g1",
        "mode": "classifier",
    },
    "SX_e_g2_to_Y": {
        "input_key": "SX_e_g2",
        "mode": "classifier",
    },

    # 显式条件输入
    "X_aX_e_to_Y": {
        "input_key": "X_aX_e",
        "mode": "classifier",
    },

    "X_aX_e_g1_to_Y": {
        "input_key": "X_aX_e_g1",
        "mode": "classifier",
    },
    "X_aX_e_g2_to_Y": {
        "input_key": "X_aX_e_g2",
        "mode": "classifier",
    },
    "SX_aX_e_to_Y": {
        "input_key": "SX_aX_e",
        "mode": "classifier",
    },

    "SX_aX_e_g1_to_Y": {
        "input_key": "SX_aX_e_g1",
        "mode": "classifier",
    },
    "SX_aX_e_g2_to_Y": {
        "input_key": "SX_aX_e_g2",
        "mode": "classifier",
    },

    # 条件式多任务
    "X_a_to_X_econdY": {
        "input_key": "X_a",
        "mode": "conditional_multitask",
    },
    "SX_a_to_X_econdY": {
        "input_key": "SX_a",
        "mode": "conditional_multitask",
    },
}
