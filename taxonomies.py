from typing import Dict, List


BIO_TYPE_SPECS = [
    ("Fish", 10),
    ("Amphibians", 5),
    ("Perching birds", 12),
    ("Domestic animals", 7),
    ("Mammal", 8),
    ("Waterfowl", 6),
]

X_E_GROUP_SPECS = {
    "x_e_group_3to5": [2, 3, 4],
    "x_e_group_1to5": [0, 1, 2, 3, 4],
}


def build_bio_type_groups(y_label_names: List[str]) -> Dict[str, List[int]]:
    """
    按顺序把 48 维标签切成 6 组：
    [10, 5, 12, 7, 8, 6]
    """
    total_needed = sum(size for _, size in BIO_TYPE_SPECS)
    if len(y_label_names) != total_needed:
        raise ValueError(
            f"当前 Y 标签数量为 {len(y_label_names)}，但生物类型分组要求总数为 {total_needed}。"
        )

    groups = {}
    start = 0
    for name, size in BIO_TYPE_SPECS:
        groups[name] = list(range(start, start + size))
        start += size

    return groups


def build_x_e_groups(x_e_dim: int) -> Dict[str, List[int]]:
    if x_e_dim < 8:
        raise ValueError(f"当前 X_e 维度为 {x_e_dim}，无法构建 1~8 维分组。")
    return X_E_GROUP_SPECS.copy()
