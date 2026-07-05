"""
点位字典加载与标签映射模块
从 point_dictionary.yaml 加载语义映射，提供按设备类别查询的功能
"""
import yaml
from pathlib import Path

from common.logger import setup_logger

logger = setup_logger("point_dict")

_DICT = None


def load_point_dictionary(path: str = None) -> dict:
    """加载点位语义字典"""
    global _DICT
    if _DICT is not None:
        return _DICT

    if path is None:
        path = Path(__file__).parent.parent / "configs" / "point_dictionary.yaml"

    with open(path, "r", encoding="utf-8") as f:
        _DICT = yaml.safe_load(f)

    logger.info("点位字典加载完成")
    return _DICT


def get_columns_by_role(device_type: str, role: str) -> list[dict]:
    """获取指定设备类别、指定角色的所有点位"""
    d = load_point_dictionary()

    if device_type == "system":
        section = d.get("system", {})
        results = []
        for _sub_name, points in section.items():
            if isinstance(points, list):
                for p in points:
                    if p.get("role") == role:
                        results.append(p)
        return results

    section = d.get(device_type, {})
    results = []

    # 遍历所有子分组（slots, pressure_points, level_temp, valves, mc1, mc2 等）
    for _group_name, items in section.items():
        if isinstance(items, list):
            for p in items:
                if p.get("role") == role:
                    results.append(p)

    return results


def get_input_columns(device_type: str) -> list[str]:
    """获取指定设备类别的所有模型输入列名"""
    points = get_columns_by_role(device_type, "input")
    # 加上系统级共享输入
    if device_type != "system":
        sys_points = get_columns_by_role("system", "input")
        points.extend(sys_points)
    return [p["column"] for p in points]


def get_label_columns(device_type: str) -> list[str]:
    """获取指定设备类别的标签列名"""
    points = get_columns_by_role(device_type, "label")
    return [p["column"] for p in points]


def get_column_alias_map(device_type: str) -> dict:
    """获取 column -> alias 映射"""
    d = load_point_dictionary()
    mapping = {}

    section = d.get(device_type, {})
    for _group_name, items in section.items():
        if isinstance(items, list):
            for p in items:
                if "column" in p and "alias" in p:
                    mapping[p["column"]] = p["alias"]

    return mapping


def get_all_columns_with_role(device_type: str) -> list[dict]:
    """获取设备类别下所有带角色标注的点位"""
    return get_columns_by_role(device_type, "input") + \
           get_columns_by_role(device_type, "label") + \
           get_columns_by_role(device_type, "state") + \
           get_columns_by_role(device_type, "exclude")
