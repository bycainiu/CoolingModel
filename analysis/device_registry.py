"""
单设备注册表
"""

DEVICE_REGISTRY = [
    {
        "device_code": "CHP1",
        "device_name": "CHP1 冷冻泵",
        "device_type": "chp",
        "metric_type": "power",
        "default_x_feature": "freq_chp1",
    },
    {
        "device_code": "CHP2",
        "device_name": "CHP2 冷冻泵",
        "device_type": "chp",
        "metric_type": "power",
        "default_x_feature": "freq_chp2",
    },
    {
        "device_code": "CWP1",
        "device_name": "CWP1 冷却泵",
        "device_type": "cwp",
        "metric_type": "power",
        "default_x_feature": "freq_cwp1",
    },
    {
        "device_code": "CWP2",
        "device_name": "CWP2 冷却泵",
        "device_type": "cwp",
        "metric_type": "power",
        "default_x_feature": "freq_cwp2",
    },
    {
        "device_code": "CT1",
        "device_name": "CT1 冷却塔",
        "device_type": "ct",
        "metric_type": "power",
        "default_x_feature": "freq_ct1",
    },
    {
        "device_code": "CT2",
        "device_name": "CT2 冷却塔",
        "device_type": "ct",
        "metric_type": "power",
        "default_x_feature": "freq_ct2",
    },
    {
        "device_code": "MC1",
        "device_name": "MC1 冷机功率",
        "device_type": "chiller",
        "metric_type": "power",
        "default_x_feature": "plr_proxy",
    },
    {
        "device_code": "MC2",
        "device_name": "MC2 冷机功率",
        "device_type": "chiller",
        "metric_type": "power",
        "default_x_feature": "plr_proxy",
    },
]


def list_devices():
    return [item.copy() for item in DEVICE_REGISTRY]


def get_device_config(device_code: str):
    for item in DEVICE_REGISTRY:
        if item["device_code"] == device_code:
            return item.copy()
    raise KeyError(f"未知设备: {device_code}")
