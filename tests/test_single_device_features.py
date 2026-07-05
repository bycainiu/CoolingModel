from analysis.device_registry import list_devices
from analysis.single_device_features import build_device_share_series, build_single_device_record


def test_registry_contains_eight_devices():
    devices = list_devices()
    assert len(devices) == 8
    assert {d["device_code"] for d in devices} == {
        "CHP1", "CHP2", "CWP1", "CWP2", "CT1", "CT2", "MC1", "MC2"
    }


def test_build_chp1_feature_uses_single_device_power(sample_point_row):
    row = build_single_device_record(sample_point_row, "CHP1")
    assert row["device_code"] == "CHP1"
    assert row["metric_type"] == "power"
    assert row["y_actual"] == sample_point_row["CHP1_Com.电机功率"]
    assert row["x_feature"] == "freq_chp1"
    assert row["x_value"] == sample_point_row["CHP1_Com.电机频率"]


def test_build_mc1_power_uses_vfd_output(sample_point_row):
    row = build_single_device_record(sample_point_row, "MC1")
    assert row["device_code"] == "MC1"
    assert row["metric_type"] == "power"
    assert row["y_actual"] == sample_point_row["db_CLR_io_MediaCom1.变频器输出功率"]
    assert row["x_feature"] == "plr_proxy"


def test_device_share_for_single_active_pump_is_one_or_zero(sample_point_df):
    df = sample_point_df.copy()
    df["run_flag_chp1"] = 1
    df["run_flag_chp2"] = 0
    df["CHP2_Com.电机频率"] = 0.0
    share1 = build_device_share_series(df, "CHP1")
    share2 = build_device_share_series(df, "CHP2")
    assert share1.iloc[0] == 1.0
    assert share2.iloc[0] == 0.0


def test_device_share_for_dual_ct_uses_frequency_cubic_ratio(sample_point_df):
    df = sample_point_df.copy()
    df["run_flag_ct1"] = 1
    df["run_flag_ct2"] = 1
    share1 = build_device_share_series(df, "CT1").iloc[0]
    share2 = build_device_share_series(df, "CT2").iloc[0]
    expected1 = (31.0 ** 3) / ((31.0 ** 3) + (29.0 ** 3))
    expected2 = (29.0 ** 3) / ((31.0 ** 3) + (29.0 ** 3))
    assert round(share1, 6) == round(expected1, 6)
    assert round(share2, 6) == round(expected2, 6)
