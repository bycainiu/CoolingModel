import sys
import tempfile
import uuid
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def sample_point_row():
    return {
        "time_point": "2026-04-21 12:00:00",
        "CHP1_Com.电机频率": 32.0,
        "CHP2_Com.电机频率": 28.0,
        "CHP1_Com.电机功率": 12.5,
        "CHP2_Com.电机功率": 10.1,
        "CWP1_Com.电机频率": 35.0,
        "CWP2_Com.电机频率": 34.0,
        "CWP1_Com.电机功率": 14.5,
        "CWP2_Com.电机功率": 13.2,
        "CT1_Com.电机频率": 31.0,
        "CT2_Com.电机频率": 29.0,
        "CT1_Com.电机功率": 8.5,
        "CT2_Com.电机功率": 7.6,
        "db_CLR_io_MediaCom1.机组当前运行状态": 2.0,
        "db_CLR_io_MediaCom2.机组当前运行状态": 2.0,
        "db_CLR_io_MediaCom1.频率反馈": 96.0,
        "db_CLR_io_MediaCom2.频率反馈": 88.0,
        "db_CLR_io_MediaCom1.导叶开度反馈": 42.0,
        "db_CLR_io_MediaCom2.导叶开度反馈": 38.0,
        "db_CLR_io_MediaCom1.控制温度": 15.0,
        "db_CLR_io_MediaCom2.控制温度": 15.2,
        "db_CLR_io_MediaCom1.目标温度": 14.0,
        "db_CLR_io_MediaCom2.目标温度": 14.2,
        "db_CLR_io_MediaCom1.设定温度": 14.0,
        "db_CLR_io_MediaCom2.设定温度": 14.2,
        "db_CLR_io_MediaCom1.用户负荷限制值": 100.0,
        "db_CLR_io_MediaCom2.用户负荷限制值": 100.0,
        "db_CLR_io_MediaCom1.冷凝器出水温度": 29.0,
        "db_CLR_io_MediaCom2.冷凝器出水温度": 28.0,
        "db_CLR_io_MediaCom1.冷凝器进水温度": 24.0,
        "db_CLR_io_MediaCom2.冷凝器进水温度": 23.0,
        "db_CLR_io_MediaCom1.冷凝器端温差": 5.0,
        "db_CLR_io_MediaCom2.冷凝器端温差": 5.0,
        "db_CLR_io_MediaCom1.冷凝器饱和温度": 32.0,
        "db_CLR_io_MediaCom2.冷凝器饱和温度": 31.0,
        "db_CLR_io_MediaCom1.冷凝压力": 650.0,
        "db_CLR_io_MediaCom2.冷凝压力": 620.0,
        "db_CLR_io_MediaCom1.蒸发器出水温度": 8.0,
        "db_CLR_io_MediaCom2.蒸发器出水温度": 8.2,
        "db_CLR_io_MediaCom1.蒸发器进水温度": 12.0,
        "db_CLR_io_MediaCom2.蒸发器进水温度": 12.2,
        "db_CLR_io_MediaCom1.蒸发器端温差": 4.0,
        "db_CLR_io_MediaCom2.蒸发器端温差": 4.0,
        "db_CLR_io_MediaCom1.蒸发器饱和温度": 6.0,
        "db_CLR_io_MediaCom2.蒸发器饱和温度": 6.2,
        "db_CLR_io_MediaCom1.蒸发压力": 350.0,
        "db_CLR_io_MediaCom2.蒸发压力": 355.0,
        "db_CLR_io_MediaCom1.排气温度": 40.0,
        "db_CLR_io_MediaCom2.排气温度": 39.0,
        "db_CLR_io_MediaCom1.吸气温度": -20.0,
        "db_CLR_io_MediaCom2.吸气温度": -20.0,
        "db_CLR_io_MediaCom1.排气过热度": 8.0,
        "db_CLR_io_MediaCom2.排气过热度": 8.0,
        "db_CLR_io_MediaCom1.吸气过热度": -13.6,
        "db_CLR_io_MediaCom2.吸气过热度": -13.6,
        "db_CLR_io_MediaCom1.热气旁通阀开度": 0.0,
        "db_CLR_io_MediaCom2.热气旁通阀开度": 0.0,
        "db_CLR_io_MediaCom1.液位阀开度": 0.0,
        "db_CLR_io_MediaCom2.液位阀开度": 0.0,
        "db_CLR_io_MediaCom1.液位反馈": 220.0,
        "db_CLR_io_MediaCom2.液位反馈": 218.0,
        "db_CLR_io_MediaCom1.供油温度": 28.0,
        "db_CLR_io_MediaCom2.供油温度": 27.5,
        "db_CLR_io_MediaCom1.供油压力": 510.0,
        "db_CLR_io_MediaCom2.供油压力": 500.0,
        "db_CLR_io_MediaCom1.压缩机绕组温度": 18.0,
        "db_CLR_io_MediaCom2.压缩机绕组温度": 17.0,
        "db_CLR_io_MediaCom1.再启动需等待": 0.0,
        "db_CLR_io_MediaCom2.再启动需等待": 0.0,
        "db_CLR_io_MediaCom1.变频器输出功率": 105.0,
        "db_CLR_io_MediaCom2.变频器输出功率": 98.0,
        "db_sensors_FT_CH_1.PV": 285.1,
        "db_sensors_FT_CW_1.PV": 347.6,
        "db_sensors_TE_CHS_1.PV": 16.1,
        "db_sensors_TE_CHR_1.PV": 20.2,
        "db_sensors_TE_CWS_1.PV": 14.2,
        "db_sensors_TE_CWR_1.PV": 18.0,
        "db_sensors_PT_CHS_1.PV": 4.3,
        "db_sensors_PT_CHR_1.PV": 3.8,
        "db_sensors_PT_CWS_1.PV": 2.2,
        "db_sensors_PT_CWR_1.PV": 2.7,
        "db_sensors_PT_CHP1_1.PV": 1.0,
        "db_sensors_PT_CHP1_2.PV": 1.3,
        "db_sensors_PT_CHP1_3.PV": 1.7,
        "db_sensors_PT_CHP2_1.PV": 1.1,
        "db_sensors_PT_CHP2_2.PV": 1.4,
        "db_sensors_PT_CHP2_3.PV": 1.8,
        "db_sensors_PT_CWP1_1.PV": 1.2,
        "db_sensors_PT_CWP1_2.PV": 1.5,
        "db_sensors_PT_CWP1_3.PV": 1.9,
        "db_sensors_PT_CWP2_1.PV": 1.1,
        "db_sensors_PT_CWP2_2.PV": 1.4,
        "db_sensors_PT_CWP2_3.PV": 1.8,
        "db_sensors_LT_CT01_1.PV": 70.0,
        "db_sensors_LT_CT02_1.PV": 68.0,
        "db_sensors_TE_CT01_1.PV": 25.0,
        "db_sensors_TE_CT02_1.PV": 24.5,
        "db_valves_MBV_CT01_AC_1.STA_CODE": 1.0,
        "db_valves_MBV_CT01_AC_2.STA_CODE": 1.0,
        "db_valves_MBV_CT02_AC_1.STA_CODE": 1.0,
        "db_valves_MBV_CT02_AC_2.STA_CODE": 1.0,
        "db_valves_MAV_CH_BP.FBK": 20.0,
        "db_valves_MAV_CW_BP.FBK": 25.0,
        "db_valves_MAV_CLR1_CW_1.FBK": 40.0,
        "db_valves_MAV_CLR1_CW_2.FBK": 42.0,
        "db_valves_MAV_CLR2_CW_1.FBK": 38.0,
        "db_valves_MAV_CLR2_CW_2.FBK": 39.0,
        "db_sensors_TE_OUT.PV": 26.5,
        "db_sensors_HT_OUT.PV": 60.0,
        "db_sensors_TS_OUT.PV": 24.0,
    }


@pytest.fixture
def sample_point_df(sample_point_row):
    return pd.DataFrame([sample_point_row])


@pytest.fixture
def local_tmp_path():
    path = Path(tempfile.gettempdir()) / "graybox_model_tests" / str(uuid.uuid4())
    path.mkdir(parents=True, exist_ok=True)
    return path
