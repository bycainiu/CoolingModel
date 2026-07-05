"""
特征工程入口 - 生成全部四类特征表
"""
from features.chp import generate_features_chp
from features.cwp import generate_features_cwp
from features.ct import generate_features_ct
from features.chiller import generate_features_chiller
from common.logger import setup_logger

logger = setup_logger("features_all")


def generate_all_features(df_dwd: dict) -> dict:
    """
    从 DWD 清洗表生成四类特征表
    参数:
        df_dwd: DWD 层清洗后的 DataFrame
    返回:
        dict: {type: DataFrame}
    """
    results = {}

    for gen_func, name in [
        (generate_features_chp, "chp"),
        (generate_features_cwp, "cwp"),
        (generate_features_ct, "ct"),
        (generate_features_chiller, "chiller"),
    ]:
        try:
            feat_df = gen_func(df_dwd)
            results[name] = feat_df
            logger.info("特征表 %s: %d 行, %d 列", name, len(feat_df), len(feat_df.columns))
        except Exception as e:
            logger.error("特征表 %s 生成失败: %s", name, e)
            results[name] = None

    return results
