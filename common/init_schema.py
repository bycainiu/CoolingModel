"""
DDL - 元数据表、结果表、模型版本表
"""

# 模型注册表
DDL_MODEL_REGISTRY = """
CREATE TABLE IF NOT EXISTS `model_registry` (
    `id` INT AUTO_INCREMENT PRIMARY KEY,
    `model_name` VARCHAR(100) NOT NULL COMMENT '模型名称',
    `model_type` VARCHAR(50) NOT NULL COMMENT '设备类别: chiller/chp/cwp/ct',
    `version` VARCHAR(20) NOT NULL COMMENT '模型版本号',
    `status` VARCHAR(20) DEFAULT 'draft' COMMENT 'draft/trained/active/deprecated',
    `sample_count` INT DEFAULT 0 COMMENT '训练样本数',
    `feature_count` INT DEFAULT 0 COMMENT '特征数',
    `train_start` DATETIME COMMENT '训练数据起始时间',
    `train_end` DATETIME COMMENT '训练数据结束时间',
    `r2_train` FLOAT COMMENT '训练集R²',
    `r2_val` FLOAT COMMENT '验证集R²',
    `r2_test` FLOAT COMMENT '测试集R²',
    `mae_test` FLOAT COMMENT '测试集MAE',
    `rmse_test` FLOAT COMMENT '测试集RMSE',
    `mape_test` FLOAT COMMENT '测试集MAPE',
    `model_path` VARCHAR(500) COMMENT '模型文件路径',
    `physics_params_path` VARCHAR(500) COMMENT '机理参数文件路径',
    `config_json` TEXT COMMENT '模型训练配置JSON',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
    `updated_at` DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    UNIQUE KEY `uk_model_version` (`model_name`, `version`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='模型注册表';
"""

# 预测结果表
DDL_PREDICTION_RESULT = """
CREATE TABLE IF NOT EXISTS `prediction_result` (
    `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
    `model_type` VARCHAR(50) NOT NULL COMMENT '设备类别',
    `model_version` VARCHAR(20) NOT NULL COMMENT '模型版本',
    `time_point` DATETIME NOT NULL COMMENT '数据时间点',
    `y_actual` FLOAT COMMENT '实际值',
    `y_predict` FLOAT COMMENT '预测值',
    `y_physics` FLOAT COMMENT '机理基线值',
    `y_residual` FLOAT COMMENT '残差修正值',
    `abs_error` FLOAT COMMENT '绝对误差',
    `rel_error` FLOAT COMMENT '相对误差',
    `status` VARCHAR(20) DEFAULT 'normal' COMMENT 'normal/warning/anomaly',
    `confidence` VARCHAR(20) DEFAULT 'high' COMMENT 'high/medium/low',
    `in_domain` TINYINT DEFAULT 1 COMMENT '是否在训练域内',
    `run_mode` VARCHAR(20) COMMENT '运行模式: single/dual',
    `features_json` TEXT COMMENT '输入特征快照JSON',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX `idx_model_time` (`model_type`, `time_point`),
    INDEX `idx_status` (`model_type`, `status`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='预测结果表';
"""

# 模型版本表
DDL_MODEL_VERSION = """
CREATE TABLE IF NOT EXISTS `model_version` (
    `id` INT AUTO_INCREMENT PRIMARY KEY,
    `model_type` VARCHAR(50) NOT NULL COMMENT '设备类别',
    `version` VARCHAR(20) NOT NULL COMMENT '版本号',
    `is_active` TINYINT DEFAULT 0 COMMENT '是否当前激活版本',
    `changelog` TEXT COMMENT '版本变更说明',
    `activated_at` DATETIME COMMENT '激活时间',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY `uk_type_version` (`model_type`, `version`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='模型版本表';
"""

# 训练域配置表
DDL_TRAINING_DOMAIN = """
CREATE TABLE IF NOT EXISTS `training_domain` (
    `id` INT AUTO_INCREMENT PRIMARY KEY,
    `model_type` VARCHAR(50) NOT NULL COMMENT '设备类别',
    `feature_name` VARCHAR(100) NOT NULL COMMENT '特征名',
    `min_value` FLOAT COMMENT '训练域最小值',
    `max_value` FLOAT COMMENT '训练域最大值',
    `version` VARCHAR(20) COMMENT '对应模型版本',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY `uk_type_feature_ver` (`model_type`, `feature_name`, `version`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='训练域配置表';
"""

# 异常阈值配置表
DDL_ANOMALY_THRESHOLD = """
CREATE TABLE IF NOT EXISTS `anomaly_threshold` (
    `id` INT AUTO_INCREMENT PRIMARY KEY,
    `model_type` VARCHAR(50) NOT NULL COMMENT '设备类别',
    `level` VARCHAR(20) NOT NULL COMMENT 'warning/anomaly',
    `abs_threshold` FLOAT COMMENT '绝对误差阈值',
    `rel_threshold` FLOAT COMMENT '相对误差阈值',
    `consecutive_count` INT DEFAULT 5 COMMENT '连续点数',
    `version` VARCHAR(20) COMMENT '对应模型版本',
    `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY `uk_type_level_ver` (`model_type`, `level`, `version`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='异常阈值配置表';
"""

ALL_DDL = [
    DDL_MODEL_REGISTRY,
    DDL_PREDICTION_RESULT,
    DDL_MODEL_VERSION,
    DDL_TRAINING_DOMAIN,
    DDL_ANOMALY_THRESHOLD,
]


def init_all_tables():
    """执行所有建表语句"""
    from common.database import execute_sql
    for ddl in ALL_DDL:
        execute_sql(ddl)
    print("所有元数据表创建完成")


if __name__ == "__main__":
    init_all_tables()
