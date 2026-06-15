"""
特征工程模块
============
从原始时间序列负荷数据中提取有意义的特征，供机器学习模型使用。

电力负荷预测的关键特征类型：
1. 时间特征：小时、星期、月份、季节等（捕捉用电周期性规律）
2. 滞后特征：前几小时的负荷值（捕捉短期趋势）
3. 滚动统计：移动平均、标准差（捕捉负荷变化趋势）
"""

import pandas as pd
import numpy as np


def create_time_features(df):
    """
    从 Datetime 索引中提取时间特征。

    电力负荷有很强的时间规律：
    - 一天内：上午和傍晚是用电高峰，深夜是用电低谷
    - 一周内：工作日用电 > 周末用电
    - 一年内：夏季（空调）和冬季（暖气）是用电高峰

    Args:
        df: DataFrame（index 为 Datetime）

    Returns:
        DataFrame: 添加了时间特征的 DataFrame
    """
    df = df.copy()

    # 基础时间特征
    df["Hour"] = df.index.hour                    # 小时 (0-23)
    df["Day"] = df.index.day                      # 日 (1-31)
    df["Month"] = df.index.month                  # 月 (1-12)
    df["Year"] = df.index.year                    # 年份
    df["Weekday"] = df.index.weekday              # 星期几 (0=周一, 6=周日)
    df["Is_Weekend"] = (df["Weekday"] >= 5).astype(int)  # 是否周末

    # 周期性编码：用 sin/cos 表示循环特征
    # 这样 23点(23) 和 0点(0) 在数值上就不会"差很远"
    df["Hour_Sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Hour_Cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
    df["Month_Sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_Cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["Weekday_Sin"] = np.sin(2 * np.pi * df["Weekday"] / 7)
    df["Weekday_Cos"] = np.cos(2 * np.pi * df["Weekday"] / 7)

    # 季节特征
    # 北半球：12-2月冬季，3-5月春季，6-8月夏季，9-11月秋季
    df["Season"] = df["Month"].apply(lambda m:
        {12: 0, 1: 0, 2: 0,   # 冬季
          3: 1, 4: 1, 5: 1,   # 春季
          6: 2, 7: 2, 8: 2,   # 夏季
          9: 3, 10: 3, 11: 3  # 秋季
        }[m])

    # 一天中的时段
    def time_of_day(hour):
        if 5 <= hour < 12:
            return 0  # 上午
        elif 12 <= hour < 17:
            return 1  # 下午
        elif 17 <= hour < 22:
            return 2  # 傍晚（用电高峰）
        else:
            return 3  # 深夜

    df["Time_Of_Day"] = df["Hour"].apply(time_of_day)

    return df


def create_lag_features(df, target_col="Load_MW", lags=None):
    """
    创建滞后特征（t-1, t-2, t-24, t-168 等）。

    滞后特征是时间序列预测最重要的特征：
    - 短期滞后 (1-24h)：前几个小时的负荷 -> 捕捉短期趋势
    - 日滞后 (24h, 48h)：昨天同时段负荷 -> 捕捉日周期
    - 周滞后 (168h)：上周同时段负荷 -> 捕捉周周期

    Args:
        df: DataFrame
        target_col: 目标列名
        lags: 滞后列表，默认 [1, 2, 3, 6, 12, 24, 48, 168]

    Returns:
        DataFrame: 添加了滞后特征的 DataFrame
    """
    if lags is None:
        lags = [1, 2, 3, 6, 12, 24, 48, 168]  # 1小时前, 2小时前, ..., 上周同一时间

    df = df.copy()

    for lag in lags:
        col_name = f"Lag_{lag}h"
        df[col_name] = df[target_col].shift(lag)

    return df


def create_rolling_features(df, target_col="Load_MW", windows=None):
    """
    创建滚动统计特征（移动平均、移动标准差）。

    滚动统计能帮助模型理解负荷趋势和波动性：
    - 移动平均：平滑短期波动，反映趋势
    - 移动标准差：反映负荷波动程度

    Args:
        df: DataFrame
        target_col: 目标列名
        windows: 滚动窗口列表（小时），默认 [6, 12, 24]

    Returns:
        DataFrame: 添加了滚动特征的 DataFrame
    """
    if windows is None:
        windows = [6, 12, 24]

    df = df.copy()

    for window in windows:
        # 滚动均值
        df[f"RollingMean_{window}h"] = df[target_col].rolling(window=window).mean()
        # 滚动标准差
        df[f"RollingStd_{window}h"] = df[target_col].rolling(window=window).std()

    return df


def prepare_data(df, target_col="Load_MW", test_days=30):
    """
    完整的数据准备流程：特征工程 + 数据清洗 + 训练/测试集划分。

    Args:
        df: 原始 DataFrame（index 为 Datetime，包含 Load_MW 列）
        target_col: 目标列名
        test_days: 测试集天数（默认最后30天用于测试）

    Returns:
        tuple: (X_train, X_test, y_train, y_test, feature_names)
    """
    print("\n开始特征工程...")

    # 1. 时间特征
    df = create_time_features(df)
    print(f"  [OK] 时间特征: {len([c for c in df.columns if c not in [target_col]])} 个")

    # 2. 滞后特征
    df = create_lag_features(df, target_col)
    print(f"  [OK] 滞后特征: 8 个 (1h, 2h, 3h, 6h, 12h, 24h, 48h, 168h)")

    # 3. 滚动统计特征
    df = create_rolling_features(df, target_col)
    print(f"  [OK] 滚动特征: 6 个 (6h/12h/24h 均值和标准差)")

    # 4. 删除含 NaN 的行（滞后和滚动特征会产生 NaN）
    before = len(df)
    df = df.dropna()
    after = len(df)
    print(f"  [OK] 删除含 NaN 的行: {before - after} 行 -> 剩余 {after} 行")

    # 5. 划分训练集和测试集（按时间顺序，不能随机打乱！）
    test_size = test_days * 24  # 转换成小时
    train = df.iloc[:-test_size]
    test = df.iloc[-test_size:]

    print(f"\n训练集: {len(train)} 条 ({train.index.min()} ~ {train.index.max()})")
    print(f"测试集: {len(test)} 条 ({test.index.min()} ~ {test.index.max()})")

    # 分离特征和目标
    feature_cols = [c for c in df.columns if c != target_col]
    X_train = train[feature_cols]
    y_train = train[target_col]
    X_test = test[feature_cols]
    y_test = test[target_col]

    print(f"特征数量: {len(feature_cols)}")
    print(f"特征列表: {feature_cols}")

    return X_train, X_test, y_train, y_test, feature_cols


if __name__ == "__main__":
    # 测试特征工程
    from data import load_data, preprocess_data

    df = load_data()
    df = preprocess_data(df)
    X_train, X_test, y_train, y_test, feature_names = prepare_data(df, test_days=30)
    print(f"\n训练特征矩阵形状: {X_train.shape}")
    print(f"测试特征矩阵形状: {X_test.shape}")
