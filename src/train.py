"""
模型训练模块
============
训练多种机器学习模型用于电力负荷预测，并对比效果。

模型选择理由：
1. 线性回归（基线模型）——最简单的模型，作为对比基准
2. 随机森林          ——非线性模型，能捕捉复杂关系，鲁棒性好
3. XGBoost           ——工业界最常用的梯度提升模型，预测精度高
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings("ignore")


def train_linear_regression(X_train, y_train):
    """
    训练线性回归模型（基线模型）。

    线性回归是最简单的模型，用作性能对比的基准。
    如果复杂模型不比线性回归好很多，说明特征可能需要改进。

    Args:
        X_train: 训练特征
        y_train: 训练目标

    Returns:
        tuple: (训练好的模型, 训练时间)
    """
    import time

    print("\n正在训练线性回归...")
    model = LinearRegression()
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"  线性回归训练完成，耗时: {elapsed:.2f} 秒")

    return model


def train_random_forest(X_train, y_train, n_estimators=100):
    """
    训练随机森林模型。

    随机森林通过多棵决策树投票，能自动处理非线性关系。
    适合电力负荷这种有时变、非线性的数据。

    Args:
        X_train: 训练特征
        y_train: 训练目标
        n_estimators: 决策树数量

    Returns:
        tuple: (训练好的模型, 训练时间)
    """
    import time

    print(f"\n正在训练随机森林 (n_estimators={n_estimators})...")
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=15,          # 限制深度防止过拟合
        min_samples_split=5,   # 节点最少样本数
        random_state=42,       # 随机种子（保证结果可复现）
        n_jobs=-1              # 使用所有CPU核心
    )
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"  随机森林训练完成，耗时: {elapsed:.2f} 秒")

    return model


def train_xgboost(X_train, y_train, n_estimators=100):
    """
    训练 XGBoost 模型。

    XGBoost 是梯度提升算法的工程优化版，在许多预测竞赛中表现优异。
    它在电力负荷预测中是工业界的主流选择。

    Args:
        X_train: 训练特征
        y_train: 训练目标
        n_estimators: 提升轮数

    Returns:
        tuple: (训练好的模型, 训练时间)
    """
    import time
    from xgboost import XGBRegressor

    print(f"\n正在训练 XGBoost (n_estimators={n_estimators})...")
    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=6,           # XGBoost 通常用较浅的树
        learning_rate=0.1,     # 学习率
        subsample=0.8,         # 每棵树用 80% 样本（防过拟合）
        colsample_bytree=0.8,  # 每棵树用 80% 特征
        random_state=42,
        verbosity=0            # 不输出训练日志
    )
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    print(f"  XGBoost 训练完成，耗时: {elapsed:.2f} 秒")

    return model


def train_all_models(X_train, y_train):
    """
    训练所有模型，返回模型字典。

    Args:
        X_train: 训练特征
        y_train: 训练目标

    Returns:
        dict: {"模型名": 模型对象}
    """
    models = {}

    # 基线模型：线性回归
    models["线性回归 (Linear)"] = train_linear_regression(X_train, y_train)

    # 非线性模型：随机森林
    models["随机森林 (RF)"] = train_random_forest(X_train, y_train)

    # 集成模型：XGBoost
    models["XGBoost"] = train_xgboost(X_train, y_train)

    return models


def predict_all(models, X_test):
    """
    用所有模型进行预测。

    Args:
        models: 模型字典
        X_test: 测试特征

    Returns:
        dict: {"模型名": 预测值数组}
    """
    predictions = {}
    for name, model in models.items():
        predictions[name] = model.predict(X_test)
    return predictions


def evaluate_all(predictions, y_test):
    """
    评估所有模型的预测效果。

    评估指标说明：
    - MAE (Mean Absolute Error): 平均绝对误差
      预测值与实际值差多少 MW，最直观的指标
    - RMSE (Root Mean Squared Error): 均方根误差
      对大误差更敏感（平方后放大），适合检测"离谱的预测"
    - MAPE (Mean Absolute Percentage Error): 平均绝对百分比误差
      用百分比表示，方便理解（如 "平均误差 2.5%"）

    Args:
        predictions: 预测值字典
        y_test: 实际值
    """
    print("\n" + "=" * 70)
    print("                    模型评估结果对比")
    print("=" * 70)
    print(f"{'模型':<22} {'MAE (MW)':>10} {'RMSE (MW)':>10} {'MAPE (%)':>10}")
    print("-" * 70)

    results = {}
    for name, y_pred in predictions.items():
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        # MAPE: 避免除以零
        mape = np.mean(np.abs((y_test - y_pred) / np.maximum(y_test, 1))) * 100

        print(f"{name:<22} {mae:>10,.0f} {rmse:>10,.0f} {mape:>9.2f}%")
        results[name] = {"MAE": mae, "RMSE": rmse, "MAPE": mape}

    print("-" * 70)

    # 找出最佳模型
    best = min(results.items(), key=lambda x: x[1]["RMSE"])
    print(f"\n[最佳模型] {best[0]} (RMSE = {best[1]['RMSE']:,.0f} MW)")

    return results


if __name__ == "__main__":
    # 测试训练模块
    from data import load_data, preprocess_data
    from features import prepare_data

    df = load_data()
    df = preprocess_data(df)
    X_train, X_test, y_train, y_test, _ = prepare_data(df, test_days=30)

    models = train_all_models(X_train, y_train)
    preds = predict_all(models, X_test)
    evaluate_all(preds, y_test)
