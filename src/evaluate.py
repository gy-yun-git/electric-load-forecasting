"""
评估与可视化模块
================
绘制预测结果图表，直观展示模型效果。

图表类型：
1. 预测 vs 实际对比图 —— 看模型预测准不准
2. 特征重要性图 —— 看哪些特征对预测最有帮助
3. 残差分布图 —— 看误差是否呈正态分布
"""

import os
import numpy as np

# 使用非交互后端，避免 plt.show() 阻塞程序
# (在 Jupyter 中运行时，notebook 会自动切换回交互后端)
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 结果保存目录
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def plot_predictions(y_test, predictions, save=True):
    """
    绘制各模型预测值与实际值的对比图。

    Args:
        y_test: 实际负荷值
        predictions: 各模型预测值字典
        save: 是否保存图片
    """
    fig, axes = plt.subplots(len(predictions), 1, figsize=(14, 4 * len(predictions)))
    if len(predictions) == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, predictions.items()):
        # 只显示前 168 小时（7天），太多看不清
        n_show = min(168, len(y_test))
        x = range(n_show)

        ax.plot(x, y_test.values[:n_show], "k-", linewidth=1.5, label="实际值", alpha=0.8)
        ax.plot(x, y_pred[:n_show], "r--", linewidth=1, label=f"{name} 预测", alpha=0.8)
        ax.fill_between(x, y_test.values[:n_show], y_pred[:n_show],
                         alpha=0.2, color="gray", label="误差")

        # 计算这段的误差
        mae_seg = np.mean(np.abs(y_test.values[:n_show] - y_pred[:n_show]))
        ax.set_title(f"{name} | MAE = {mae_seg:,.0f} MW", fontsize=13, fontweight="bold")
        ax.set_xlabel("小时")
        ax.set_ylabel("负荷 (MW)")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, "predictions_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"\n预测对比图已保存: {path}")

    plt.show()


def plot_weekly_pattern(y_test, predictions, save=True):
    """
    绘制一周逐小时的预测 vs 实际对比。

    将测试集的实际值和预测值按小时取平均，展示一天的
    典型用电曲线（和预测曲线），清晰显示模型在不同时段的表现。

    Args:
        y_test: 实际负荷值
        predictions: 各模型预测值字典（取第一个模型）
        save: 是否保存图片
    """
    # 取第一个模型的预测
    model_name = list(predictions.keys())[0]
    y_pred = predictions[model_name]

    # 按小时取平均
    hours = np.arange(24)
    actual_hourly = y_test.groupby(y_test.index.hour).mean()
    # 对预测值也按小时取平均
    pred_series = type(y_test)(y_pred, index=y_test.index)
    pred_hourly = pred_series.groupby(pred_series.index.hour).mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(hours, actual_hourly.values, "ko-", linewidth=2, markersize=6, label="实际值")
    ax.plot(hours, pred_hourly.values, "r^--", linewidth=2, markersize=6, label=f"{model_name} 预测")

    ax.fill_between(hours, actual_hourly.values, pred_hourly.values,
                     alpha=0.15, color="orange")

    ax.set_xlabel("小时", fontsize=12)
    ax.set_ylabel("平均负荷 (MW)", fontsize=12)
    ax.set_title("典型日负荷曲线 — 实际 vs 预测", fontsize=14, fontweight="bold")
    ax.set_xticks(range(0, 24, 2))
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # 标注高峰时段
    ax.axvspan(17, 21, alpha=0.08, color="red", label="_晚高峰")
    ax.text(19, ax.get_ylim()[1] * 0.95, "晚高峰", ha="center", fontsize=10, color="red", alpha=0.6)

    plt.tight_layout()

    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, "weekly_pattern.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"日负荷曲线图已保存: {path}")

    plt.show()


def plot_feature_importance(models, feature_names, top_n=15, save=True):
    """
    绘制特征重要性图（仅适用于树模型）。

    特征重要性说明：
    - 重要性越高，说明这个特征对负荷预测越关键
    - 通常时间特征（小时、月份）和滞后特征（24h前负荷）最重要
    - 如果某个特征重要性为 0，可以考虑删除它来简化模型

    Args:
        models: 模型字典
        feature_names: 特征名列表
        top_n: 显示前 N 个重要特征
        save: 是否保存图片
    """
    # 找到有特征重要性的模型
    tree_models = {}
    for name, model in models.items():
        if hasattr(model, "feature_importances_"):
            tree_models[name] = model.feature_importances_

    if not tree_models:
        print("没有树模型，跳过特征重要性图")
        return

    n_models = len(tree_models)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 6))
    if n_models == 1:
        axes = [axes]

    for ax, (name, importances) in zip(axes, tree_models.items()):
        # 取前 top_n 个最重要的特征
        indices = np.argsort(importances)[-top_n:]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]

        colors = plt.cm.Blues(0.3 + 0.7 * top_importances / top_importances.max())
        ax.barh(range(len(top_features)), top_importances, color=colors)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features, fontsize=9)
        ax.set_xlabel("重要性", fontsize=11)
        ax.set_title(f"{name}\n特征重要性 Top {top_n}", fontsize=12, fontweight="bold")
        ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()

    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, "feature_importance.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"特征重要性图已保存: {path}")

    plt.show()


def plot_error_distribution(y_test, predictions, save=True):
    """
    绘制各模型预测误差的分布直方图。

    好的预测模型误差应呈正态分布，均值为 0（无系统偏差）。
    如果误差分布偏向一侧，说明模型系统性高估或低估。

    Args:
        y_test: 实际值
        predictions: 预测值字典
        save: 是否保存图片
    """
    fig, axes = plt.subplots(1, len(predictions), figsize=(6 * len(predictions), 4))
    if len(predictions) == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, predictions.items()):
        errors = y_test.values - y_pred
        ax.hist(errors, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
        ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="零误差线")
        ax.axvline(np.mean(errors), color="orange", linestyle="-", linewidth=1.5,
                   label=f"均值 = {np.mean(errors):,.0f} MW")

        ax.set_xlabel("预测误差 (MW)", fontsize=11)
        ax.set_ylabel("频次", fontsize=11)
        ax.set_title(f"{name}\n误差分布", fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, "error_distribution.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"误差分布图已保存: {path}")

    plt.show()


def create_all_plots(y_test, predictions, models, feature_names):
    """
    生成所有评估图表。

    Args:
        y_test: 实际值
        predictions: 预测值字典
        models: 模型字典
        feature_names: 特征名列表
    """
    print("\n正在生成评估图表...")

    print("  1/4 预测对比图...")
    plot_predictions(y_test, predictions)

    print("  2/4 日负荷曲线图...")
    plot_weekly_pattern(y_test, predictions)

    print("  3/4 特征重要性图...")
    plot_feature_importance(models, feature_names)

    print("  4/4 误差分布图...")
    plot_error_distribution(y_test, predictions)

    print(f"\n所有图表已保存到: {RESULTS_DIR}")


if __name__ == "__main__":
    # 测试可视化
    from data import load_data, preprocess_data
    from features import prepare_data
    from train import train_all_models, predict_all

    df = load_data()
    df = preprocess_data(df)
    X_train, X_test, y_train, y_test, feature_names = prepare_data(df, test_days=30)
    models = train_all_models(X_train, y_train)
    preds = predict_all(models, X_test)

    create_all_plots(y_test, preds, models, feature_names)
