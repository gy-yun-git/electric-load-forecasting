#!/usr/bin/env python3
"""
================================================================================
  基于机器学习的短期电力负荷预测系统
  Short-term Electric Load Forecasting with Machine Learning
================================================================================

项目简介:
  使用 PJM（美国最大区域电网）的真实历史负荷数据，通过多种机器学习模型
  预测未来电力负荷。这是电力系统运行和电力市场交易的核心技术之一。

技术栈:
  - 数据: PJM 逐小时电力负荷数据 (Kaggle) / 高质量模拟数据
  - 模型: 线性回归 / 随机森林 / XGBoost
  - 评估: MAE, RMSE, MAPE

运行方式:
  python main.py                # 自动获取数据（优先真实数据，回退模拟数据）
  python main.py --sample       # 使用模拟数据快速体验（无需下载）
  python main.py --region AEP   # 选择特定区域

作者: [你的名字]
日期: 2025
================================================================================
"""

import sys
import os

# ── 修复 Windows 终端中文乱码 ──────────────────────────
# Windows 终端默认 GBK 编码，Python 源码是 UTF-8 → 输出中文时乱码
# 设置 stdout 为 UTF-8，如果失败则用 GBK 的替换模式（? 替代无法编码的字）
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        sys.stdout.reconfigure(encoding="gbk", errors="replace")

# 将 src 目录加入路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.data import load_data, preprocess_data, get_data_summary
from src.features import prepare_data
from src.train import train_all_models, predict_all, evaluate_all
from src.evaluate import create_all_plots


def main(region="PJM_Load", test_days=30, use_sample=None):
    """
    运行完整的负荷预测流程。

    Args:
        region: 电力区域（仅真实数据时有效）
        test_days: 测试集天数
        use_sample: True=模拟数据, False=真实数据, None=自动
    """
    print("\n" + "=" * 60)
    print("   基于机器学习的短期电力负荷预测系统")
    print("   Short-term Electric Load Forecasting System")
    print("=" * 60)

    # ── 步骤 1: 数据获取 ──────────────────────────────────
    print("\n" + "─" * 40)
    print(" 步骤 1/5: 数据获取")
    print("─" * 40)
    df_raw = load_data(region=region, use_sample=use_sample)

    # ── 步骤 2: 数据预处理 ────────────────────────────────
    print("\n" + "─" * 40)
    print(" 步骤 2/5: 数据预处理")
    print("─" * 40)
    df_clean = preprocess_data(df_raw)
    get_data_summary(df_clean)

    # ── 步骤 3: 特征工程 ──────────────────────────────────
    print("\n" + "─" * 40)
    print(" 步骤 3/5: 特征工程")
    print("─" * 40)
    X_train, X_test, y_train, y_test, feature_names = prepare_data(
        df_clean, test_days=test_days
    )

    # ── 步骤 4: 模型训练与评估 ────────────────────────────
    print("\n" + "─" * 40)
    print(" 步骤 4/5: 模型训练与评估")
    print("─" * 40)
    models = train_all_models(X_train, y_train)
    predictions = predict_all(models, X_test)
    results = evaluate_all(predictions, y_test)

    # ── 步骤 5: 可视化 ────────────────────────────────────
    print("\n" + "─" * 40)
    print(" 步骤 5/5: 生成评估图表")
    print("─" * 40)
    create_all_plots(y_test, predictions, models, feature_names)

    # ── 完成 ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  [OK] 所有步骤完成!")
    print("=" * 60)
    result_dir = os.path.join(os.path.dirname(__file__), "results")
    print(f"\n>> 结果保存在: {result_dir}")
    print("查看图片:")
    print("  - predictions_comparison.png  (预测对比图)")
    print("  - weekly_pattern.png          (日负荷曲线)")
    print("  - feature_importance.png      (特征重要性)")
    print("  - error_distribution.png      (误差分布图)")

    return models, predictions, results


if __name__ == "__main__":
    region = "PJM_Load"
    use_sample = None

    # 解析命令行参数
    args = sys.argv[1:]
    if "--sample" in args:
        use_sample = True
    if "--region" in args:
        idx = args.index("--region")
        if idx + 1 < len(args):
            region = args[idx + 1]

    if use_sample:
        print("[快速体验模式] 使用模拟数据")
    else:
        print(f"[区域: {region}] 将优先尝试下载真实数据")

    main(region=region, use_sample=use_sample)
