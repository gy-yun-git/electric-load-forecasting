"""
数据获取与预处理模块
====================
数据源优先级（自动尝试）：
  1. Kaggle 缓存（之前下载过）—— 最快
  2. kagglehub 下载 PJM 真实数据 —— 国内可能较慢
  3. 本地模拟数据 —— 离线可用，数据结构与真实数据一致

PJM 覆盖美国东部 13 个州 + 华盛顿特区，是世界上最大的区域电网之一。
真实数据包含多个电力公司的逐小时负荷数据（单位：MW/兆瓦）。
"""

import pandas as pd
import numpy as np
import os
import sys

# 项目数据目录
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)


# ============================================================================
#  方案 A: 从 Kaggle 下载真实 PJM 数据
# ============================================================================

def download_pjm_data_kaggle():
    """
    使用 kagglehub 从 Kaggle 下载 PJM 电力负荷数据。

    kagglehub 可以从 Kaggle 下载公开数据集，无需登录或 API Key。
    国内下载可能较慢（~20 KB/s），约需 5-10 分钟。

    Returns:
        str: 下载后的数据目录路径，失败返回 None
    """
    try:
        import kagglehub

        print("正在从 Kaggle 下载 PJM 电力负荷数据...")
        print("(首次运行需下载约 50MB，国内用户可能较慢，约 5-10 分钟)")
        print("(如网络不佳，可 Ctrl+C 中断，程序会自动使用模拟数据)\n")

        path = kagglehub.dataset_download("robikscube/hourly-energy-consumption")
        print(f"[OK] 数据已下载到: {path}")
        return path

    except ImportError:
        print("[WARN] kagglehub 未安装，跳过 Kaggle 下载")
        print("  安装方法: pip install kagglehub")
        return None
    except KeyboardInterrupt:
        print("\n[WARN] 下载被中断，将使用模拟数据")
        return None
    except Exception as e:
        print(f"[WARN] Kaggle 下载失败: {e}")
        return None


# ============================================================================
#  方案 B: 生成高质量的模拟电力负荷数据
# ============================================================================

def generate_sample_data(years=4):
    """
    生成模拟的电力负荷数据，模拟真实电力负荷的所有关键特征。

    模拟的物理规律（基于电力系统领域知识）：
    1. 日周期：凌晨低、上午升、午后微降、傍晚达峰、深夜回落
    2. 周周期：工作日 > 周末（工业负荷减少）
    3. 年周期：夏季(空调)和冬季(取暖)高于春秋
    4. 随机波动：±5% 的随机噪声（模拟真实负荷的随机性）
    5. 长期趋势：每年微增 1%（模拟经济增长）

    Args:
        years: 生成年数，默认 4 年（与 PJM 真实数据规模相当）

    Returns:
        pd.DataFrame: 模拟的逐小时负荷数据
    """
    print(f"正在生成 {years} 年模拟电力负荷数据（含真实物理规律）...")

    # 生成时间序列
    start_date = f"{2020-years}-01-01"
    end_date = "2020-12-31 23:00:00"
    if years > 1:
        start_date = f"{2020-years+1}-01-01"

    date_range = pd.date_range(start=start_date, end=end_date, freq="h")
    n = len(date_range)
    print(f"  数据点数: {n:,} 条（逐小时）")

    # 基准负荷 (MW) —— 参考 PJM 真实数据规模
    base_load = 30000  # 约 30 GW 基准

    load = np.zeros(n)

    for i in range(n):
        dt = date_range[i]
        hour = dt.hour
        month = dt.month
        weekday = dt.weekday()  # 0=周一

        # 1. 日周期 (最重要)
        #    凌晨低谷 → 上午爬升 → 傍晚高峰 → 深夜回落
        if 0 <= hour < 5:        # 深夜低谷
            daily_factor = -4000 - 2000 * (1 - hour/5)
        elif 5 <= hour < 8:      # 早晨爬升
            progress = (hour - 5) / 3
            daily_factor = -6000 + 7000 * progress
        elif 8 <= hour < 12:     # 上午高位
            daily_factor = 1000 + 1500 * (hour - 8) / 4
        elif 12 <= hour < 17:    # 下午维持
            daily_factor = 2500 - 1500 * (hour - 12) / 5
        elif 17 <= hour < 20:    # 傍晚高峰
            progress = (hour - 17) / 3
            daily_factor = 1000 + 5000 * progress - 2000 * progress**2
        else:                    # 夜间回落
            progress = (hour - 20) / 4
            daily_factor = 4000 - 8000 * progress

        load[i] = base_load + daily_factor

        # 2. 周周期调整
        if weekday >= 5:  # 周末
            load[i] -= 3000  # 周末用电减少约 10%
        elif weekday == 0:  # 周一略低（工业开机需要时间）
            load[i] -= 500

        # 3. 季节周期
        if month in [12, 1, 2]:  # 冬季取暖
            season_factor = 1500 * np.sin(np.pi * (month - 12) / 4)
        elif month in [6, 7, 8]:  # 夏季空调
            season_factor = 2000 * np.sin(np.pi * (month - 6) / 3)
        else:
            season_factor = -1000
        load[i] += season_factor

        # 4. 长期趋势（年均增长 1%）
        year_progress = (dt.year - date_range[0].year) + dt.dayofyear / 365.0
        load[i] *= (1 + 0.01 * year_progress)

        # 5. 随机噪声（±3%）
        np.random.seed(i)  # 固定种子保证可复现
        noise = 1 + 0.03 * np.random.randn()
        load[i] *= noise

    # 构建 DataFrame
    df = pd.DataFrame({
        "Datetime": date_range,
        "Load_MW": load
    })
    df.set_index("Datetime", inplace=True)
    df.sort_index(inplace=True)

    print(f"[OK] 模拟数据生成完成")
    print(f"  时间范围: {df.index.min()} 至 {df.index.max()}")
    print(f"  最大负荷: {df['Load_MW'].max():,.0f} MW")
    print(f"  最小负荷: {df['Load_MW'].min():,.0f} MW")
    print(f"  平均负荷: {df['Load_MW'].mean():,.0f} MW")

    return df


# ============================================================================
#  方案 C: 加载本地缓存/手动放置的数据
# ============================================================================

def load_local_data():
    """
    检查 data 目录下是否有手动放置的 CSV 文件。

    用户可以手动下载 PJM 数据（或任何 CSV 格式的负荷数据）放到 data/ 目录。

    Returns:
        pd.DataFrame or None: 成功加载的数据
    """
    if not os.path.exists(DATA_DIR):
        return None

    csv_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv")]
    if not csv_files:
        return None

    # 尝试加载第一个 CSV
    csv_path = os.path.join(DATA_DIR, csv_files[0])
    try:
        df = pd.read_csv(csv_path)
        if len(df) < 100:
            return None  # 数据太少，不可用

        # 尝试自动检测时间列和负荷列
        time_col = df.columns[0]
        df["Datetime"] = pd.to_datetime(df[time_col])

        # 找数值列
        num_cols = df.select_dtypes(include=[np.number]).columns
        if len(num_cols) == 0:
            return None

        load_col = num_cols[-1]  # 取最后一个数值列
        result = pd.DataFrame({
            "Datetime": df["Datetime"],
            "Load_MW": pd.to_numeric(df[load_col], errors="coerce")
        })
        result.set_index("Datetime", inplace=True)
        result.sort_index(inplace=True)

        print(f"[OK] 从本地加载数据: {csv_path}")
        return result

    except Exception as e:
        print(f"[WARN] 本地数据加载失败: {e}")
        return None


# ============================================================================
#  主入口: 智能选择数据源
# ============================================================================

def load_data(region="PJM_Load", use_sample=None):
    """
    智能加载数据，按优先级自动尝试多种数据源。

    优先级:
    1. data/ 目录下的本地 CSV 文件
    2. kagglehub 缓存（之前下载过）
    3. kagglehub 下载（需要网络）
    4. 生成模拟数据（离线可用）

    Args:
        region: PJM 区域名（模拟数据时忽略此参数）
        use_sample: True=强制使用模拟数据, False=强制使用真实数据,
                    None=自动选择

    Returns:
        pd.DataFrame: 包含 Datetime 索引和 Load_MW 列的 DataFrame
    """
    # ── 强制模拟模式 ──
    if use_sample:
        print("[SAMPLE] 使用模拟数据模式")
        return generate_sample_data()

    # ── 优先级 1: 本地 CSV ──
    print("[INFO] 正在查找本地数据...")
    df = load_local_data()
    if df is not None:
        return df

    # ── 优先级 2 & 3: Kaggle ──
    if use_sample is None:
        print("[INFO] 未找到本地数据，尝试从 Kaggle 下载...")
        print("   (想跳过下载直接用模拟数据？运行: main.py --sample)\n")

        data_path = download_pjm_data_kaggle()
        if data_path is not None:
            # 找到 CSV 文件
            csv_file = None
            for f in os.listdir(data_path):
                if f.endswith(".csv"):
                    csv_file = os.path.join(data_path, f)
                    break

            if csv_file is not None:
                print(f"正在读取: {os.path.basename(csv_file)}")
                df = pd.read_csv(csv_file)

                # 自动检测列名
                time_col = df.columns[0]

                if region not in df.columns:
                    available = [c for c in df.columns if c != time_col]
                    likely = [c for c in available
                              if "total" in c.lower() or "pjm" in c.lower()]
                    region = likely[0] if likely else available[0]
                    print(f"自动选择区域: {region} (可用: {available[:5]}...)")

                result = pd.DataFrame()
                result["Datetime"] = pd.to_datetime(df[time_col])
                result["Load_MW"] = pd.to_numeric(df[region], errors="coerce")
                result.set_index("Datetime", inplace=True)
                result.sort_index(inplace=True)

                print(f"[OK] 真实数据加载成功！区域: {region}")
                print(f"  时间范围: {result.index.min()} ~ {result.index.max()}")
                return result

    # ── 优先级 4: 模拟数据 ──
    print("\n[TIP] 无法获取真实数据，使用高质量模拟数据")
    print("   模拟数据包含真实的日/周/季节用电规律，可用于学习和测试")
    print("   (想用真实数据？下载 PJM 数据后放到 data/ 目录)\n")
    return generate_sample_data()


# ============================================================================
#  数据预处理
# ============================================================================

def preprocess_data(df):
    """
    数据预处理：处理缺失值、异常值。

    Args:
        df: 原始 DataFrame（index 为 Datetime，包含 Load_MW 列）

    Returns:
        pd.DataFrame: 清洗后的 DataFrame
    """
    df = df.copy()

    # 1. 缺失值检查
    missing = df["Load_MW"].isna().sum()
    if missing > 0:
        print(f"  发现 {missing} 个缺失值 ({missing/len(df)*100:.2f}%)，使用线性插值填充")
        df["Load_MW"] = df["Load_MW"].interpolate(method="linear")
        df["Load_MW"] = df["Load_MW"].ffill().bfill()
    else:
        print("  [OK] 未发现缺失值")

    # 2. 异常值检查（使用 3-sigma 规则标记）
    mean = df["Load_MW"].mean()
    std = df["Load_MW"].std()
    outliers = (df["Load_MW"] < mean - 3 * std) | (df["Load_MW"] > mean + 3 * std)
    outlier_count = outliers.sum()
    if outlier_count > 0:
        print(f"  发现 {outlier_count} 个异常值 ({outlier_count/len(df)*100:.2f}%)，使用插值替换")
        df.loc[outliers, "Load_MW"] = np.nan
        df["Load_MW"] = df["Load_MW"].interpolate(method="linear")
    else:
        print("  [OK] 未发现明显异常值")

    # 3. 确保数据频率为小时级
    df = df.asfreq("h")
    df["Load_MW"] = df["Load_MW"].interpolate(method="linear")

    return df


def get_data_summary(df):
    """
    打印数据摘要统计，帮助理解数据特征。

    Args:
        df: 预处理后的 DataFrame
    """
    print("\n" + "=" * 50)
    print("           电力负荷数据摘要")
    print("=" * 50)
    print(f"时间范围:     {df.index.min()} 至 {df.index.max()}")
    print(f"数据点数:     {len(df):,} 条（逐小时）")
    print(f"最大负荷:     {df['Load_MW'].max():,.0f} MW")
    print(f"最小负荷:     {df['Load_MW'].min():,.0f} MW")
    print(f"平均负荷:     {df['Load_MW'].mean():,.0f} MW")
    print(f"负荷标准差:   {df['Load_MW'].std():,.0f} MW")

    # 按月份统计
    monthly = df.resample("ME")["Load_MW"].mean()
    print(f"\n最高负荷月份: {monthly.idxmax().strftime('%Y-%m')} "
          f"({monthly.max():,.0f} MW)")
    print(f"最低负荷月份: {monthly.idxmin().strftime('%Y-%m')} "
          f"({monthly.min():,.0f} MW)")
    print("=" * 50)


if __name__ == "__main__":
    # 测试：加载并预处理数据
    use_sample = "--sample" in sys.argv
    df_raw = load_data(use_sample=use_sample)
    df_clean = preprocess_data(df_raw)
    get_data_summary(df_clean)
