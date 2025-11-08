import numpy as np
import pandas as pd
from MACRO import TRAIN_START, TEST_END

def assert_cols(df: pd.DataFrame, cols):
    missing = [c for c in cols if c not in df.columns]
    assert not missing , f"Missing columns: {missing}"

def month_end(s: pd.Series, format=None) -> pd.Series:
    s = s.astype(str)
    if format:
        return pd.to_datetime(s, format=format).dt.to_period("M").dt.to_timestamp("M")
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp("M")

def rank_to_pm1(x: pd.Series) -> pd.Series:
    r = x.rank(method="average", pct=True)
    return 2.0 * r - 1.0

def get_data_in_time_range(data: pd.DataFrame, date_col_name: str, start_date: str, end_date: str):
    # 确保日期列是 datetime 类型
    data[date_col_name] = pd.to_datetime(data[date_col_name])
    assert data[date_col_name].dtype == 'datetime64[ns]', f"Date column {date_col_name} must be datetime type"
    # 转换开始日期和结束日期为 datetime 类型
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    return data[(data[date_col_name] >= start_date) & (data[date_col_name] <= end_date)]

def feature_product(features: pd.DataFrame, feat_cols: list, date_col_name: str, macro: pd.DataFrame, macro_date_col_name: str):
    print('Producting...')
    group_features = features[[date_col_name] + feat_cols].groupby(date_col_name)
    result_list = []
    product_cols_recoreded = False
    product_cols = []
    from tqdm import tqdm
    for dt, g in tqdm(group_features, desc="Product"):
        # 在macro中找对应的日期
        macro_dt = macro[macro[macro_date_col_name] == dt]
        assert not macro_dt.empty, f"Macro data is empty for date {dt}"
        assert len(macro_dt) == 1, f"Macro data has more than one row for date {dt}"
        macro_cols = [c for c in macro_dt.columns if c not in [macro_date_col_name]]
        new_cols = {}
        for feat_col in feat_cols:
            for macro_col in macro_cols:
                if not product_cols_recoreded:
                    product_cols.append(feat_col + '_x_' + macro_col)
                new_cols[feat_col + '_x_' + macro_col] = g[feat_col] * macro_dt[macro_col].values[0]
        product_cols_recoreded = True
        # 一次性添加所有列
        g_with_interactions = pd.concat([g, pd.DataFrame(new_cols, index=g.index)], axis=1)
        result_list.append(g_with_interactions)
    
    res = pd.concat(result_list, ignore_index=True)
    # res.to_csv('./data/features_product.csv', index=False)
    print('Producted.')
    return res, product_cols


def rank_map_and_fill(df, date_col: str, value_cols: list):
    """
    按 date_col 分组：
      1) 对 value_cols 组内做百分位映射：2 * rank(pct=True) - 1
      2) 用组内中位数填充 NaN
    返回一个新的 DataFrame
    """
    print('Projecting...')
    out = df.copy()
    g = out.groupby(date_col, group_keys=False)

    # 先做组内百分位映射（NaN 会保留为 NaN）
    mapped = g[value_cols].transform(lambda s: 2 * s.rank(pct=True, method="average") - 1)

    # 计算组内中位数用于回填
    med = g[value_cols].transform("median")

    # 用中位数填充 NaN
    out[value_cols] = mapped.fillna(med)
    print('Projected.')
    return out


def get_sic2_dummies():
    all_sic2_vals = set()
    for chunk in pd.read_csv("./data/features.csv", usecols=["DATE", "sic2"], chunksize=1_000_000):
        chunk["DATE"] = month_end(chunk["DATE"])                                   # -> datetime 月末
        chunk = get_data_in_time_range(chunk, "DATE", TRAIN_START, TEST_END)       # 过滤到训练起点-测试终点
        vals = chunk["sic2"].apply(lambda x: str(int(x))[:2] if pd.notna(x) else "NA").dropna().unique()
        all_sic2_vals.update(vals.tolist())

    full_dummy_cols = [f"sic2_{v}" for v in sorted(all_sic2_vals)]
    return full_dummy_cols
