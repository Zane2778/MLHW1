import os, sys, time, json, math
import numpy as np
import pandas as pd
from pathlib import Path
from MACRO import *
from functions import *

np.random.seed(RNG_SEED)

macro = pd.read_csv("./data/macros.csv")
read_cols = ['yyyymm'] + MACRO_VARIABLES
assert_cols(macro, read_cols)
macro = macro[read_cols].copy()
macro['yyyymm'] = month_end(macro['yyyymm'], format="%Y%m")
macro = get_data_in_time_range(macro, 'yyyymm', TRAIN_START, TRAIN_END)  # TODO
assert macro.isnull().sum().sum() == 0

features = pd.read_csv("./data/features.csv", nrows=500000)
features['permno'] = features['permno'].astype(str)
features['DATE'] = month_end(features['DATE'])
features = get_data_in_time_range(features, 'DATE', TRAIN_START, TRAIN_END)  # TODO

# sic2 = features['sic2'].apply(lambda x: str(int(x))[:2] if pd.notna(x) else 'NA')# 去重
# sic2 = sic2.drop_duplicates()
# print(len(sic2))
# for s in sic2:
#     print(s)
# exit()

tensor_prod_features_cols = [c for c in features.columns if c not in ['permno','DATE', 'sic2']]
tensor_prod_features = features[['DATE'] + tensor_prod_features_cols]
# print(tensor_prod_features.groupby(['DATE']).groups)  # 输出的是表格的索引，就是行数
# print(tensor_prod_features.groupby(['DATE']).size())
tensor_prod_features = tensor_prod_features.groupby(['DATE']).apply(lambda g: g.fillna(g.median()))  # median就是按列填充中位数
# print(tensor_prod_features.isnull().sum())
# tensor_prod_features = tensor_prod_features.fillna(tensor_prod_features.median())  这个操作违背了原意
tensor_prod_features = tensor_prod_features.reset_index(drop=True)

features[tensor_prod_features_cols] = tensor_prod_features[tensor_prod_features_cols]
print(features[tensor_prod_features_cols].isnull().sum())
for col in features[tensor_prod_features_cols]:
    print(col, features[col].isnull().sum())

# 张量积
features_with_product, product_cols = feature_product(features, tensor_prod_features_cols, "DATE", macro, "yyyymm")
# print(features_with_product)
features_projected = rank_map_and_fill(features_with_product, "DATE", product_cols)
features_projected = pd.concat([features[['permno', 'DATE']], features_projected[product_cols]], axis=1)
print(features_projected)

## 加dummy
# 2 位 SIC 哑变量（若 chars 含 sic2 列）
full_dummy_cols = get_sic2_dummies()
if "sic2" in features.columns:
    sic2_cur = features["sic2"].apply(lambda x: str(int(x))[:2] if pd.notna(x) else "NA")
    dummies = pd.get_dummies(sic2_cur, prefix="sic2")
    # 补齐缺失列并按全集列序重排，保证 label 完整一致
    for col in full_dummy_cols:
        if col not in dummies.columns:
            dummies[col] = 0
    dummies = dummies[full_dummy_cols].astype(np.uint8)
    print('here')
    print(features_projected.shape)
    print(dummies.shape)
    features_projected = pd.concat([features_projected, dummies], axis=1)
else:
    print("⚠️ chars_raw 无 sic2，暂不加入行业哑变量；可在 Step 3 与 crsp_std 合并后再处理。")

print(features_projected)

# 保存为parquet文件
features_projected.to_parquet('./data/processed/920_features.parquet', index=False)