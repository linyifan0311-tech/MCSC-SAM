import os
os.environ["PYTHONWARNINGS"] = "ignore"  # 关键：让 joblib 启动的所有子进程都静音
import warnings
from itertools import product

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings('ignore')
warnings.filterwarnings("ignore", category=ConvergenceWarning)
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

# ==========================================
# 0. 全局路径与超参数配置
# ==========================================
BASE_DIR = r"I:\pinghemiyou\cailiao\train\new_reviewer\MCSC-SAM\nonedge"
INPUT_CSV = os.path.join(BASE_DIR, "Comprehensive_Traits_Report.csv")

RANDOM_STATE = 42
OUTER_SPLITS = 5              # 外层交叉验证折数（仅用于无偏打分）
INNER_SPLITS = 5              # 内层交叉验证折数（仅用于超参数和 K 寻优）
SIG_P_THRESHOLD = 0.05        # 折内 Pearson 显著性过滤阈值
STRICT_RESID_THRESHOLD = None  # 折内 OLS 学生化残差阈值；设为 None 则不做残差剔除
N_JOBS = -1                   # 并行 CPU 核数（-1 使用全部核心）

# 与论文 Table 9 对应的特征元信息映射（维度、全称、符号）
TRAIT_METADATA = {
    'max_height': ('3D Structural Parameters', 'Maximum Tree Height', 'H_max'),
    'east_west_crown': ('3D Structural Parameters', 'East-West Crown Width', 'W_EW'),
    'north_south_crown': ('3D Structural Parameters', 'North-South Crown Width', 'W_NS'),
    'crown_diameter': ('3D Structural Parameters', 'Crown Diameter', 'D_crown'),
    'crown_proj_area': ('3D Structural Parameters', 'Crown Projection Area', 'S_proj'),
    'crown_volume': ('3D Structural Parameters', 'Crown Volume', 'V_crown'),
    'crown_surface_area': ('3D Structural Parameters', 'Crown Surface Area', 'S_crown'),
    'VARI': ('2D Physiological Indices', 'Visible Atmospherically Resistant Index', 'VARI'),
    'ExG': ('2D Physiological Indices', 'Excess Green Index', 'ExG'),
    'ExR': ('2D Physiological Indices', 'Excess Red Index', 'ExR'),
    'GLI': ('2D Physiological Indices', 'Green Leaf Index', 'GLI'),
    'NDYI': ('2D Physiological Indices', 'Normalized Difference Yellowness Index', 'NDYI'),
    'NVI': ('2D Physiological Indices', 'Normalized Vegetation Index', 'NVI'),
    'texture_contrast': ('2D Physiological Indices', 'GLCM Contrast', 'Contrast'),
    'texture_correlation': ('2D Physiological Indices', 'GLCM Correlation', 'Correlation'),
    'texture_energy': ('2D Physiological Indices', 'GLCM Energy', 'Energy'),
    'texture_entropy': ('2D Physiological Indices', 'GLCM Entropy', 'Entropy'),
    'lai': ('Internal Canopy Density', 'Leaf Area Index', 'LAI'),
    'leaf_density': ('Internal Canopy Density', 'Leaf Density', 'Leaf Density'),
}


# ==========================================
# 工具函数
# ==========================================
def get_sig_stars(p_val):
    if p_val < 0.001:
        return '***'
    elif p_val < 0.01:
        return '**'
    elif p_val < 0.05:
        return '*'
    return 'ns'


def format_p_academic(p_val):
    return '< 0.001' if p_val < 0.001 else f'{p_val:.4f}'


def iter_param_grid(param_dict):
    keys = list(param_dict.keys())
    values = [param_dict[k] for k in keys]
    for comb in product(*values):
        yield dict(zip(keys, comb))


def fit_ols_and_clean_train(X_train_df, y_train_ser, threshold=STRICT_RESID_THRESHOLD):
    """
    仅在当前训练折内部拟合 OLS 并计算内部学生化残差，剔除训练折内的异常样本。
    当 threshold 为 None 或自由度不足时，不剔除样本。
    """
    if threshold is None or np.isinf(threshold):
        valid_mask = np.ones(len(y_train_ser), dtype=bool)
        return X_train_df.reset_index(drop=True), y_train_ser.reset_index(drop=True), valid_mask

    # 防止小样本子集（例如共同子集的内层训练折）自由度不足导致 OLS 崩溃
    if len(X_train_df) <= X_train_df.shape[1] + 5:
        valid_mask = np.ones(len(y_train_ser), dtype=bool)
        return X_train_df.reset_index(drop=True), y_train_ser.reset_index(drop=True), valid_mask

    X_ols = sm.add_constant(X_train_df, has_constant='add')
    ols_model = sm.OLS(y_train_ser.values, X_ols).fit()
    student_resid = ols_model.get_influence().resid_studentized_internal
    valid_mask = np.isfinite(student_resid) & (np.abs(student_resid) < threshold)

    # 极端兜底：防止过滤后训练样本过少
    if valid_mask.sum() < max(10, int(0.5 * len(y_train_ser))):
        valid_mask = np.ones(len(y_train_ser), dtype=bool)

    return (
        X_train_df.loc[valid_mask].reset_index(drop=True),
        y_train_ser.loc[valid_mask].reset_index(drop=True),
        valid_mask
    )


def select_and_rank_features_in_fold(X_train_clean, y_train_clean, p_threshold=SIG_P_THRESHOLD):
    """
    在单个训练折内部完全独立地执行：
    1) 计算每个特征与产量的 Pearson r 和双侧 t 检验 p 值
    2) 保留显著相关特征 (p < p_threshold)
    3) 使用随机森林评估当前训练折内的特征重要性并降序排列
    """
    sig_features = []
    corr_stats = {}

    for col in X_train_clean.columns:
        x_vals = X_train_clean[col].values
        y_vals = y_train_clean.values
        if np.std(x_vals) < 1e-12 or np.std(y_vals) < 1e-12:
            r_val, p_val = 0.0, 1.0
        else:
            r_val, p_val = pearsonr(x_vals, y_vals)
            if not np.isfinite(r_val) or not np.isfinite(p_val):
                r_val, p_val = 0.0, 1.0
        corr_stats[col] = (r_val, p_val)
        if p_val < p_threshold:
            sig_features.append(col)

    if len(sig_features) == 0:
        sig_features = sorted(corr_stats.keys(), key=lambda c: corr_stats[c][1])[:3]

    rf_eval = RandomForestRegressor(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1)
    rf_eval.fit(X_train_clean[sig_features], y_train_clean.values)
    importances = pd.Series(rf_eval.feature_importances_, index=sig_features).sort_values(ascending=False)
    ranked_feats = importances.index.tolist()

    return ranked_feats, importances, corr_stats


def prepare_fold_bundle(X_tr_raw, y_tr_raw, X_va_raw, y_va_raw, resid_threshold=STRICT_RESID_THRESHOLD):
    """对任意一个 (训练折, 验证折) 对执行严格无泄露的折内预处理与特征排序"""
    tr_means = X_tr_raw.mean()
    X_tr_imp = X_tr_raw.fillna(tr_means).reset_index(drop=True)
    X_va_imp = X_va_raw.fillna(tr_means).reset_index(drop=True)
    y_tr_reset = y_tr_raw.reset_index(drop=True)
    y_va_reset = y_va_raw.reset_index(drop=True)

    X_tr_clean, y_tr_clean, tr_valid_mask = fit_ols_and_clean_train(
        X_tr_imp, y_tr_reset, threshold=resid_threshold
    )
    ranked_feats, rf_importances, corr_stats = select_and_rank_features_in_fold(
        X_tr_clean, y_tr_clean, p_threshold=SIG_P_THRESHOLD
    )

    return {
        'X_tr_clean': X_tr_clean,
        'y_tr_clean': y_tr_clean,
        'X_va': X_va_imp,
        'y_va': y_va_reset,
        'tr_valid_mask': tr_valid_mask,
        'ranked_feats': ranked_feats,
        'rf_importances': rf_importances,
        'corr_stats': corr_stats
    }


def evaluate_inner_param_combo(base_model, params, inner_bundles, candidate_k_list):
    """
    在单个外层折的 5 个内层折上，计算某组超参数在每个候选 K 下的内层袋外 R²。
    每个内层折仅使用自己折内筛出的 ranked_feats[:k]。
    """
    k_scores = {}
    for k in candidate_k_list:
        y_true_all = []
        y_pred_all = []
        for ib in inner_bundles:
            k_eff = min(k, len(ib['ranked_feats']))
            curr_feats = ib['ranked_feats'][:k_eff]
            est = clone(base_model).set_params(**params)
            est.fit(ib['X_tr_clean'][curr_feats], ib['y_tr_clean'].values)
            preds = est.predict(ib['X_va'][curr_feats])
            y_true_all.append(ib['y_va'].values)
            y_pred_all.append(preds)
        k_scores[k] = r2_score(np.concatenate(y_true_all), np.concatenate(y_pred_all))
    return params, k_scores


def get_model_params():
    """7 个回归模型及其候选超参数空间（子模型内部设 n_jobs=1，由外层 joblib 统一并行）"""
    return {
        "Gradient Boosting": {
            "model": GradientBoostingRegressor(random_state=RANDOM_STATE),
            "params": {
                'n_estimators': [200, 250],
                'max_depth': [4, 5],
                'learning_rate': [0.01, 0.03]
            }
        },
        "Random Forest": {
            "model": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            "params": {
                'n_estimators': [200, 250],
                'max_depth': [4, 5],
                'min_samples_leaf': [1, 2]
            }
        },
        "XGBoost": {
            "model": XGBRegressor(random_state=RANDOM_STATE, objective='reg:squarederror', n_jobs=1),
            "params": {
                'n_estimators': [200, 250],
                'max_depth': [4, 5],
                'learning_rate': [0.01, 0.03],
                'subsample': [0.8, 1.0]
            }
        },
        "KNN Regression": {
            "model": Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsRegressor())]),
            "params": {
                'knn__n_neighbors': [2, 3],
                'knn__weights': ['uniform', 'distance'],
                'knn__p': [1]
            }
        },
        "Neural Network (MLP)": {
            "model": Pipeline([
                ('scaler', StandardScaler()),
                ('mlp', MLPRegressor(solver='lbfgs', max_iter=1500, random_state=RANDOM_STATE))
            ]),
            "params": {
                'mlp__hidden_layer_sizes': [(50,), (100,), (50, 50)],
                'mlp__activation': ['relu', 'tanh'],
                'mlp__alpha': [0.001, 0.01]
            }
        },
        "ElasticNet": {
            "model": Pipeline([('scaler', StandardScaler()), ('enet', ElasticNet(random_state=RANDOM_STATE))]),
            "params": {
                'enet__alpha': [0.01, 0.05, 0.1, 1.0, 2.0, 5.0],
                'enet__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
            }
        },
        "Ridge Regression": {
            "model": Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(random_state=RANDOM_STATE))]),
            "params": {
                'ridge__alpha': [0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
            }
        }
    }


def main():
    # ==========================================
    # 1. 加载与基础预处理数据
    # ==========================================
    print("正在加载数据...")
    df = pd.read_csv(INPUT_CSV, encoding='gbk')
    df = df.dropna(subset=['yield']).reset_index(drop=True)

    cols_to_drop = ['tree_id', 'yield', 'old_id']
    if '果实数（个）' in df.columns:
        cols_to_drop.append('果实数（个）')
    if '单果重（kg）' in df.columns:
        cols_to_drop.append('单果重（kg）')
    cols_to_drop = [c for c in cols_to_drop if c in df.columns]

    X_raw = df.drop(columns=cols_to_drop).copy()
    y_raw = df['yield'].copy()
    print(f"样本总量 N = {len(y_raw)} | 特征数 = {X_raw.shape[1]} | "
          f"残差阈值 = {STRICT_RESID_THRESHOLD}")

    # ==========================================
    # 2. 描述性统计：原始数据 & 清洗数据的相关性分析（仅作展示，绝不参与 CV 特征筛选）
    # ==========================================
    print("\n--- 1. 正在生成原始数据集全量特征相关性与显著性 (p值) 统计表及可视化图表 ---")
    X_raw_imputed = X_raw.fillna(X_raw.mean())
    X_global_clean, y_global_clean, global_valid_mask = fit_ols_and_clean_train(
        X_raw_imputed, y_raw, threshold=STRICT_RESID_THRESHOLD
    )

    df_cleaned = df.loc[global_valid_mask].reset_index(drop=True)
    cleaned_data_save_path = os.path.join(BASE_DIR, "Cleaned_Traits_Report_No_Outliers.csv")
    df_cleaned.to_csv(cleaned_data_save_path, index=False, encoding='gbk')
    print(f"原始样本量: {len(y_raw)}，全局 OLS 等效保留样本量: {len(y_global_clean)}")

    n_raw = len(y_raw)
    df_deg_raw = n_raw - 2
    n_clean = len(y_global_clean)
    df_deg_clean = n_clean - 2

    corr_records = []
    for col in X_raw_imputed.columns:
        r_raw, p_raw = pearsonr(X_raw_imputed[col], y_raw)
        t_raw = r_raw * np.sqrt(df_deg_raw / max(1e-12, 1.0 - r_raw ** 2))
        sig_raw = get_sig_stars(p_raw)

        r_clean, p_clean = pearsonr(X_global_clean[col], y_global_clean)
        t_clean = r_clean * np.sqrt(df_deg_clean / max(1e-12, 1.0 - r_clean ** 2))
        sig_clean = get_sig_stars(p_clean)

        dim_name, full_name, symbol_str = TRAIT_METADATA.get(col, ('Other Parameters', col, col))
        corr_records.append({
            'Feature Key (代码特征名)': col,
            'Phenotypic Dimension (表型维度)': dim_name,
            'Feature Name (论文特征全称)': full_name,
            'Symbol (符号)': symbol_str,
            'r (Raw Data)': round(r_raw, 4),
            '|r| (Raw Data)': round(abs(r_raw), 4),
            't-statistic (Raw Data)': round(t_raw, 3),
            'p-value (Raw Exact)': p_raw,
            'p-value (Raw Academic)': format_p_academic(p_raw),
            'Significance (Raw)': sig_raw,
            'r with Sig (Raw, 论文直接填表用)': f"{r_raw:.3f}{sig_raw if sig_raw != 'ns' else ''}",
            'Significant in Raw (p < 0.05)': 'Yes' if p_raw < SIG_P_THRESHOLD else 'No',
            'r (Cleaned Data)': round(r_clean, 4),
            '|r| (Cleaned Data)': round(abs(r_clean), 4),
            't-statistic (Cleaned Data)': round(t_clean, 3),
            'p-value (Cleaned Exact)': p_clean,
            'p-value (Cleaned Academic)': format_p_academic(p_clean),
            'Significance (Cleaned)': sig_clean,
            'r with Sig (Cleaned, 论文直接填表用)': f"{r_clean:.3f}{sig_clean if sig_clean != 'ns' else ''}",
            'Significant in Cleaned (p < 0.05)': 'Yes' if p_clean < SIG_P_THRESHOLD else 'No'
        })

    corr_table_df = pd.DataFrame(corr_records).sort_values(
        by='r (Raw Data)', ascending=False
    ).reset_index(drop=True)

    # 绘制原始数据相关性柱状图
    corr_plot_df = corr_table_df.sort_values(by='r (Raw Data)', ascending=True).reset_index(drop=True)
    plt.figure(figsize=(14, 10))
    colors = ['#377eb8' if val < 0 else '#e41a1c' for val in corr_plot_df['r (Raw Data)'].values]
    bars = plt.barh(corr_plot_df['Feature Key (代码特征名)'], corr_plot_df['r (Raw Data)'], color=colors, height=0.5)

    for bar, sig in zip(bars, corr_plot_df['Significance (Raw)']):
        width = bar.get_width()
        star_str = '' if sig == 'ns' else sig
        label_x_pos = width + 0.02 if width > 0 else width - 0.02
        ha = 'left' if width > 0 else 'right'
        plt.text(label_x_pos, bar.get_y() + bar.get_height() / 2, f'{width:.3f}{star_str}',
                 va='center', ha=ha, fontsize=18, color='black')

    x_min, x_max = corr_plot_df['r (Raw Data)'].min(), corr_plot_df['r (Raw Data)'].max()
    plt.xlim(x_min - 0.35, x_max + 0.35)
    plt.grid(axis='x', linestyle='--', alpha=0.5, color='gray')
    plt.gca().set_axisbelow(True)
    plt.xlabel("Pearson Correlation Coefficient with Yield", fontsize=20, fontweight='bold')
    plt.ylabel("Traits / Features", fontsize=20, fontweight='bold')
    plt.title("Correlation Analysis of All Traits vs. Target Yield (Raw Data)", fontsize=20, pad=25, fontweight='bold')
    plt.axvline(x=0, color='black', linewidth=1.2)
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['left'].set_linewidth(1.2)
    plt.gca().spines['bottom'].set_linewidth(1.2)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.subplots_adjust(left=0.3, right=0.9, top=0.88, bottom=0.12)

    corr_save_path = os.path.join(BASE_DIR, "yield_correlation_with_values_raw.png")
    plt.savefig(corr_save_path, dpi=300, bbox_inches='tight')
    plt.close()

    # ==========================================
    # 3. 构建严格隔离的 5×5 嵌套交叉验证折（完全独立，无跨折共识排序）
    # ==========================================
    print(f"\n--- 2. 构建严格无泄露的 {OUTER_SPLITS}×{INNER_SPLITS} 嵌套交叉验证折 ---")
    outer_cv = KFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    outer_fold_caches = []
    outer_feature_logs = []

    for outer_idx, (tr_idx, va_idx) in enumerate(outer_cv.split(X_raw, y_raw), start=1):
        X_outer_tr = X_raw.iloc[tr_idx]
        y_outer_tr = y_raw.iloc[tr_idx]
        X_outer_va = X_raw.iloc[va_idx]
        y_outer_va = y_raw.iloc[va_idx]

        # 外层折数据准备（供内层选定超参数/K 后在外层训练折重训并预测外层测试折）
        outer_bundle = prepare_fold_bundle(X_outer_tr, y_outer_tr, X_outer_va, y_outer_va)

        # 在当前外层训练折内部切分内层 5 折
        inner_cv = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE + outer_idx)
        inner_bundles = []
        for in_tr_rel, in_va_rel in inner_cv.split(X_outer_tr, y_outer_tr):
            ib = prepare_fold_bundle(
                X_outer_tr.iloc[in_tr_rel], y_outer_tr.iloc[in_tr_rel],
                X_outer_tr.iloc[in_va_rel], y_outer_tr.iloc[in_va_rel]
            )
            inner_bundles.append(ib)

        print(f"[Outer Fold {outer_idx}] 外层训练={len(tr_idx)} -> 清洗后={len(outer_bundle['y_tr_clean'])} "
              f"| 外层测试={len(va_idx)} | 折内显著特征={len(outer_bundle['ranked_feats'])} 个")

        for rank_i, feat_name in enumerate(outer_bundle['ranked_feats'], start=1):
            r_f, p_f = outer_bundle['corr_stats'][feat_name]
            outer_feature_logs.append({
                'Outer_Fold': outer_idx,
                'Train_Samples_Before_Clean': len(tr_idx),
                'Train_Samples_After_Clean': len(outer_bundle['y_tr_clean']),
                'Rank_in_Fold': rank_i,
                'Feature Key (代码特征名)': feat_name,
                'Feature Name (论文特征全称)': TRAIT_METADATA.get(feat_name, ('', feat_name, ''))[1],
                'Symbol (符号)': TRAIT_METADATA.get(feat_name, ('', '', feat_name))[2],
                'r_in_Fold_Train': round(r_f, 4),
                'p_in_Fold_Train': p_f,
                'Significance': get_sig_stars(p_f),
                'RF_Importance_in_Fold': round(float(outer_bundle['rf_importances'][feat_name]), 4)
            })

        outer_fold_caches.append({
            'outer_fold': outer_idx,
            'tr_idx': tr_idx,
            'va_idx': va_idx,
            'outer_bundle': outer_bundle,
            'inner_bundles': inner_bundles
        })

    outer_feature_logs_df = pd.DataFrame(outer_feature_logs)
    sig_freq_series = outer_feature_logs_df.groupby('Feature Key (代码特征名)')['Outer_Fold'].count()
    corr_table_df['Selected_Folds_Count (外层5折显著频次)'] = corr_table_df['Feature Key (代码特征名)'].map(
        lambda x: f"{int(sig_freq_series.get(x, 0))}/{OUTER_SPLITS}"
    )

    corr_excel_save_path = os.path.join(BASE_DIR, "Trait_Yield_Correlation_Significance_Table.xlsx")
    with pd.ExcelWriter(corr_excel_save_path, engine='openpyxl') as writer:
        corr_table_df.to_excel(writer, sheet_name='Full_Correlation_Details', index=False)
        outer_feature_logs_df.to_excel(writer, sheet_name='Outer_CV_Selected_Features', index=False)
        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            for col_cells in worksheet.columns:
                max_len = max(len(str(cell.value or '')) for cell in col_cells)
                worksheet.column_dimensions[col_cells[0].column_letter].width = max(max_len + 4, 12)
    print(f">> 相关性统计与外层折内特征记录 Excel 已保存至: {corr_excel_save_path}")

    # ==========================================
    # 4. 执行嵌套交叉验证（Fully Nested CV + Fixed-K Nested CV）
    # ==========================================
    print("\n--- 3. 执行严格嵌套交叉验证（内层寻优，外层无偏评估） ---")
    model_params = get_model_params()
    max_k_sig = max(len(fc['outer_bundle']['ranked_feats']) for fc in outer_fold_caches)
    candidate_k_list = list(range(1, max_k_sig + 1))

    fully_nested_summary = []     # 主结果：每个模型的完全嵌套 CV（K 和超参数均由内层自动选择）
    fully_nested_fold_logs = []   # 每个外层折内层选出的 K、超参数与外层得分明细
    fixed_k_results = []          # 固定 K 嵌套 CV（仅内层调参，用于画增量特征折线图）

    oof_predictions_df = pd.DataFrame({
        'tree_id': df['tree_id'].values if 'tree_id' in df.columns else np.arange(len(df)),
        'actual_yield': y_raw.values
    })

    # 同时记录“跨 7 个算法的全自动嵌套选择”（算法 + K + 超参数全由内层选定）
    auto_best_inner = {fc['outer_fold']: (-float('inf'), None, None, None) for fc in outer_fold_caches}

    for model_name, mp in model_params.items():
        print(f"\n>> 正在对 {model_name} 执行 {OUTER_SPLITS}×{INNER_SPLITS} 嵌套交叉验证...")
        base_model = mp['model']
        param_combinations = list(iter_param_grid(mp['params']))

        fully_oof_pred = np.zeros(len(y_raw), dtype=float)
        fold_r2_list, fold_rmse_list, fold_mae_list = [], [], []
        selected_k_per_fold = []

        fixed_k_oof_preds = {k: np.zeros(len(y_raw), dtype=float) for k in candidate_k_list}

        for fc in outer_fold_caches:
            outer_fold_id = fc['outer_fold']
            va_idx = fc['va_idx']
            ob = fc['outer_bundle']
            inner_bundles = fc['inner_bundles']

            # 并行评估当前模型所有超参数组合在内层 5 折、所有候选 K 下的得分
            inner_eval_outputs = Parallel(n_jobs=N_JOBS)(
                delayed(evaluate_inner_param_combo)(base_model, params, inner_bundles, candidate_k_list)
                for params in param_combinations
            )

            # (A) Fully Nested: 在内层联合选择最优 (best_k, best_params)
            best_joint_score = -float('inf')
            best_joint_k = 1
            best_joint_params = None

            # (B) Fixed-K Nested: 对每个固定 K，在内层选择最优 params
            best_params_per_k = {k: (-float('inf'), None) for k in candidate_k_list}

            for params, k_scores in inner_eval_outputs:
                for k, sc in k_scores.items():
                    if sc > best_params_per_k[k][0]:
                        best_params_per_k[k] = (sc, params)
                    if sc > best_joint_score:
                        best_joint_score = sc
                        best_joint_k = k
                        best_joint_params = params

            # 更新跨算法全自动嵌套选择记录
            if best_joint_score > auto_best_inner[outer_fold_id][0]:
                auto_best_inner[outer_fold_id] = (best_joint_score, model_name, best_joint_k, best_joint_params)

            # --- (A) 用内层选定的 (best_joint_k, best_joint_params) 在外层训练折重训并预测外层测试折 ---
            k_eff_joint = min(best_joint_k, len(ob['ranked_feats']))
            feats_joint = ob['ranked_feats'][:k_eff_joint]
            est_joint = clone(base_model).set_params(**best_joint_params)
            est_joint.fit(ob['X_tr_clean'][feats_joint], ob['y_tr_clean'].values)
            va_pred_joint = est_joint.predict(ob['X_va'][feats_joint])

            fully_oof_pred[va_idx] = va_pred_joint
            f_r2 = r2_score(ob['y_va'].values, va_pred_joint)
            f_rmse = np.sqrt(mean_squared_error(ob['y_va'].values, va_pred_joint))
            f_mae = mean_absolute_error(ob['y_va'].values, va_pred_joint)

            fold_r2_list.append(f_r2)
            fold_rmse_list.append(f_rmse)
            fold_mae_list.append(f_mae)
            selected_k_per_fold.append(k_eff_joint)

            fully_nested_fold_logs.append({
                'Model': model_name,
                'Outer_Fold': outer_fold_id,
                'Inner_Best_R2': round(best_joint_score, 4),
                'Selected_K': k_eff_joint,
                'Selected_Features': ', '.join(feats_joint),
                'Selected_Params': str(best_joint_params),
                'Outer_Fold_R2': round(f_r2, 4),
                'Outer_Fold_RMSE': round(f_rmse, 4),
                'Outer_Fold_MAE': round(f_mae, 4)
            })

            # --- (B) Fixed-K Nested: 对每个固定 k 用内层选出的最优 params 重训并预测外层测试折 ---
            for k in candidate_k_list:
                _, k_best_params = best_params_per_k[k]
                k_eff = min(k, len(ob['ranked_feats']))
                feats_k = ob['ranked_feats'][:k_eff]
                est_k = clone(base_model).set_params(**k_best_params)
                est_k.fit(ob['X_tr_clean'][feats_k], ob['y_tr_clean'].values)
                fixed_k_oof_preds[k][va_idx] = est_k.predict(ob['X_va'][feats_k])

        # 汇总当前模型的 Fully Nested CV 外层袋外指标
        pooled_r2 = r2_score(y_raw.values, fully_oof_pred)
        pooled_rmse = np.sqrt(mean_squared_error(y_raw.values, fully_oof_pred))
        pooled_mae = mean_absolute_error(y_raw.values, fully_oof_pred)

        fully_nested_summary.append({
            'Model Name': model_name,
            'Selected K (per Outer Fold)': str(selected_k_per_fold),
            'Nested CV R² (Pooled)': round(pooled_r2, 4),
            'Nested CV RMSE (Pooled)': round(pooled_rmse, 4),
            'Nested CV MAE (Pooled)': round(pooled_mae, 4),
            'Mean Fold R² ± Std': f"{np.mean(fold_r2_list):.4f} ± {np.std(fold_r2_list):.4f}",
            'Mean Fold RMSE ± Std': f"{np.mean(fold_rmse_list):.4f} ± {np.std(fold_rmse_list):.4f}",
            'Mean Fold MAE ± Std': f"{np.mean(fold_mae_list):.4f} ± {np.std(fold_mae_list):.4f}"
        })
        oof_predictions_df[f'pred_{model_name}'] = fully_oof_pred

        print(f"   [Fully Nested CV] Pooled R²: {pooled_r2:.4f} | RMSE: {pooled_rmse:.4f} | MAE: {pooled_mae:.4f} "
              f"| 各折选中 K: {selected_k_per_fold}")

        # 汇总 Fixed-K Nested CV 指标
        for k in candidate_k_list:
            k_r2 = r2_score(y_raw.values, fixed_k_oof_preds[k])
            k_rmse = np.sqrt(mean_squared_error(y_raw.values, fixed_k_oof_preds[k]))
            k_mae = mean_absolute_error(y_raw.values, fixed_k_oof_preds[k])
            fixed_k_results.append({
                'Model': model_name,
                'Num_Features': k,
                'Nested_CV_R2': k_r2,
                'Nested_CV_RMSE': k_rmse,
                'Nested_CV_MAE': k_mae
            })

    # 计算“跨算法全自动嵌套选择”的外层无偏指标
    auto_oof_pred = np.zeros(len(y_raw), dtype=float)
    auto_choices = []
    for fc in outer_fold_caches:
        fid = fc['outer_fold']
        _, m_name, m_k, m_params = auto_best_inner[fid]
        ob = fc['outer_bundle']
        k_eff = min(m_k, len(ob['ranked_feats']))
        feats = ob['ranked_feats'][:k_eff]
        est = clone(model_params[m_name]['model']).set_params(**m_params)
        est.fit(ob['X_tr_clean'][feats], ob['y_tr_clean'].values)
        auto_oof_pred[fc['va_idx']] = est.predict(ob['X_va'][feats])
        auto_choices.append(f"Fold{fid}:{m_name}(K={k_eff})")

    auto_r2 = r2_score(y_raw.values, auto_oof_pred)
    auto_rmse = np.sqrt(mean_squared_error(y_raw.values, auto_oof_pred))
    auto_mae = mean_absolute_error(y_raw.values, auto_oof_pred)
    oof_predictions_df['pred_Auto_Nested_Best'] = auto_oof_pred

    # ==========================================
    # 5. 保存汇总结果表与审计日志
    # ==========================================
    summary_df = pd.DataFrame(fully_nested_summary).sort_values(
        by='Nested CV R² (Pooled)', ascending=False
    ).reset_index(drop=True)
    fold_logs_df = pd.DataFrame(fully_nested_fold_logs)
    fixed_k_df = pd.DataFrame(fixed_k_results)

    print("\n" + "=" * 72)
    print("★ 严格嵌套交叉验证 (5×5 Nested CV) 各模型无偏评估汇总表:")
    print("=" * 72)
    print(summary_df.to_string(index=False))
    print("\n[跨 7 算法全自动嵌套选择 (Model + K + Params 全由内层 CV 选定)]")
    print(f"Pooled R² = {auto_r2:.4f} | RMSE = {auto_rmse:.4f} | MAE = {auto_mae:.4f}")
    print("各外层折自动选中组合:", " | ".join(auto_choices))
    print("=" * 72)

    summary_csv = os.path.join(BASE_DIR, "models_best_performance_table_nested.csv")
    fold_logs_csv = os.path.join(BASE_DIR, "nested_cv_outer_fold_details.csv")
    fixed_k_csv = os.path.join(BASE_DIR, "nested_cv_fixed_k_trends.csv")
    oof_csv = os.path.join(BASE_DIR, "nested_cv_oof_predictions.csv")

    summary_df.to_csv(summary_csv, index=False, encoding='utf-8-sig')
    fold_logs_df.to_csv(fold_logs_csv, index=False, encoding='utf-8-sig')
    fixed_k_df.to_csv(fixed_k_csv, index=False, encoding='utf-8-sig')
    oof_predictions_df.to_csv(oof_csv, index=False, encoding='utf-8-sig')
    print(f"\n>> 嵌套 CV 汇总表已保存至: {summary_csv}")
    print(f">> 外层每折参数/特征选择日志已保存至: {fold_logs_csv}")
    print(f">> 逐株无偏袋外预测值已保存至: {oof_csv}")

    # ==========================================
    # 6. 训练并保存最终部署模型（全数据集内部做一次 5 折 CV 选定最终 K 和超参数）
    # ==========================================
    best_overall_name = summary_df.loc[0, 'Model Name']
    print(f"\n--- 4. 训练并保存最终部署模型 ({best_overall_name}) ---")

    full_ranked_feats, _, _ = select_and_rank_features_in_fold(
        X_global_clean, y_global_clean, p_threshold=SIG_P_THRESHOLD
    )
    deploy_bundles = [fc['outer_bundle'] for fc in outer_fold_caches]
    deploy_param_list = list(iter_param_grid(model_params[best_overall_name]['params']))
    deploy_eval = Parallel(n_jobs=N_JOBS)(
        delayed(evaluate_inner_param_combo)(
            model_params[best_overall_name]['model'], p, deploy_bundles, candidate_k_list
        )
        for p in deploy_param_list
    )

    best_dep_score, best_dep_k, best_dep_params = -float('inf'), 1, None
    for p, k_scores in deploy_eval:
        for k, sc in k_scores.items():
            if sc > best_dep_score:
                best_dep_score, best_dep_k, best_dep_params = sc, k, p

    k_dep_eff = min(best_dep_k, len(full_ranked_feats))
    final_deploy_feats = full_ranked_feats[:k_dep_eff]
    final_model = clone(model_params[best_overall_name]['model']).set_params(**best_dep_params)
    final_model.fit(X_global_clean[final_deploy_feats], y_global_clean.values)

    model_save_path = os.path.join(BASE_DIR, "best_yield_model_nested.pkl")
    joblib.dump({
        'model_name': best_overall_name,
        'model': final_model,
        'features': final_deploy_feats,
        'params': best_dep_params
    }, model_save_path)
    print(f">> 最终部署模型已保存至: {model_save_path}")
    print(f">> 部署特征 (Top {len(final_deploy_feats)}): {final_deploy_feats}")

    # ==========================================
    # 7. 可视化一：固定 K 嵌套交叉验证增量特征折线图
    # ==========================================
    plt.figure(figsize=(12, 7))
    sns.lineplot(
        data=fixed_k_df, x='Num_Features', y='Nested_CV_R2',
        hue='Model', style='Model', markers=True, dashes=False,
        linewidth=2.5, markersize=9
    )
    plt.title('Yield Prediction R² Trends with Incremental Significant Features (Nested CV)', fontsize=17, pad=15)
    plt.xlabel('Number of Statistically Significant Features Added (p < 0.05)', fontsize=19)
    plt.ylabel('Nested 5-Fold CV R² Score', fontsize=19)
    plt.xticks(candidate_k_list, fontsize=17)
    plt.yticks(fontsize=17)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(title='Algorithms', fontsize=13, title_fontsize=14,
               bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)
    plt.tight_layout()

    lineplot_path = os.path.join(BASE_DIR, "yield_incremental_nested_cv_lineplot.png")
    plt.savefig(lineplot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f">> 嵌套 CV 增量特征折线图已保存至: {lineplot_path}")

    # ==========================================
    # 8. 可视化二：最优单模型的严格嵌套袋外预测散点图
    # ==========================================
    best_oof_pred = oof_predictions_df[f'pred_{best_overall_name}'].values
    final_r2 = r2_score(y_raw.values, best_oof_pred)
    final_rmse = np.sqrt(mean_squared_error(y_raw.values, best_oof_pred))
    final_mae = mean_absolute_error(y_raw.values, best_oof_pred)

    plt.figure(figsize=(8, 8))
    plt.scatter(y_raw.values, best_oof_pred, alpha=0.7, color='dodgerblue', edgecolors='k', s=60,
                label='Nested CV Out-of-fold Predictions')
    min_val = min(y_raw.min(), best_oof_pred.min())
    max_val = max(y_raw.max(), best_oof_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction (y=x)')

    plt.title(f'Actual vs Predicted Yield ({best_overall_name}, 5×5 Nested CV)', fontsize=16)
    plt.xlabel('Actual Yield (kg/tree)', fontsize=20)
    plt.ylabel('Predicted Yield (kg/tree)', fontsize=20)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)

    textstr = f'$R^2$ = {final_r2:.4f}\nRMSE = {final_rmse:.4f} kg/tree\nMAE = {final_mae:.4f} kg/tree'
    props = dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='gray')
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=20,
             verticalalignment='top', bbox=props)

    plt.legend(loc='lower right', fontsize=16)
    plt.tight_layout()

    scatter_save_path = os.path.join(BASE_DIR, "yield_prediction_scatter_nested_best.png")
    plt.savefig(scatter_save_path, dpi=300)
    plt.close()
    print(f">> 最优模型嵌套 CV 预测散点图已保存至: {scatter_save_path}")


if __name__ == '__main__':
    main()