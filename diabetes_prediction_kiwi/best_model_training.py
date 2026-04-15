import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             roc_auc_score, roc_curve, classification_report, 
                             precision_recall_curve, confusion_matrix)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
from tqdm import tqdm
import warnings
import time
import os

warnings.filterwarnings('ignore')

# 绘图配置
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-darkgrid')

DATA_PATH = 'single_output/processed_data.csv'
OUTPUT_DIR = 'single_output/'
MODEL_DIR = f'{OUTPUT_DIR}models/'
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 70)
print("糖尿病风险预测 - 固定最优参数训练")
print("=" * 70)

# 1. 数据加载与预处理
df = pd.read_csv(DATA_PATH)
features = ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 
             'blood_glucose_level', 'gender_encoded', 'smoking_encoded',
             'cardiovascular_risk', 'bmi_age_interaction', 'metabolic_risk']

X = df[features]
y = df['diabetes']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 计算不平衡权重
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight_val = neg_count / pos_count

# ------------------------------------------------------------------------------
# 2. 定义工具函数
# ------------------------------------------------------------------------------
def find_optimal_threshold(y_true, y_proba, method='f1'):
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_threshold, best_score = 0.5, 0
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        score = f1_score(y_true, y_pred) if method == 'f1' else 0
        if score > best_score:
            best_score, best_threshold = score, threshold
    return best_threshold, best_score

def evaluate_model(model, X_input, y_true, threshold=None, model_name="Model"):
    y_proba = model.predict_proba(X_input)[:, 1]
    if threshold is None:
        threshold, _ = find_optimal_threshold(y_true, y_proba, method='f1')
    y_pred = (y_proba >= threshold).astype(int)
    metrics = {
        'Model': model_name,
        'AUC': roc_auc_score(y_true, y_proba),
        'Precision': precision_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'F1-score': f1_score(y_true, y_pred),
        'Threshold': threshold
    }
    return metrics, y_proba, y_pred

def plot_roc_curve_single(y_true, proba_before, proba_after, model_name, save_path):
    plt.figure(figsize=(8, 6))
    for proba, label, style in [(proba_before, 'Before', 'b--'), (proba_after, 'After', 'r-')]:
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        plt.plot(fpr, tpr, style, label=f'{label} (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend()
    plt.savefig(save_path, dpi=300); plt.close()

# ------------------------------------------------------------------------------
# 3. 核心：固定最优参数配置
# ------------------------------------------------------------------------------
# 这里填入你找到的最佳参数
best_params_dict = {
    'svm': {'C': 100, 'gamma': 0.01},
    'rf':  {'max_depth': 10, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 300},
    'xgb': {'colsample_bytree': 0.8, 'learning_rate': 0.01, 'max_depth': 3, 'n_estimators': 100, 'subsample': 0.8},
    'lgb': {'bagging_fraction': 0.8, 'feature_fraction': 0.8, 'learning_rate': 0.05, 'n_estimators': 200, 'num_leaves': 15}
}

results_before, results_after = [], []
results_proba_after = {}
feature_importance_dict = {}

# --- 3.1 SVM 训练 ---
print("\n正在训练 SVM...")
# 默认参数 (用于论文对比)
svm_before = SVC(kernel='rbf', probability=True, class_weight='balanced', random_state=42).fit(X_train_scaled, y_train)
# 最优参数
svm_after = SVC(**best_params_dict['svm'], kernel='rbf', probability=True, class_weight='balanced', random_state=42).fit(X_train_scaled, y_train)

m_before, p_before, _ = evaluate_model(svm_before, X_test_scaled, y_test, model_name="SVM (Before)")
m_after, p_after, _ = evaluate_model(svm_after, X_test_scaled, y_test, model_name="SVM (After)")
results_before.append(m_before); results_after.append(m_after); results_proba_after['SVM'] = p_after
plot_roc_curve_single(y_test, p_before, p_after, 'SVM', f'{OUTPUT_DIR}roc_svm.png')

# --- 3.2 Random Forest 训练 ---
print("正在训练 Random Forest...")
rf_before = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1).fit(X_train, y_train)
rf_after = RandomForestClassifier(**best_params_dict['rf'], class_weight='balanced', random_state=42, n_jobs=-1).fit(X_train, y_train)

m_before, p_before, _ = evaluate_model(rf_before, X_test, y_test, model_name="RF (Before)")
m_after, p_after, _ = evaluate_model(rf_after, X_test, y_test, model_name="RF (After)")
results_before.append(m_before); results_after.append(m_after); results_proba_after['RF'] = p_after
plot_roc_curve_single(y_test, p_before, p_after, 'Random Forest', f'{OUTPUT_DIR}roc_rf.png')

# --- 3.3 XGBoost 训练 ---
print("正在训练 XGBoost...")
xgb_before = xgb.XGBClassifier(scale_pos_weight=scale_pos_weight_val, random_state=42, eval_metric='logloss').fit(X_train, y_train)
xgb_after = xgb.XGBClassifier(**best_params_dict['xgb'], scale_pos_weight=scale_pos_weight_val, random_state=42, eval_metric='logloss').fit(X_train, y_train)

m_before, p_before, _ = evaluate_model(xgb_before, X_test, y_test, model_name="XGB (Before)")
m_after, p_after, _ = evaluate_model(xgb_after, X_test, y_test, model_name="XGB (After)")
results_before.append(m_before); results_after.append(m_after); results_proba_after['XGB'] = p_after
plot_roc_curve_single(y_test, p_before, p_after, 'XGBoost', f'{OUTPUT_DIR}roc_xgb.png')

# --- 3.4 LightGBM 训练 ---
print("正在训练 LightGBM...")
lgb_before = lgb.LGBMClassifier(scale_pos_weight=scale_pos_weight_val, random_state=42, verbose=-1).fit(X_train, y_train)
lgb_after = lgb.LGBMClassifier(**best_params_dict['lgb'], scale_pos_weight=scale_pos_weight_val, random_state=42, verbose=-1).fit(X_train, y_train)

m_before, p_before, _ = evaluate_model(lgb_before, X_test, y_test, model_name="LGB (Before)")
m_after, p_after, _ = evaluate_model(lgb_after, X_test, y_test, model_name="LGB (After)")
results_before.append(m_before); results_after.append(m_after); results_proba_after['LGB'] = p_after
plot_roc_curve_single(y_test, p_before, p_after, 'LightGBM', f'{OUTPUT_DIR}roc_lgb.png')

# ------------------------------------------------------------------------------
# 4. 结果汇总与导出
# ------------------------------------------------------------------------------
df_after = pd.DataFrame(results_after)
print("\n【最优参数模型性能统计】")
print(df_after[['Model', 'AUC', 'F1-score', 'Recall', 'Threshold']].to_string(index=False))

# 保存模型文件
joblib.dump(svm_after, f'{MODEL_DIR}svm_best.pkl')
joblib.dump(rf_after,  f'{MODEL_DIR}rf_best.pkl')
joblib.dump(xgb_after, f'{MODEL_DIR}xgb_best.pkl')
joblib.dump(lgb_after, f'{MODEL_DIR}lgb_best.pkl')
joblib.dump(scaler,    f'{MODEL_DIR}scaler.pkl')

# 保存参数清单（补充了 scale_pos_weight 方便后续调用）
full_best_params = {**best_params_dict, 'scale_pos_weight': scale_pos_weight_val}
joblib.dump(full_best_params, f'{MODEL_DIR}best_params.pkl')

print(f"\n训练结束！所有最优模型及参数已保存至: {MODEL_DIR}")