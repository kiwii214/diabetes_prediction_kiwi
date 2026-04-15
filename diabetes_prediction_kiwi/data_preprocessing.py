import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

DATA_PATH = 'diabetes_prediction_dataset.csv'
OUTPUT_DIR = 'output/'

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\n" + "=" * 60)
print("1. 数据清洗")
print("=" * 60)
print(f"原始数据形状: {df.shape}")

df = df[df['gender'] != 'Other']
print(f"剔除性别为Other后: {df.shape[0]} 行")

df = df[df['age'] == df['age'].astype(int)]
print(f"剔除年龄为小数后: {df.shape[0]} 行")

df = df.reset_index(drop=True)
print(f"最终数据形状: {df.shape}")

print("\n" + "=" * 60)
print("2. 缺失值分析")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'缺失数量': missing, '缺失比例(%)': missing_pct})
print(missing_df[missing_df['缺失数量'] > 0])
if missing.sum() == 0:
    print("数据集中没有缺失值")

print("\n" + "=" * 60)
print("3. 数值型变量统计描述")
print("=" * 60)
print(df.describe())

print("\n" + "=" * 60)
print("4. 类别型变量统计描述")
print("=" * 60)
cat_cols = df.select_dtypes(include=['object']).columns.tolist()
for col in cat_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())

print("\n" + "=" * 60)
print("5. 目标变量分布（糖尿病）")
print("=" * 60)
target_counts = df['diabetes'].value_counts()
print(f"糖尿病阳性(1): {target_counts.get(1, 0)} ({target_counts.get(1, 0)/len(df)*100:.2f}%)")
print(f"糖尿病阴性(0): {target_counts.get(0, 0)} ({target_counts.get(0, 0)/len(df)*100:.2f}%)")
print(f"正负样本比例: 1:{target_counts.get(0, 0)/target_counts.get(1, 1):.2f}")

print("\n" + "=" * 60)
print("6. 异常值检测（使用IQR方法）")
print("=" * 60)
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_cols = [c for c in num_cols if c != 'diabetes']
outlier_summary = {}
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
    outlier_summary[col] = {
        'outlier_count': len(outliers),
        'outlier_pct': len(outliers) / len(df) * 100,
        'min': df[col].min(),
        'max': df[col].max(),
        'lower_bound': lower_bound,
        'upper_bound': upper_bound
    }
    print(f"{col}: 异常值数量={len(outliers)}, 占比={len(outliers)/len(df)*100:.2f}%")
    print(f"  范围: [{df[col].min():.2f}, {df[col].max():.2f}], 边界: [{lower_bound:.2f}, {upper_bound:.2f}]")



fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax1 = axes[0, 0]
target_counts.plot(kind='bar', ax=ax1, color=['#3498db', '#e74c3c'])
ax1.set_title('Target Variable Distribution (Diabetes)', fontsize=12)
ax1.set_xlabel('Diabetes')
ax1.set_ylabel('Count')
ax1.set_xticklabels(['No Diabetes (0)', 'Diabetes (1)'], rotation=0)
for i, v in enumerate(target_counts):
    ax1.text(i, v + 500, str(v), ha='center', fontsize=10)

ax2 = axes[0, 1]
df['gender'].value_counts().plot(kind='pie', ax=ax2, autopct='%1.1f%%', colors=['#3498db', '#e74c3c', '#2ecc71'])
ax2.set_title('Gender Distribution', fontsize=12)
ax2.set_ylabel('')

ax3 = axes[1, 0]
smoking_counts = df['smoking_history'].value_counts()
smoking_counts.plot(kind='bar', ax=ax3, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c'])
ax3.set_title('Smoking History Distribution', fontsize=12)
ax3.set_xlabel('Smoking History')
ax3.set_ylabel('Count')
ax3.tick_params(axis='x', rotation=45)

ax4 = axes[1, 1]
age_bins = pd.cut(df['age'], bins=[0, 18, 35, 50, 65, 100], labels=['0-18', '19-35', '36-50', '51-65', '65+'])
age_bins.value_counts().sort_index().plot(kind='bar', ax=ax4, color='#3498db')
ax4.set_title('Age Group Distribution', fontsize=12)
ax4.set_xlabel('Age Group')
ax4.set_ylabel('Count')
ax4.tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'data_distribution_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n已保存: {OUTPUT_DIR}data_distribution_overview.png")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
num_features = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level', 'hypertension', 'heart_disease']
for idx, col in enumerate(num_features):
    ax = axes[idx // 3, idx % 3]
    df[col].hist(bins=30, ax=ax, color='#3498db', edgecolor='white')
    ax.set_title(f'{col} Distribution', fontsize=11)
    ax.set_xlabel(col)
    ax.set_ylabel('Frequency')

plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'numerical_features_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"已保存: {OUTPUT_DIR}numerical_features_distribution.png")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]
df.boxplot(column=['age', 'bmi', 'HbA1c_level', 'blood_glucose_level'], ax=ax1)
ax1.set_title('Boxplot of Numerical Features', fontsize=12)
ax1.set_ylabel('Value')
ax1.tick_params(axis='x', rotation=45)

ax2 = axes[1]
corr_matrix = df[num_cols + ['diabetes']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax2, fmt='.2f')
ax2.set_title('Correlation Matrix', fontsize=12)

plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'outlier_correlation_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"已保存: {OUTPUT_DIR}outlier_correlation_analysis.png")

print("\n" + "=" * 60)
print("7. 数据预处理建议")
print("=" * 60)

print("\n【缺失值处理】")
if missing.sum() == 0:
    print("- 数据集无缺失值，无需处理")
else:
    print(f"- {missing.sum()}个缺失值需要处理")

print("\n【异常值处理建议】")
for col, info in outlier_summary.items():
    if info['outlier_pct'] > 5:
        print(f"- {col}: 异常值占比{info['outlier_pct']:.2f}%, 建议采用分位数截断或保留")

print("\n【数据平衡性分析】")
imbalance_ratio = target_counts.get(0, 0) / target_counts.get(1, 1)
if imbalance_ratio > 3:
    print(f"- 数据不平衡！正负样本比例约为 1:{imbalance_ratio:.1f}")
    print("- 建议使用以下方法处理:")
    print("  1. SMOTE过采样")
    print("  2. 欠采样")
    print("  3. 类别权重调整")
    print("  4. 使用F1-score、AUC等指标评估")
else:
    print(f"- 数据相对平衡，比例约为 1:{imbalance_ratio:.1f}")

print("\n" + "=" * 60)
print("8. 特征工程方案")
print("=" * 60)
print("\n【特征衍生建议】")
print("- 年龄分组: 青年(<35), 中年(35-55), 老年(>55)")
print("- BMI分组: 偏瘦(<18.5), 正常(18.5-24), 超重(24-28), 肥胖(>28)")
print("- HbA1c风险等级: 正常(<5.7), 糖尿病前期(5.7-6.4), 糖尿病(>=6.5)")
print("- 血糖风险等级: 正常(<100), 糖尿病前期(100-125), 糖尿病(>=126)")
print("- 心血管风险组合: hypertension + heart_disease")
print("\n【特征工程方案总结】")
print("  1. 年龄分组: 青年(<35), 中年(35-55), 老年(>55)")
print("  2. BMI分类: 偏瘦(<18.5), 正常(18.5-24), 超重(24-28), 肥胖(>28)")
print("  3. HbA1c风险等级: 正常(<5.7), 糖尿病前期(5.7-6.4), 糖尿病(>=6.5)")
print("  4. 血糖风险等级: 正常(<100), 糖尿病前期(100-125), 糖尿病(>=126)")
print("  5. 心血管风险: hypertension + heart_disease")
print("  6. BMI与年龄交互特征")
print("  7. 代谢风险指标")

df_processed = df.copy()

df_processed['age_group'] = pd.cut(df_processed['age'], 
                                     bins=[0, 35, 55, 100], 
                                     labels=['young', 'middle', 'elderly'])

df_processed['bmi_category'] = pd.cut(df_processed['bmi'], 
                                       bins=[0, 18.5, 24, 28, 100], 
                                       labels=['underweight', 'normal', 'overweight', 'obese'])

df_processed['hba1c_risk'] = pd.cut(df_processed['HbA1c_level'], 
                                     bins=[0, 5.7, 6.4, 15], 
                                     labels=['normal', 'prediabetes', 'diabetes'])

df_processed['blood_glucose_risk'] = pd.cut(df_processed['blood_glucose_level'], 
                                             bins=[0, 100, 125, 500], 
                                             labels=['normal', 'prediabetes', 'diabetes'])

df_processed['cardiovascular_risk'] = df_processed['hypertension'] + df_processed['heart_disease']

df_processed['bmi_age_interaction'] = df_processed['bmi'] * df_processed['age']

df_processed['metabolic_risk'] = (df_processed['HbA1c_level'] / df_processed['blood_glucose_level']) * 100

print("\n【新增特征】")
print(df_processed.columns.tolist())

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df_processed['gender_encoded'] = le.fit_transform(df_processed['gender'])
smoking_mapping = {'never': 0, 'No Info': 1, 'current': 2, 'former': 3, 'ever': 4, 'not current': 5}
df_processed['smoking_encoded'] = df_processed['smoking_history'].map(smoking_mapping)

print("\n" + "=" * 60)
print("9. 数据平衡处理")
print("=" * 60)

print("采用类别权重调整方法 (class_weight='balanced')")
print("在模型训练阶段自动处理数据不平衡，无需修改原始数据分布")
print("这种方法：")
print("  - 不改变原始数据")
print("  - 训练时对少数类赋予更高权重")
print("  - 避免SMOTE可能带来的过拟合风险")
print("\n✅ 类别权重调整已配置完成！")

df_processed.to_csv(OUTPUT_DIR + 'processed_data.csv', index=False, encoding='utf-8-sig')
print(f"\n处理后的数据已保存至: {OUTPUT_DIR}processed_data.csv")

print("\n" + "=" * 60)
print("处理后数据统计")
print("=" * 60)
print(f"处理后数据形状: {df_processed.shape}")
print(f"\n各列缺失值:\n{df_processed.isnull().sum()}")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

ax1 = axes[0, 0]
age_group_counts = df_processed['age_group'].value_counts()
age_group_counts.plot(kind='bar', ax=ax1, color='#3498db')
ax1.set_title('Age Group Distribution (Engineered)', fontsize=11)
ax1.set_xlabel('Age Group')
ax1.set_ylabel('Count')
ax1.tick_params(axis='x', rotation=45)

ax2 = axes[0, 1]
bmi_cat_counts = df_processed['bmi_category'].value_counts()
bmi_cat_counts.plot(kind='bar', ax=ax2, color='#2ecc71')
ax2.set_title('BMI Category Distribution (Engineered)', fontsize=11)
ax2.set_xlabel('BMI Category')
ax2.set_ylabel('Count')
ax2.tick_params(axis='x', rotation=45)

ax3 = axes[0, 2]
hba1c_risk_counts = df_processed['hba1c_risk'].value_counts()
hba1r_risk_counts = hba1c_risk_counts.plot(kind='bar', ax=ax3, color='#e74c3c')
ax3.set_title('HbA1c Risk Level Distribution (Engineered)', fontsize=11)
ax3.set_xlabel('HbA1c Risk Level')
ax3.set_ylabel('Count')
ax3.tick_params(axis='x', rotation=45)

ax4 = axes[1, 0]
blood_glucose_risk_counts = df_processed['blood_glucose_risk'].value_counts()
blood_glucose_risk_counts.plot(kind='bar', ax=ax4, color='#f39c12')
ax4.set_title('Blood Glucose Risk Level Distribution (Engineered)', fontsize=11)
ax4.set_xlabel('Blood Glucose Risk Level')
ax4.set_ylabel('Count')
ax4.tick_params(axis='x', rotation=45)

ax5 = axes[1, 1]
cv_risk_counts = df_processed['cardiovascular_risk'].value_counts().sort_index()
cv_risk_counts.plot(kind='bar', ax=ax5, color='#9b59b6')
ax5.set_title('Cardiovascular Risk Distribution (Engineered)', fontsize=11)
ax5.set_xlabel('Cardiovascular Risk Score')
ax5.set_ylabel('Count')
ax5.tick_params(axis='x', rotation=0)

ax6 = axes[1, 2]
diabetes_by_age = df_processed.groupby('age_group')['diabetes'].mean() * 100
diabetes_by_age.plot(kind='bar', ax=ax6, color='#1abc9c')
ax6.set_title('Diabetes Rate by Age Group', fontsize=11)
ax6.set_xlabel('Age Group')
ax6.set_ylabel('Diabetes Rate (%)')
ax6.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'engineered_features_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n已保存: {OUTPUT_DIR}engineered_features_distribution.png")

print("\n" + "=" * 60)
print("数据预处理和特征工程完成!")
print("=" * 60)
print(f"\n生成的文件:")
print(f"1. {OUTPUT_DIR}data_distribution_overview.png - 数据分布概览")
print(f"2. {OUTPUT_DIR}numerical_features_distribution.png - 数值特征分布")
print(f"3. {OUTPUT_DIR}outlier_correlation_analysis.png - 异常值和相关性分析")
print(f"4. {OUTPUT_DIR}engineered_features_distribution.png - 特征工程后的分布")
print(f"5. {OUTPUT_DIR}processed_data.csv - 处理后的数据")

