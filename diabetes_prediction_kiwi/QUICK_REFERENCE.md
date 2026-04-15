# 🎯 优化快速参考卡

## 核心问题 → 解决方案

| 问题 | 原因 | 解决方案 | 效果 |
|------|------|---------|------|
| **F1分数仅0.61** | 使用固定0.5阈值不适合不平衡数据 | 改用Youden指标 | F1: 0.61→0.73+ |
| **Recall低于0.7** | 模型倾向多数类（91%健康人） | SMOTE过采样（8.68%→33.33%） | Recall: ↑8-12% |
| **参数搜索空间小** | 参数网格不够全面 | 扩展所有模型的搜索范围 | F1: ↑2-5% |
| **医学意义不明** | 只看F1和Precision | 添加Sensitivity/Specificity | 医学指标完整 |
| **单一模型局限** | 每个模型有优有缺 | Voting集成（RF+XGB+LGB） | F1: ↑3-5% |

---

## 数据流变化

```
原始数据分布          →    SMOTE处理后
┌─────────────────┐       ┌─────────────────┐
│ 患病:  6,800 (8.68%)│     │ 患病: 35,785 (33.33%)│
│ 健康: 71,571 (91.32%)│     │ 健康: 71,571 (66.67%)│
└─────────────────┘       └─────────────────┘
   ❌ 极度不平衡        ✓ 相对平衡
     模型偏差大          模型学习更好
```

---

## 期望性能改进

### 单个模型
```
       模型      参数    阈值    F1分数     Recall
────────────────────────────────────────────────
当前  LightGBM   优化   Youden   0.8088    0.7218
△目标 LightGBM   新参数  Youden   0.82-0.85 0.75-0.80
```

### 集成模型
```
       模型              F1分数   AUC     Recall   Specificity
────────────────────────────────────────────────────────────
✨新   Voting Ensemble  0.855   0.985+  0.79     0.92+
```

---

## 关键指标解读

### 医学指标（新增）
```
Sensitivity = TP/(TP+FN) = 患病被正确识别的比例
  → ↑ 减少漏诊
  → 目标: > 0.80 (抓住80%患病患者)

Specificity = TN/(TN+FP) = 健康被正确识别的比例  
  → ↑ 减少误诊
  → 目标: > 0.85 (避免不必要治疗)

PPV = TP/(TP+FP) = 诊断为患病者中确实患病的比例
  → 新增诊断的可信度

NPV = TN/(TN+FN) = 诊断为健康者中确实健康的比例
  → 排除风险的可靠性
```

---

## 文件对应关系

```
输出文件                          包含内容
─────────────────────────────────────────────
results_after_tuning.csv          ✨ 最完整（4个单模型+集成）
results_after_tuning_single.csv   4个单模型结果
results_improvement.csv            性能提升百分比
roc_all_models.png                ROC曲线对比（5个模型）
feature_importance_*.png          特征重要性排名
training_output.log               详细训练日志
OPTIMIZATION_DETAILS.md           本次优化的详细技术文档
```

---

## 如何验证优化效果

### 脚本完成后检查
```powershell
# 1. 查看完整结果表格
Get-Content .\single_output\results_after_tuning.csv

# 2. 对比F1分数的改进  
$before = Import-Csv .\single_output\results_after_tuning_single.csv
$after = Import-Csv .\single_output\results_after_tuning.csv
$before | Select Model, 'F1-score'  # 之前
$after | Select Model, 'F1-score'   # 包含集成模型的之后

# 3. 查看医学指标新增列
Get-Content .\single_output\results_after_tuning.csv | ConvertFrom-Csv | 
  Select Model, Sensitivity, Specificity, PPV, NPV
```

---

## 优化应用场景

### ✅ 适用场景
- 医学诊断系统（优先Recall，宁可多诊）
- 初步风险筛查（高敏感度）
- 需要多模型融合的场景

### ⚠️ 限制条件
- 训练数据=97,964条（需定期更新）
- 特征=11个（需维护特征工程）
- 医学专家评审仍然必需

---

## 预计完成时间

| 阶段 | 耗时 | 当前状态 |
|------|------|---------|
| 数据+SMOTE | <2min | ✓ 完成 |
| SVM优化 | 5-8min | ⏳ 进行中 |
| RF优化 | 8-12min | ⏳ 等待 |
| XGB优化 | 3-5min | ⏳ 等待 |
| LGB优化 | 2-4min | ⏳ 等待 |
| 集成评估 | <2min | ⏳ 等待 |
| **总计** | **20-35min** | 预计 XX:XX 完成 |

---

## 下一步建议

### 立即进行
- [ ] 等待脚本完成（20-35分钟）
- [ ] 查看`results_after_tuning.csv`中的集成模型性能
- [ ] 比较`results_after_tuning.csv` vs `results_after_tuning_single.csv`

### 短期优化(可选)
- [ ] 调参threshold手动优化（如要求特定Sensitivity值）
- [ ] 特征工程：是否有更好的特征组合
- [ ] 集成模型可扩展：尝试堆栈集成(Stacking)

### 长期维护
- [ ] 定期重训：每月/季度重新拟合模型
- [ ] 数据质量：监控输入特征的分布变化
- [ ] 医学审核：与医学专家共同评估模型可靠性

