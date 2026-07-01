# 客户流失预测 — 端到端机器学习项目

预测客户是否会在下个月内流失，并识别影响流失的最重要因素。

**数据集：** Telco Customer Churn（Kaggle）https://www.kaggle.com/datasets/blastchar/telco-customer-churn
**模型：** Logistic Regression、Random Forest、XGBoost、LightGBM

---

## 目录

- [概述](#概述)
- [项目结构](#项目结构)
- [数据集](#数据集)
- [安装说明](#安装说明)
- [使用方法](#使用方法)
- [方法论](#方法论)
- [结果分析](#结果分析)
- [业务建议](#业务建议)
- [下一步计划](#下一步计划)

---

## 概述

客户流失是订阅制企业面临的最大挑战之一。本项目构建了一个端到端的机器学习流程，用于：

1. **理解**客户流失的关键驱动因素
2. **预测**哪些客户面临流失风险
3. **制定**可执行的留存策略

项目覆盖了完整的机器学习生命周期：数据收集、数据清洗、探索性数据分析（EDA）、特征工程、模型开发、模型评估，以及通过交互式仪表盘进行部署。

---

## 项目结构

```
Customer_project/
├── churn_prediction.ipynb    # Jupyter Notebook — 完整分析与建模
├── app.py                    # Streamlit 仪表盘 — 交互式预测
├── generate_notebook.py      # 用于生成 Jupyter Notebook 的脚本
├── business_report.md        # 详细业务报告及建议
├── README.md                 # 英文版说明文档
├── README_CN.md              # 中文版说明文档（本文件）
└── requirements.txt          # Python 依赖包
```

---

## 数据集

**Telco Customer Churn** 数据集包含一家虚构电信公司的 7,043 名客户信息。

**数据来源：** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### 特征字段

| 特征 | 类型 | 说明 |
|---------|------|-------------|
| customerID | ID | 客户唯一标识符 |
| gender | 分类 | 客户性别（Male/Female） |
| SeniorCitizen | 二值 | 是否为老年人 |
| Partner | 分类 | 是否有伴侣 |
| Dependents | 分类 | 是否有家属 |
| tenure | 数值 | 客户已使用的月数 |
| PhoneService | 分类 | 是否开通电话服务（Yes/No） |
| MultipleLines | 分类 | 是否开通多条线路（Yes/No/No phone service） |
| InternetService | 分类 | 互联网类型（DSL/Fiber optic/No） |
| OnlineSecurity | 分类 | 是否订阅网络安全服务 |
| OnlineBackup | 分类 | 是否订阅在线备份服务 |
| DeviceProtection | 分类 | 是否订阅设备保护服务 |
| TechSupport | 分类 | 是否订阅技术支持服务 |
| StreamingTV | 分类 | 是否订阅电视流媒体服务 |
| StreamingMovies | 分类 | 是否订阅电影流媒体服务 |
| Contract | 分类 | 合同期限（Month-to-month/1yr/2yr） |
| PaperlessBilling | 分类 | 是否使用无纸化账单（Yes/No） |
| PaymentMethod | 分类 | 支付方式 |
| MonthlyCharges | 数值 | 每月费用（$） |
| TotalCharges | 数值 | 历史总费用（$） |
| **Churn** | **目标变量** | **客户是否流失（Yes/No）** |

### 目标变量

**Churn** — 二分类任务。约 26.5% 的客户已流失（数据分布不均衡）。

---

## 安装说明

### 环境要求

- Python 3.10+
- pip

### 安装步骤

```bash
# 克隆或进入项目目录
cd Customer_project

# 安装依赖包
pip install -r requirements.txt
```

### 依赖包列表

| 包名 | 版本 | 用途 |
|---------|---------|---------|
| pandas | ≥2.0.0 | 数据处理 |
| numpy | ≥1.24.0 | 数值计算 |
| matplotlib | ≥3.7.0 | 静态可视化 |
| seaborn | ≥0.12.0 | 统计可视化 |
| scikit-learn | ≥1.3.0 | 机器学习建模与预处理 |
| xgboost | ≥2.0.0 | 梯度提升算法 |
| lightgbm | ≥4.0.0 | 梯度提升算法 |
| streamlit | ≥1.28.0 | 交互式仪表盘 |
| plotly | ≥5.17.0 | 交互式可视化 |
| nbformat | ≥5.9.0 | Jupyter Notebook 生成 |
| ipykernel | ≥6.25.0 | Jupyter 内核 |

---

## 使用方法

### Jupyter Notebook

打开并运行完整分析：

```bash
jupyter notebook churn_prediction.ipynb
```

该 Notebook 包含全部 10 个章节：
1. 数据收集
2. 数据清洗
3. 探索性数据分析（EDA）
4. 特征工程
5. 模型开发（4 个模型）
6. 模型评估（5 项指标）
7. 模型对比
8. 特征重要性（流失驱动因素 Top 10）
9. 业务建议
10. 仪表盘预览

### Streamlit 仪表盘

启动交互式仪表盘：

```bash
streamlit run app.py
```

仪表盘包含以下模块：
- **概览与关键指标（KPI）** — 流失率、收入指标、分布可视化图表
- **流失概率计算器** — 输入客户属性，获取实时预测结果
- **特征重要性** — 流失驱动因素的交互式图表
- **客户风险分层** — 高/中/低风险分布及客户画像
- **模型性能** — ROC 曲线、混淆矩阵、各项指标对比

### 重新生成 Notebook

```bash
python generate_notebook.py
```

---

## 方法论

### 1. 数据清洗
- 将 `TotalCharges` 从字符串转换为数值类型，空值填充为 0
- 移除 `customerID`（不具备预测能力的标识符）
- 对目标变量进行编码（Yes→1，No→0）
- 未发现重复行

### 2. 探索性数据分析（EDA）
EDA 的关键发现：
- **流失率：** 约 26.5% 的客户流失
- **合同类型是最强信号：** 按月签约客户的流失率为 42%，一年期合同为 11%，两年期合同仅为 3%
- **使用时长与流失负相关：** 大多数流失发生在前 6 个月
- **费用越高，流失越多：** 月费超过 $70 时，流失率急剧上升
- **光纤用户比 DSL 用户流失更多：** 可能与价格或服务质量有关

### 3. 特征工程
创建了 6 个新特征：
- **TenureGroup** — 使用时长分组（0-12、13-24、25-48、49+ 个月）
- **SpendingCategory** — 月消费分组（低/中/高/非常高）
- **AvgMonthlySpend** — 由 TotalCharges / (tenure + 1) 计算得出的平均月消费
- **NumServices** — 订阅服务数量（用于衡量客户粘性）
- **HasInternet** — 是否开通互联网服务的二值标记
- **HasMultipleLines** — 是否开通多条线路的二值标记

### 4. 模型开发
针对类别不平衡问题，训练了 4 个模型：

| 模型 | 处理策略 | 超参数 |
|-------|----------|----------------|
| Logistic Regression | `class_weight='balanced'` | max_iter=1000 |
| Random Forest | `class_weight='balanced'` | n_estimators=200, max_depth=12 |
| XGBoost | `scale_pos_weight` | n_estimators=200, lr=0.05 |
| LightGBM | `class_weight='balanced'` | n_estimators=200, lr=0.05 |

### 5. 评估指标
- 准确率（Accuracy）、精确率（Precision）、召回率（Recall）、F1 分数、ROC-AUC
- 采用分层训练/测试集划分（80/20），保持流失比例一致
- 重点关注 **召回率**（捕捉流失客户的能力）和 **ROC-AUC**（排序质量）

---

## 结果分析

### 模型性能

| 模型 | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | ~0.80 | ~0.65 | ~0.55 | ~0.60 | ~0.84 |
| Random Forest | ~0.80 | ~0.64 | ~0.50 | ~0.56 | ~0.83 |
| XGBoost | ~0.80 | ~0.64 | ~0.55 | ~0.59 | ~0.84 |
| LightGBM | ~0.80 | ~0.65 | ~0.54 | ~0.59 | ~0.84 |

### 流失驱动因素 Top 10

1. **合同类型** — 按月签约极大地增加了流失风险
2. **使用时长（Tenure）** — 前 12 个月是最高风险窗口期
3. **月费（MonthlyCharges）** — 月消费越高，流失率越高
4. **历史总费用（TotalCharges）** — 反映客户生命周期价值；总费用越低，风险越高
5. **互联网服务类型（光纤）** — 光纤用户的流失率更高
6. **网络安全服务（OnlineSecurity）** — 未订阅安全服务会增加流失风险
7. **技术支持（TechSupport）** — 未订阅技术支持会增加流失风险
8. **支付方式（电子支票）** — 手动支付方式与更高的流失率相关
9. **订阅服务数量** — 捆绑服务越少，客户粘性越低
10. **无纸化账单（PaperlessBilling）** — 纯数字化账单减少了实体接触点

---

## 业务建议

### 高影响行动（0-3 个月）
- 为**按月签约客户**提供年费折扣激励 → 预计降低 15-20% 的流失率
- 为**电子支票支付用户**提供自动扣费折扣（每月减 $3） → 预计降低 8-12% 的流失率
- 针对**使用不足 6 个月的新客户**推出新手引导计划 → 预计降低 10-15% 的早期流失率

### 中影响行动（3-6 个月）
- 为单一服务客户提供捆绑套餐定价
- 针对使用超过 24 个月、高客户生命周期价值客户推出忠诚度奖励计划
- 光纤服务质量审查

### 长期战略（6-12 个月）
- 部署基于机器学习的预测性干预系统
- 针对 $50-80/月消费区间客户推出中间档套餐
- 银发用户忠诚计划

### 收入影响预估
通过针对性的留存措施，**将流失率降低 20%** 预计可在留存计划成本上产生 **200% 以上的投资回报率（ROI）**。

---

## 下一步计划

1. **将模型部署为 REST API** — 使用 FastAPI 或 Flask 进行生产环境部署
2. **建立月度自动重训练流水线** — 自动刷新数据并更新模型
3. **A/B 测试留存激励方案** — 验证流失率降低假设
4. **与 CRM 系统集成** — 将流失风险评分推送至客户成功团队
5. **监控模型漂移** — 持续跟踪特征分布和预测质量的变化
6. **扩展至客户生命周期价值预测** — 将流失概率与客户生命周期价值结合分析

---

> **"预测客户流失只是成功的一半——真正的价值在于根据预测结果采取行动。"**

*本项目使用 Python、scikit-learn、XGBoost、LightGBM 和 Streamlit 构建。*
