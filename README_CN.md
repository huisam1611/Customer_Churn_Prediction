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

![客户流失分布](churn_distribution.png)

---

## 项目结构

```
Customer_project/
├── churn_prediction.ipynb    # 历史探索性分析 Notebook
├── app.py                    # Streamlit 仪表盘 — 交互式预测
├── churn_model.py            # 共用清理、One-Hot Pipeline 及评分
├── test_smoke.py             # 快速 synthetic-data 回归检查
├── pages/1_About.py          # 仪表盘方法与数据说明
├── .streamlit/config.toml    # Streamlit 主题及安全设置
├── README.md                 # 英文版说明文档
├── README_CN.md              # 中文版说明文档（本文件）
├── LICENSE                   # 项目代码的 MIT 授权
└── requirements.txt          # Python 依赖包
```

---

## 数据集

**Telco Customer Churn** 数据集包含一家虚构电信公司的 7,043 名客户信息。

**数据来源：** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

如要使用 Kaggle 下载版本，请放在
`dataset/Telco-Customer-Churn.csv`。如果本机没有该文件，仪表盘会在运行时
读取 IBM GitHub 的公开副本；本 repository 不会重新分发该数据集。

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
| streamlit | ≥1.51.0 | 交互式仪表盘 |
| plotly | ≥5.17.0 | 交互式可视化 |

---

## 使用方法

### Jupyter Notebook

Notebook 保存原始探索分析，其 LabelEncoder 模型输出不是当前 dashboard
结果；现行 One-Hot 实作位于 `churn_model.py`。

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
- **流失风险分数** — 未校准的 0–100 分数及示范分层
- **特征重要性** — 流失驱动因素的交互式图表
- **客户风险分层** — 高/中/低风险分布及客户画像
- **模型性能** — ROC 曲线、指标表格及可视化比较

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
无序类别使用 `OneHotEncoder(handle_unknown="ignore")`。每个模型都以
scikit-learn `Pipeline` 包含已拟合的 `ColumnTransformer` 和 estimator，
确保训练、测试及单笔评分使用相同转换流程。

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
| Logistic Regression | 0.7417 | 0.5087 | **0.7834** | 0.6168 | **0.8464** |
| Random Forest | 0.7651 | 0.5408 | 0.7620 | 0.6326 | 0.8430 |
| XGBoost | 0.7644 | 0.5404 | 0.7513 | 0.6286 | 0.8374 |
| LightGBM | **0.7672** | **0.5437** | 0.7647 | **0.6356** | 0.8386 |

以上结果来自 random seed 42 的单次分层 80/20 划分。流失风险分数固定使用
Logistic Regression，测试集不会用于自动选择计算器模型。

Dashboard 的 `predict_proba` 输出会显示为**未校准风险分数**，不是现实流失
概率；30／50 是示范阈值，后续行动选项也未经过实验验证。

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

## 业务假设

数据中的相关性适合用来提出实验，而不是证明干预效果：

- 对按月签约客户测试年费合约优惠。
- 对使用不足六个月的客户测试新手支持计划。
- 调查光纤客户的服务质量及价格体验。
- 测试自动扣费或组合服务能否改善留存率。

Notebook 包含一个说明性情境：假设流失降低 20%，每位目标客户的年度留存成本为
$50，计算结果为 135% ROI。这不是实测商业成果，必须通过受控实验验证假设。

---

## 下一步计划

1. 使用交叉验证及独立最终 holdout 验证模型。
2. 校准预测概率，并按照业务成本选择阈值。
3. 通过受控实验测试客户留存假设。
4. 正式使用前加入漂移、公平性及数据质量监控。

## Smoke Test

执行快速、离线检查：

```bash
python test_smoke.py
```

测试使用 synthetic data 验证 23 个输入栏位、四条已拟合 Pipeline、随数据变化
的转换特征名称、未知类别处理及单笔风险分数范围；不会 import Streamlit 或下载数据。

## 限制

这是使用虚构、静态电信数据集制作的作品集原型。项目只使用一次训练／测试划分，
不能证明因果关系，也没有在真实客户环境验证。在进一步测试和治理前，不应将风险标签
或建议用于真实客户决策。

## 授权

项目代码采用 [MIT License](LICENSE)。Kaggle／IBM 数据集受其自身条款约束，
不属于代码授权范围。

---

> **"预测客户流失只是成功的一半——真正的价值在于根据预测结果采取行动。"**

*本项目使用 Python、scikit-learn、XGBoost、LightGBM 和 Streamlit 构建。*
