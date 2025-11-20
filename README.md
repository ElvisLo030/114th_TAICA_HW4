# TAICA HW4 - SVM 客戶流失預測

## 📋 專案簡介

本專案使用支援向量機（Support Vector Machine, SVM）建立銀行客戶流失預測模型。透過資料預處理、多種 SVM 配置比較、網格搜尋最佳參數等方式，找出最適合的模型配置來預測客戶是否會離開銀行。

## 🎯 專案目標

- 建立準確的客戶流失預測模型
- 比較不同 SVM 配置（Linear、RBF、Polynomial）的效能
- 透過網格搜尋找出最佳超參數
- 產生驗證集和測試集的預測結果

## 📁 專案結構

```
HW4/
├── data_preprocessing.py      # 資料預處理腳本
├── svm.py                     # SVM 模型訓練與評估腳本
├── eval.py                    # 預測結果評估腳本
├── requirements.txt           # Python 依賴套件
├── README.md                  # 專案說明文件
│
├── docs/                      # 文檔資料夾
│   ├── SVM模型參數文件.md     # SVM 參數選擇詳細說明
│   └── 預處理說明文件.md      # 資料預處理詳細說明
│
├── train.csv                  # 訓練集特徵資料
├── train_gt.csv              # 訓練集標籤資料
├── train_processed.csv       # 預處理後的訓練資料
│
├── val.csv                   # 驗證集特徵資料
├── val_gt.csv               # 驗證集標籤資料
├── val_pred.csv             # 驗證集預測結果
│
├── test.csv                 # 測試集特徵資料
├── test_pred.csv           # 測試集預測結果
│
├── data_analysis.png        # 資料分析視覺化圖表
└── svm_model_comparison.png # 模型比較視覺化圖表
```

## 🚀 快速開始

### 1. 環境設定

確保您的 Python 環境已安裝所需套件：

```bash
pip install -r requirements.txt
```

### 2. 執行流程

#### 步驟 1：資料預處理

```bash
python data_preprocessing.py
```

**功能說明：**
- 載入訓練資料（`train.csv` + `train_gt.csv`）
- 進行資料可視化分析
- 移除不必要的欄位（RowNumber、CustomerId、Surname）
- 處理類別型變數（Geography → One-Hot Encoding、Gender → Label Encoding）
- 特徵標準化（StandardScaler）
- 儲存處理後的資料至 `train_processed.csv`
- 產生資料分析圖表 `data_analysis.png`

**輸出檔案：**
- `train_processed.csv`：預處理後的訓練資料
- `data_analysis.png`：資料分析視覺化圖表

#### 步驟 2：訓練 SVM 模型

```bash
python svm.py
```

**功能說明：**
- 載入預處理後的訓練資料
- 載入並預處理驗證集和測試集
- 訓練多種 SVM 配置（10 種基準模型）
- 使用網格搜尋找出最佳參數
- 比較所有模型的效能
- 產生視覺化比較圖表
- 使用最佳模型產生預測結果
- 詳細評估最佳模型
- 儲存模型比較摘要

**輸出檔案：**
- `val_pred.csv`：驗證集預測結果
- `test_pred.csv`：測試集預測結果
- `svm_model_comparison.png`：模型比較視覺化圖表
- `model_comparison_summary.csv`：模型比較摘要

#### 步驟 3：評估預測結果（可選）

```bash
python eval.py val_gt.csv val_pred.csv
```

**功能說明：**
- 比較預測結果與真實標籤
- 計算準確率
- 顯示詳細統計資訊

**參數說明：**
- `ground_truth_file`：真實標籤檔案路徑
- `predicted_file`：預測結果檔案路徑
- `--no-details`：僅顯示準確率，不顯示詳細資訊

## 📊 資料說明

### 資料集特性

- **訓練集**：3,200 筆資料（50% 流失，50% 未流失）
- **驗證集**：400 筆資料
- **測試集**：400 筆資料

### 特徵欄位

| 欄位名稱 | 類型 | 說明 |
|---------|------|------|
| CreditScore | 數值 | 信用分數 |
| Geography | 類別 | 地理位置（France、Germany、Spain） |
| Gender | 類別 | 性別（Male、Female） |
| Age | 數值 | 年齡 |
| Tenure | 數值 | 客戶年資 |
| Balance | 數值 | 帳戶餘額 |
| NumOfProducts | 數值 | 持有產品數量 |
| HasCrCard | 二元 | 是否有信用卡 |
| IsActiveMember | 二元 | 是否為活躍會員 |
| EstimatedSalary | 數值 | 預估薪資 |

### 目標變數

- **Exited**：客戶是否離開銀行（0=未離開，1=已離開）

## 🔧 技術細節

### 資料預處理流程

1. **移除欄位**：移除 RowNumber、CustomerId、Surname
2. **類別編碼**：
   - Geography：One-Hot Encoding（產生 Geography_Germany、Geography_Spain）
   - Gender：Label Encoding（Female=0, Male=1）
3. **特徵標準化**：使用 StandardScaler 將所有數值特徵標準化

詳細說明請參考 [`docs/預處理說明文件.md`](docs/預處理說明文件.md)

### SVM 模型配置

本專案訓練了以下模型配置：

1. **Linear Kernel**
   - Linear_C1：C=1.0

2. **RBF Kernel**
   - RBF_C1_gamma_scale：C=1.0, gamma='scale'
   - RBF_C10_gamma_scale：C=10.0, gamma='scale'
   - RBF_C1_gamma_auto：C=1.0, gamma='auto'
   - RBF_C0.1_gamma_scale：C=0.1, gamma='scale'

3. **Polynomial Kernel**
   - Poly_degree3：degree=3, C=1.0
   - Poly_degree3_C05：degree=3, C=0.5 ⭐ **最佳模型**
   - Poly_degree2_C1：degree=2, C=1.0
   - Poly_degree3_C1_balanced：degree=3, C=1.0, class_weight='balanced'
   - Poly_degree2_C05_balanced：degree=2, C=0.5, class_weight='balanced'

4. **網格搜尋最佳參數**
   - 搜尋範圍：C=[0.1, 1, 10, 100], gamma=['scale', 'auto', 0.001, 0.01, 0.1], kernel=['rbf']
   - 使用 5 折交叉驗證

詳細說明請參考 [`docs/SVM模型參數文件.md`](docs/SVM模型參數文件.md)

### 最佳模型

**配置：**
- Kernel: Polynomial
- Degree: 3
- C: 0.5

**效能指標：**
- 驗證準確率：0.5875
- 靈敏度（Sensitivity）：0.6750
- 特異度（Specificity）：0.5000
- 過擬合差距：0.3300

**選擇理由：**
- 在所有表現良好的模型中，靈敏度最高（0.6750）
- 能更好地識別流失客戶（業務重點）
- 驗證準確率在可接受範圍內
- 訓練效率高（0.35 秒）

## 📈 模型評估指標

本專案使用以下指標評估模型效能：

- **準確率（Accuracy）**：整體預測正確的比例
- **靈敏度（Sensitivity/Recall）**：正確識別流失客戶的比例
- **特異度（Specificity）**：正確識別未流失客戶的比例
- **過擬合差距**：訓練準確率 - 驗證準確率
- **交叉驗證分數**：5 折交叉驗證的平均準確率

## 📝 依賴套件

```
pandas>=1.3.0
numpy>=1.19.5
scikit-learn>=1.0.0
matplotlib>=3.3.0
seaborn>=0.11.0
```

## 📚 文檔

- [`docs/預處理說明文件.md`](docs/預處理說明文件.md)：詳細說明資料預處理的每個步驟和原理
- [`docs/SVM模型參數文件.md`](docs/SVM模型參數文件.md)：詳細說明 SVM 參數選擇策略和不同配置的效果分析

## 🎓 專案特色

1. **完整的資料預處理流程**：包含資料清理、編碼、標準化等步驟
2. **多種模型配置比較**：訓練 10+ 種不同的 SVM 配置
3. **系統化的參數優化**：使用網格搜尋找出最佳參數
4. **詳細的效能評估**：多種指標評估模型表現
5. **視覺化分析**：產生資料分析和模型比較圖表
6. **完整的文檔**：提供詳細的技術說明文件

## 🔍 程式碼架構

### `SVMDataPreprocessor` 類別

負責資料預處理的所有步驟：
- `load_data()`：載入原始資料
- `visualize_data()`：資料可視化分析
- `remove_unnecessary_columns()`：移除不必要的欄位
- `encode_categorical_features()`：處理類別型變數
- `normalize_features()`：特徵標準化
- `save_processed_data()`：儲存處理後的資料

### `SVMModelTrainer` 類別

負責 SVM 模型的訓練和評估：
- `load_processed_data()`：載入預處理後的訓練資料
- `load_and_preprocess_validation_test()`：載入並預處理驗證集和測試集
- `train_baseline_models()`：訓練多種基準模型
- `grid_search_optimization()`：網格搜尋最佳參數
- `compare_models()`：比較所有模型的效能
- `visualize_results()`：產生視覺化比較圖表
- `generate_predictions()`：產生預測結果
- `detailed_evaluation()`：詳細評估最佳模型
- `save_model_summary()`：儲存模型比較摘要

