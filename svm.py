import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class SVMModelTrainer:
    """SVM 模型訓練器"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        self.scaler = None
        
    def load_processed_data(self, train_path='train_processed.csv'):
        """載入處理後的訓練資料"""
        print("=" * 60)
        print("步驟 1: 載入處理後的資料")
        print("=" * 60)
        
        df_train = pd.read_csv(train_path)
        self.X_train = df_train.drop('Exited', axis=1)
        self.y_train = df_train['Exited']
        
        print(f"✓ 訓練資料載入完成")
        print(f"  - 訓練樣本數: {len(self.X_train)}")
        print(f"  - 特徵數量: {self.X_train.shape[1]}")
        print(f"  - 特徵列表: {list(self.X_train.columns)}")
        print(f"  - 類別分布: 0={sum(self.y_train==0)}, 1={sum(self.y_train==1)}\n")
        
    def load_and_preprocess_validation_test(self):
        """載入並預處理驗證集和測試集"""
        print("=" * 60)
        print("步驟 2: 載入並預處理驗證集和測試集")
        print("=" * 60)
        
        # 載入驗證集
        df_val = pd.read_csv('val.csv')
        df_val_gt = pd.read_csv('val_gt.csv')
        
        # 載入測試集
        df_test = pd.read_csv('test.csv')
        
        print("✓ 原始資料載入完成")
        print(f"  - 驗證集: {len(df_val)} 筆")
        print(f"  - 測試集: {len(df_test)} 筆\n")
        
        # 使用相同的預處理流程
        print("進行預處理...")
        
        # 移除不必要的欄位
        columns_to_remove = ['RowNumber', 'CustomerId', 'Surname']
        df_val = df_val.drop(columns=columns_to_remove, errors='ignore')
        df_test = df_test.drop(columns=columns_to_remove, errors='ignore')
        
        # 處理類別變數 - Geography (One-Hot)
        val_geo_dummies = pd.get_dummies(df_val['Geography'], prefix='Geography', drop_first=True)
        test_geo_dummies = pd.get_dummies(df_test['Geography'], prefix='Geography', drop_first=True)
        
        # 處理類別變數 - Gender (Label Encoding)
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        df_val['Gender'] = le.fit_transform(df_val['Gender'])
        df_test['Gender'] = le.transform(df_test['Gender'])
        
        # 移除原始 Geography 並加入編碼後的欄位
        df_val = df_val.drop('Geography', axis=1)
        df_test = df_test.drop('Geography', axis=1)
        df_val = pd.concat([df_val, val_geo_dummies], axis=1)
        df_test = pd.concat([df_test, test_geo_dummies], axis=1)
        
        # 確保欄位順序一致
        df_val = df_val[self.X_train.columns]
        df_test = df_test[self.X_train.columns]
        
        # 使用訓練集的 scaler 進行標準化
        self.scaler = StandardScaler()
        self.scaler.fit(self.X_train)
        
        self.X_val = pd.DataFrame(
            self.scaler.transform(df_val),
            columns=df_val.columns
        )
        self.X_test = pd.DataFrame(
            self.scaler.transform(df_test),
            columns=df_test.columns
        )
        self.y_val = df_val_gt['Exited']
        
        print("✓ 預處理完成")
        print(f"  - 驗證集特徵: {self.X_val.shape}")
        print(f"  - 測試集特徵: {self.X_test.shape}\n")
        
    def train_baseline_models(self):
        """訓練基準模型（不同配置）"""
        print("=" * 60)
        print("步驟 3: 訓練多種 SVM 配置")
        print("=" * 60)
        
        # 定義不同的模型配置
        model_configs = {
            'Linear_C1': {
                'kernel': 'linear',
                'C': 1.0,
                'description': 'Linear kernel, C=1.0 (基準線性模型)'
            },
            'RBF_C1_gamma_scale': {
                'kernel': 'rbf',
                'C': 1.0,
                'gamma': 'scale',
                'description': 'RBF kernel, C=1.0, gamma=scale (預設 RBF)'
            },
            'RBF_C10_gamma_scale': {
                'kernel': 'rbf',
                'C': 10.0,
                'gamma': 'scale',
                'description': 'RBF kernel, C=10.0, gamma=scale (高正則化)'
            },
            'RBF_C1_gamma_auto': {
                'kernel': 'rbf',
                'C': 1.0,
                'gamma': 'auto',
                'description': 'RBF kernel, C=1.0, gamma=auto'
            },
            'RBF_C0.1_gamma_scale': {
                'kernel': 'rbf',
                'C': 0.1,
                'gamma': 'scale',
                'description': 'RBF kernel, C=0.1, gamma=scale (低正則化)'
            },
            'Poly_degree3': {
                'kernel': 'poly',
                'degree': 3,
                'C': 1.0,
                'description': 'Polynomial kernel, degree=3, C=1.0'
            },
            'Poly_degree3_C05': {
                'kernel': 'poly',
                'degree': 3,
                'C': 0.5,
                'description': 'Polynomial kernel, degree=3, C=0.5 (減少過擬合)'
            },
            'Poly_degree2_C1': {
                'kernel': 'poly',
                'degree': 2,
                'C': 1.0,
                'description': 'Polynomial kernel, degree=2, C=1.0 (降低複雜度)'
            },
            'Poly_degree3_C1_balanced': {
                'kernel': 'poly',
                'degree': 3,
                'C': 1.0,
                'class_weight': 'balanced',
                'description': 'Polynomial kernel, degree=3, C=1.0, class_weight=balanced (提升靈敏度)'
            },
            'Poly_degree2_C05_balanced': {
                'kernel': 'poly',
                'degree': 2,
                'C': 0.5,
                'class_weight': 'balanced',
                'description': 'Polynomial kernel, degree=2, C=0.5, class_weight=balanced (減少過擬合+提升靈敏度)'
            }
        }
        
        print(f"將訓練 {len(model_configs)} 種不同配置...\n")
        
        for name, config in model_configs.items():
            print(f"訓練模型: {name}")
            print(f"  配置: {config['description']}")
            
            start_time = time.time()
            
            # 建立模型
            params = {k: v for k, v in config.items() if k != 'description'}
            model = SVC(**params, random_state=42)
            
            # 訓練
            model.fit(self.X_train, self.y_train)
            
            # 預測
            y_train_pred = model.predict(self.X_train)
            y_val_pred = model.predict(self.X_val)
            
            # 計算準確率
            train_acc = accuracy_score(self.y_train, y_train_pred)
            val_acc = accuracy_score(self.y_val, y_val_pred)
            
            # 計算靈敏度（Sensitivity/Recall）
            from sklearn.metrics import recall_score, confusion_matrix
            val_sensitivity = recall_score(self.y_val, y_val_pred)
            cm = confusion_matrix(self.y_val, y_val_pred)
            tn, fp, fn, tp = cm.ravel()
            val_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            # 計算過擬合程度
            overfitting = train_acc - val_acc
            
            # 交叉驗證
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5)
            
            train_time = time.time() - start_time
            
            # 儲存結果
            self.models[name] = model
            self.results[name] = {
                'config': config,
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'val_sensitivity': val_sensitivity,
                'val_specificity': val_specificity,
                'overfitting': overfitting,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'train_time': train_time,
                'y_val_pred': y_val_pred
            }
            
            print(f"  ✓ 訓練準確率: {train_acc:.4f}")
            print(f"  ✓ 驗證準確率: {val_acc:.4f}")
            print(f"  ✓ 靈敏度（Sensitivity）: {val_sensitivity:.4f}")
            print(f"  ✓ 特異度（Specificity）: {val_specificity:.4f}")
            print(f"  ✓ 過擬合差距: {overfitting:.4f}")
            print(f"  ✓ 交叉驗證: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
            print(f"  ✓ 訓練時間: {train_time:.2f} 秒")
            print()
            
    def grid_search_optimization(self):
        """使用網格搜尋找最佳參數"""
        print("=" * 60)
        print("步驟 4: 網格搜尋最佳參數")
        print("=" * 60)
        
        # 定義參數網格
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            'kernel': ['rbf']
        }
        
        print("參數網格:")
        for key, values in param_grid.items():
            print(f"  {key}: {values}")
        print(f"\n總共將測試 {len(param_grid['C']) * len(param_grid['gamma']) * len(param_grid['kernel'])} 種組合\n")
        
        # 網格搜尋
        grid_search = GridSearchCV(
            SVC(random_state=42),
            param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        print("開始網格搜尋...")
        start_time = time.time()
        grid_search.fit(self.X_train, self.y_train)
        search_time = time.time() - start_time
        
        print(f"\n✓ 網格搜尋完成 (耗時 {search_time:.2f} 秒)")
        print(f"\n最佳參數:")
        for param, value in grid_search.best_params_.items():
            print(f"  {param}: {value}")
        print(f"\n最佳交叉驗證分數: {grid_search.best_score_:.4f}")
        
        # 使用最佳參數訓練模型
        self.best_model = grid_search.best_estimator_
        
        # 評估最佳模型
        y_train_pred = self.best_model.predict(self.X_train)
        y_val_pred = self.best_model.predict(self.X_val)
        
        train_acc = accuracy_score(self.y_train, y_train_pred)
        val_acc = accuracy_score(self.y_val, y_val_pred)
        
        # 計算靈敏度
        from sklearn.metrics import recall_score, confusion_matrix
        val_sensitivity = recall_score(self.y_val, y_val_pred)
        cm = confusion_matrix(self.y_val, y_val_pred)
        tn, fp, fn, tp = cm.ravel()
        val_specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        overfitting = train_acc - val_acc
        
        print(f"\n最佳模型效能:")
        print(f"  訓練準確率: {train_acc:.4f}")
        print(f"  驗證準確率: {val_acc:.4f}")
        print(f"  靈敏度（Sensitivity）: {val_sensitivity:.4f}")
        print(f"  過擬合差距: {overfitting:.4f}\n")
        
        # 儲存最佳模型結果
        self.models['Best_GridSearch'] = self.best_model
        self.results['Best_GridSearch'] = {
            'config': {'description': f"Best: {grid_search.best_params_}"},
            'train_accuracy': train_acc,
            'val_accuracy': val_acc,
            'val_sensitivity': val_sensitivity,
            'val_specificity': val_specificity,
            'overfitting': overfitting,
            'cv_mean': grid_search.best_score_,
            'cv_std': 0,
            'train_time': search_time,
            'y_val_pred': y_val_pred
        }
        
        return grid_search
        
    def compare_models(self):
        """比較所有模型的效能"""
        print("=" * 60)
        print("步驟 5: 模型效能比較")
        print("=" * 60)
        
        # 建立比較表格
        comparison_data = []
        for name, result in self.results.items():
            comparison_data.append({
                '模型': name,
                '訓練準確率': f"{result['train_accuracy']:.4f}",
                '驗證準確率': f"{result['val_accuracy']:.4f}",
                '靈敏度': f"{result.get('val_sensitivity', 0):.4f}",
                '過擬合差距': f"{result.get('overfitting', 0):.4f}",
                '交叉驗證': f"{result['cv_mean']:.4f} (±{result['cv_std']:.4f})",
                '訓練時間(秒)': f"{result['train_time']:.2f}"
            })
        
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('驗證準確率', ascending=False)
        
        print("\n模型效能比較表:")
        print(df_comparison.to_string(index=False))
        print()
        
        # 找出最佳模型
        best_model_name = max(self.results.items(), 
                             key=lambda x: x[1]['val_accuracy'])[0]
        best_val_acc = self.results[best_model_name]['val_accuracy']
        
        print(f"✓ 最佳模型: {best_model_name}")
        print(f"  驗證準確率: {best_val_acc:.4f}\n")
        
        return df_comparison
        
    def visualize_results(self):
        """視覺化比較結果"""
        print("=" * 60)
        print("步驟 6: 產生視覺化比較圖")
        print("=" * 60)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('SVM 模型比較分析', fontsize=16, y=0.995)
        
        # 準備資料
        model_names = list(self.results.keys())
        train_accs = [self.results[m]['train_accuracy'] for m in model_names]
        val_accs = [self.results[m]['val_accuracy'] for m in model_names]
        cv_means = [self.results[m]['cv_mean'] for m in model_names]
        train_times = [self.results[m]['train_time'] for m in model_names]
        
        # 圖1: 訓練 vs 驗證準確率
        x = np.arange(len(model_names))
        width = 0.35
        axes[0, 0].bar(x - width/2, train_accs, width, label='訓練準確率', alpha=0.8)
        axes[0, 0].bar(x + width/2, val_accs, width, label='驗證準確率', alpha=0.8)
        axes[0, 0].set_xlabel('模型')
        axes[0, 0].set_ylabel('準確率')
        axes[0, 0].set_title('訓練 vs 驗證準確率')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=0.8, color='r', linestyle='--', alpha=0.5, label='80% 基準線')
        
        # 圖2: 驗證準確率排名
        sorted_indices = np.argsort(val_accs)
        sorted_names = [model_names[i] for i in sorted_indices]
        sorted_val_accs = [val_accs[i] for i in sorted_indices]
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(sorted_names)))
        axes[0, 1].barh(sorted_names, sorted_val_accs, color=colors)
        axes[0, 1].set_xlabel('驗證準確率')
        axes[0, 1].set_title('模型驗證準確率排名')
        axes[0, 1].grid(True, alpha=0.3, axis='x')
        
        # 圖3: 過擬合分析
        overfitting = [self.results[m].get('overfitting', train_accs[i] - val_accs[i]) 
                      for i, m in enumerate(model_names)]
        colors = ['red' if x > 0.35 else 'orange' if x > 0.20 else 'green' for x in overfitting]
        axes[1, 0].bar(model_names, overfitting, color=colors, alpha=0.7)
        axes[1, 0].set_xlabel('模型')
        axes[1, 0].set_ylabel('過擬合程度 (訓練準確率 - 驗證準確率)')
        axes[1, 0].set_title('過擬合分析')
        axes[1, 0].set_xticklabels(model_names, rotation=45, ha='right')
        axes[1, 0].axhline(y=0.05, color='orange', linestyle='--', alpha=0.5, label='5% 警戒線')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 圖4: 訓練時間比較
        axes[1, 1].bar(model_names, train_times, color='skyblue', alpha=0.8)
        axes[1, 1].set_xlabel('模型')
        axes[1, 1].set_ylabel('訓練時間 (秒)')
        axes[1, 1].set_title('訓練時間比較')
        axes[1, 1].set_xticklabels(model_names, rotation=45, ha='right')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('svm_model_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ 視覺化圖表已儲存至: svm_model_comparison.png\n")
        
    def generate_predictions(self):
        """產生預測結果檔案"""
        print("=" * 60)
        print("步驟 7: 產生預測結果")
        print("=" * 60)
        
        # 選擇最佳模型（考慮準確率、靈敏度和過擬合）
        # 優先選擇：驗證準確率高、靈敏度高、過擬合小的模型
        def score_model(name, result):
            val_acc = result['val_accuracy']
            sensitivity = result.get('val_sensitivity', 0)
            overfitting = result.get('overfitting', 1.0)
            
            # 排除 RBF 模型（驗證準確率都是50%，等同隨機猜測）
            if 'RBF' in name or 'GridSearch' in name:
                return -1
            
            # 排除驗證準確率低於55%的模型
            if val_acc < 0.55:
                return -1
            
            # 綜合評分：準確率權重0.4，靈敏度權重0.4，過擬合懲罰0.2
            # 靈敏度權重提高，因為業務需求更重視識別流失客戶
            score = (val_acc * 0.4 + sensitivity * 0.4) - (overfitting * 0.2)
            return score
        
        best_model_name = max(self.results.items(), key=lambda x: score_model(x[0], x[1]))[0]
        best_model = self.models[best_model_name]
        best_result = self.results[best_model_name]
        
        print(f"使用最佳模型: {best_model_name}")
        print(f"  驗證準確率: {best_result['val_accuracy']:.4f}")
        print(f"  靈敏度（Sensitivity）: {best_result.get('val_sensitivity', 0):.4f}")
        print(f"  過擬合差距: {best_result.get('overfitting', 0):.4f}")
        print(f"  配置: {best_result['config']['description']}\n")
        
        # 驗證集預測
        val_predictions = best_model.predict(self.X_val)
        val_pred_df = pd.DataFrame({'Exited': val_predictions})
        val_pred_df.to_csv('val_pred.csv', index=False)
        print("✓ 驗證集預測已儲存至: val_pred.csv")
        
        # 測試集預測
        test_predictions = best_model.predict(self.X_test)
        test_pred_df = pd.DataFrame({'Exited': test_predictions})
        test_pred_df.to_csv('test_pred.csv', index=False)
        print("✓ 測試集預測已儲存至: test_pred.csv\n")
        
        # 顯示預測結果統計
        print("預測結果統計:")
        print(f"  驗證集 - 預測為流失: {sum(val_predictions)} ({sum(val_predictions)/len(val_predictions)*100:.1f}%)")
        print(f"  驗證集 - 預測為未流失: {len(val_predictions)-sum(val_predictions)} ({(len(val_predictions)-sum(val_predictions))/len(val_predictions)*100:.1f}%)")
        print(f"  測試集 - 預測為流失: {sum(test_predictions)} ({sum(test_predictions)/len(test_predictions)*100:.1f}%)")
        print(f"  測試集 - 預測為未流失: {len(test_predictions)-sum(test_predictions)} ({(len(test_predictions)-sum(test_predictions))/len(test_predictions)*100:.1f}%)\n")
        
    def detailed_evaluation(self):
        """詳細評估最佳模型"""
        print("=" * 60)
        print("步驟 8: 詳細模型評估")
        print("=" * 60)
        
        best_model_name = max(self.results.items(), 
                             key=lambda x: x[1]['val_accuracy'])[0]
        best_model = self.models[best_model_name]
        
        # 驗證集預測
        y_val_pred = best_model.predict(self.X_val)
        
        # 混淆矩陣
        cm = confusion_matrix(self.y_val, y_val_pred)
        
        print(f"\n最佳模型: {best_model_name}")
        print("\n分類報告:")
        print(classification_report(self.y_val, y_val_pred, 
                                   target_names=['未流失(0)', '已流失(1)']))
        
        print("混淆矩陣:")
        print(f"                預測")
        print(f"實際     未流失(0)  已流失(1)")
        print(f"未流失(0)    {cm[0,0]:4d}      {cm[0,1]:4d}")
        print(f"已流失(1)    {cm[1,0]:4d}      {cm[1,1]:4d}")
        print()
        
        # 計算額外指標
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp)
        sensitivity = tp / (tp + fn)
        
        print("額外評估指標:")
        print(f"  靈敏度 (Sensitivity/Recall): {sensitivity:.4f}")
        print(f"  特異度 (Specificity): {specificity:.4f}")
        print(f"  假陽性率 (FPR): {fp/(fp+tn):.4f}")
        print(f"  假陰性率 (FNR): {fn/(fn+tp):.4f}\n")
        
    def save_model_summary(self):
        """儲存模型比較摘要"""
        print("=" * 60)
        print("步驟 9: 儲存模型摘要")
        print("=" * 60)
        
        summary_data = []
        for name, result in self.results.items():
            summary_data.append({
                '模型名稱': name,
                '配置說明': result['config']['description'],
                '訓練準確率': result['train_accuracy'],
                '驗證準確率': result['val_accuracy'],
                '交叉驗證平均': result['cv_mean'],
                '交叉驗證標準差': result['cv_std'],
                '訓練時間': result['train_time']
            })
        
        df_summary = pd.DataFrame(summary_data)
        df_summary = df_summary.sort_values('驗證準確率', ascending=False)
        df_summary.to_csv('model_comparison_summary.csv', index=False)
        
        print("✓ 模型比較摘要已儲存至: model_comparison_summary.csv\n")


def main():
    """主程式"""
    print("\n" + "=" * 60)
    print("SVM 模型訓練與比較程式")
    print("=" * 60 + "\n")
    
    # 初始化訓練器
    trainer = SVMModelTrainer()
    
    # 1. 載入處理後的訓練資料
    trainer.load_processed_data('train_processed.csv')
    
    # 2. 載入並預處理驗證集和測試集
    trainer.load_and_preprocess_validation_test()
    
    # 3. 訓練多種基準模型
    trainer.train_baseline_models()
    
    # 4. 網格搜尋最佳參數
    trainer.grid_search_optimization()
    
    # 5. 比較所有模型
    trainer.compare_models()
    
    # 6. 視覺化比較結果
    trainer.visualize_results()
    
    # 7. 產生預測結果
    trainer.generate_predictions()
    
    # 8. 詳細評估
    trainer.detailed_evaluation()
    
    # 9. 儲存摘要
    trainer.save_model_summary()
    
    print("=" * 60)
    print("程式執行完成！")
    print("=" * 60)
    print("\n產生的檔案:")
    print("  - val_pred.csv              (驗證集預測結果)")
    print("  - test_pred.csv             (測試集預測結果)")
    print("  - svm_model_comparison.png  (模型比較視覺化)")
    print("  - model_comparison_summary.csv  (模型比較摘要)")
    print()


if __name__ == "__main__":
    main()

