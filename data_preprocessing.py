import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# 設定中文字體（Mac系統）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class SVMDataPreprocessor:
    """SVM 資料預處理器"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        
    def load_data(self, features_path, labels_path):
        """載入資料"""
        print("=" * 60)
        print("步驟 1: 載入資料")
        print("=" * 60)
        
        # 讀取特徵資料和標籤資料
        self.df_features = pd.read_csv(features_path)
        self.df_labels = pd.read_csv(labels_path)
        
        # 合併資料
        self.df = pd.concat([self.df_features, self.df_labels], axis=1)
        
        print(f"✓ 資料載入完成")
        print(f"  - 資料筆數: {len(self.df)}")
        print(f"  - 特徵數量: {len(self.df.columns) - 1}")
        print(f"\n資料欄位:\n{self.df.columns.tolist()}\n")
        print(f"前 5 筆資料:\n{self.df.head()}\n")
        
        return self.df
    
    def visualize_data(self, save_path='data_analysis.png'):
        """資料可視化分析"""
        print("=" * 60)
        print("步驟 2: 資料可視化分析")
        print("=" * 60)
        
        # 建立視覺化圖表
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('銀行客戶流失資料分析', fontsize=16, y=0.995)
        
        # 1. 目標變數分布
        target_counts = self.df['Exited'].value_counts()
        axes[0, 0].bar(['未離開 (0)', '已離開 (1)'], target_counts.values, color=['green', 'red'])
        axes[0, 0].set_title('目標變數分布 (Exited)')
        axes[0, 0].set_ylabel('數量')
        for i, v in enumerate(target_counts.values):
            axes[0, 0].text(i, v + 50, str(v), ha='center', va='bottom')
        
        # 2. 年齡分布
        axes[0, 1].hist(self.df['Age'], bins=30, color='skyblue', edgecolor='black')
        axes[0, 1].set_title('年齡分布')
        axes[0, 1].set_xlabel('年齡')
        axes[0, 1].set_ylabel('數量')
        
        # 3. 信用分數分布
        axes[0, 2].hist(self.df['CreditScore'], bins=30, color='lightcoral', edgecolor='black')
        axes[0, 2].set_title('信用分數分布')
        axes[0, 2].set_xlabel('信用分數')
        axes[0, 2].set_ylabel('數量')
        
        # 4. 地理位置分布
        geo_counts = self.df['Geography'].value_counts()
        axes[1, 0].bar(geo_counts.index, geo_counts.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[1, 0].set_title('地理位置分布')
        axes[1, 0].set_ylabel('數量')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. 性別分布
        gender_counts = self.df['Gender'].value_counts()
        axes[1, 1].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', 
                       colors=['#95E1D3', '#F38181'])
        axes[1, 1].set_title('性別分布')
        
        # 6. 帳戶餘額分布
        axes[1, 2].hist(self.df['Balance'], bins=30, color='lightgreen', edgecolor='black')
        axes[1, 2].set_title('帳戶餘額分布')
        axes[1, 2].set_xlabel('餘額')
        axes[1, 2].set_ylabel('數量')
        
        # 7. 年齡 vs 離開率
        age_exit = self.df.groupby('Age')['Exited'].mean()
        axes[2, 0].plot(age_exit.index, age_exit.values, marker='o', color='purple', linewidth=2)
        axes[2, 0].set_title('年齡 vs 離開率')
        axes[2, 0].set_xlabel('年齡')
        axes[2, 0].set_ylabel('離開率')
        axes[2, 0].grid(True, alpha=0.3)
        
        # 8. 產品數量分布
        product_counts = self.df['NumOfProducts'].value_counts().sort_index()
        axes[2, 1].bar(product_counts.index, product_counts.values, color='orange')
        axes[2, 1].set_title('產品數量分布')
        axes[2, 1].set_xlabel('產品數量')
        axes[2, 1].set_ylabel('客戶數量')
        
        # 9. 相關性熱圖（僅數值欄位）
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        corr_matrix = self.df[numeric_cols].corr()
        sns.heatmap(corr_matrix[['Exited']].sort_values(by='Exited', ascending=False), 
                    annot=True, cmap='coolwarm', center=0, ax=axes[2, 2], 
                    vmin=-0.3, vmax=0.3, fmt='.2f')
        axes[2, 2].set_title('特徵與目標變數相關性')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 可視化圖表已儲存至: {save_path}\n")
        
        # 顯示統計摘要
        print("資料統計摘要:")
        print(self.df.describe())
        print(f"\n目標變數分布:")
        print(f"  - 未離開 (0): {target_counts[0]} ({target_counts[0]/len(self.df)*100:.2f}%)")
        print(f"  - 已離開 (1): {target_counts[1]} ({target_counts[1]/len(self.df)*100:.2f}%)")
        print()
        
    def remove_unnecessary_columns(self):
        """移除不必要的欄位"""
        print("=" * 60)
        print("步驟 3: 移除不必要的欄位")
        print("=" * 60)
        
        # 定義要移除的欄位
        columns_to_remove = ['RowNumber', 'CustomerId', 'Surname']
        
        print(f"移除欄位: {columns_to_remove}")
        self.df = self.df.drop(columns=columns_to_remove, errors='ignore')
        
        print(f"✓ 移除完成")
        print(f"  - 剩餘欄位: {self.df.columns.tolist()}\n")
        
        return self.df
    
    def encode_categorical_features(self):
        """處理類別型變數"""
        print("=" * 60)
        print("步驟 4: 處理類別型變數（編碼）")
        print("=" * 60)
        
        # 1. Geography - One-Hot Encoding（因為是名目變數，無順序關係）
        print("處理 Geography 欄位 (One-Hot Encoding):")
        geography_dummies = pd.get_dummies(self.df['Geography'], prefix='Geography', drop_first=True)
        print(f"  - 原始類別: {self.df['Geography'].unique()}")
        print(f"  - 編碼後欄位: {geography_dummies.columns.tolist()}")
        
        # 2. Gender - Label Encoding（二元變數）
        print("\n處理 Gender 欄位 (Label Encoding):")
        self.label_encoders['Gender'] = LabelEncoder()
        self.df['Gender'] = self.label_encoders['Gender'].fit_transform(self.df['Gender'])
        print(f"  - 編碼對應: Female=0, Male=1")
        
        # 移除原始 Geography 欄位，加入編碼後的欄位
        self.df = self.df.drop('Geography', axis=1)
        self.df = pd.concat([self.df, geography_dummies], axis=1)
        
        print(f"\n✓ 類別型變數處理完成")
        print(f"  - 當前欄位: {self.df.columns.tolist()}\n")
        
        return self.df
    
    def normalize_features(self):
        """特徵標準化/正規化"""
        print("=" * 60)
        print("步驟 5: 特徵標準化 (Standardization)")
        print("=" * 60)
        
        # 分離特徵和目標變數
        X = self.df.drop('Exited', axis=1)
        y = self.df['Exited']
        
        self.feature_names = X.columns.tolist()
        
        print(f"使用 StandardScaler 進行標準化")
        print(f"公式: z = (x - μ) / σ")
        print(f"  - μ: 平均值")
        print(f"  - σ: 標準差")
        print(f"\n標準化前的統計資訊:")
        print(X.describe().loc[['mean', 'std']].round(2))
        
        # 標準化特徵
        X_scaled = self.scaler.fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=self.feature_names)
        
        print(f"\n標準化後的統計資訊:")
        print(X_scaled_df.describe().loc[['mean', 'std']].round(2))
        
        # 重新組合資料
        self.df_processed = pd.concat([X_scaled_df, y.reset_index(drop=True)], axis=1)
        
        print(f"\n✓ 特徵標準化完成")
        print(f"  - 標準化後所有特徵的平均值 ≈ 0，標準差 ≈ 1\n")
        
        return self.df_processed
    
    def save_processed_data(self, output_path='train_processed.csv'):
        """儲存處理後的資料"""
        print("=" * 60)
        print("步驟 6: 儲存處理後的資料")
        print("=" * 60)
        
        self.df_processed.to_csv(output_path, index=False)
        
        print(f"✓ 處理後的資料已儲存至: {output_path}")
        print(f"  - 資料筆數: {len(self.df_processed)}")
        print(f"  - 特徵數量: {len(self.df_processed.columns) - 1}")
        print(f"  - 檔案大小: {pd.read_csv(output_path).memory_usage(deep=True).sum() / 1024:.2f} KB\n")
        
    def get_summary(self):
        """顯示處理摘要"""
        print("=" * 60)
        print("資料預處理完成摘要")
        print("=" * 60)
        print(f"✓ 原始資料: {len(self.df_features)} 筆, {len(self.df_features.columns)} 個欄位")
        print(f"✓ 處理後資料: {len(self.df_processed)} 筆, {len(self.df_processed.columns)} 個欄位")
        print(f"✓ 最終特徵列表:")
        for i, feature in enumerate(self.feature_names, 1):
            print(f"  {i:2d}. {feature}")
        print(f"\n✓ 資料已準備完成，可以開始訓練 SVM 模型！\n")


def main():
    """主程式"""
    print("\n" + "=" * 60)
    print("SVM 資料預處理程式")
    print("=" * 60 + "\n")
    
    # 初始化預處理器
    preprocessor = SVMDataPreprocessor()
    
    # 1. 載入資料
    preprocessor.load_data('train.csv', 'train_gt.csv')
    
    # 2. 資料可視化
    preprocessor.visualize_data('data_analysis.png')
    
    # 3. 移除不必要的欄位
    preprocessor.remove_unnecessary_columns()
    
    # 4. 處理類別型變數
    preprocessor.encode_categorical_features()
    
    # 5. 特徵標準化
    preprocessor.normalize_features()
    
    # 6. 儲存處理後的資料
    preprocessor.save_processed_data('train_processed.csv')
    
    # 7. 顯示摘要
    preprocessor.get_summary()
    
    print("=" * 60)
    print("程式執行完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

