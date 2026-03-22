
import matplotlib
matplotlib.use('Agg')  # Must be set before importing pyplot — prevents tkinter "main thread" crash
import matplotlib.pyplot as plt
import seaborn as sns
import os
import pandas as pd
from data_loader import DataLoader

def analyze_data(file_path=None, output_dir="data_analysis", show_plot=True, drop_cols=[], create_charts=True, target_col=None):
    # DataLoader sınıfını başlat
    loader = DataLoader(data_path=file_path)
    
    # Veriyi yükle
    # Kullanıcı "orjinal veri" dediği için, split edilmiş train_data'yı 'data' olarak kullanıyoruz
    # veya unseen ile birleştirebiliriz, ancak analiz genellikle eğitim seti üzerinde yapılır.
    # Burada 'train_data'yı ana veri olarak alıyoruz.
    train_data, unseen_data = loader.load_and_split(drop_cols=drop_cols)
    
    if train_data is None:
        print("Data not loaded!")
        return

    # Veriyi 'data' değişkenine ata
    data = train_data
    
    # Klasör kontrolü
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Graphs '{output_dir}' save directory...")
    
    # Görselleştirme stili
    sns.set_theme(style="whitegrid")

    if not create_charts:
        print("Grafik oluşturma atlandı (Kullanıcı seçimi).")
        return
    
    try:
        # 1. Pairplot (Değişkenler arası ilişkiler)
        # Sadece sayısal sütunlar ve target (varsa) için
        plt.figure(figsize=(10, 8))
        # Hue olarak 'Species' kullanılabilir (Iris veri seti varsayımıyla)
        hue_col = 'Species' if 'Species' in data.columns else None
        pair_plot = sns.pairplot(data, hue=hue_col)
        pair_plot.savefig(os.path.join(output_dir, 'pairplot.png'))
        plt.close('all')
        
        # 2. Korelasyon Matrisi (Hedef Odaklı)
        plt.figure(figsize=(6, 10)) # Dikey heatmap
        
        # Veriyi hazırla
        corr_data = data.copy()
        
        # Hedef kolonu encode et (Eğer numerik değilse)
        # Bu sadece geçici korelasyon grafiği içindir, ana veriyi bozmaz.
        if target_col and target_col in corr_data.columns:
            if not pd.api.types.is_numeric_dtype(corr_data[target_col]):
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                corr_data[target_col] = le.fit_transform(corr_data[target_col].astype(str))
        
        # Sadece numerik kolonları al
        numeric_data = corr_data.select_dtypes(include=['float64', 'int64', 'int32'])
        
        if not numeric_data.empty and target_col in numeric_data.columns:
            # Sadece Target ile olan korelasyonu hesapla (N x 1 Matris)
            corr_with_target = numeric_data.corr()[[target_col]].sort_values(by=target_col, ascending=False)
            
            # Kendisiyle olan korelasyonu (1.0) grafikten çıkarmak isteyebiliriz ama referans için kalsın.
            
            sns.heatmap(corr_with_target, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f")
            plt.title(f'{target_col} Hedef Değişkeni ile Korelasyon')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
            plt.close()
            
        else:
             # Fallback: Eski genel matris
             numeric_data = data.select_dtypes(include=['float64', 'int64'])
             if not numeric_data.empty:
                corr = numeric_data.corr()
                sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
                plt.title('Korelasyon Matrisi')
                plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
                plt.close()
            
        
        # 3. Dağılım Grafikleri (Histograms)
       
        for column in numeric_data.columns:
            plt.figure(figsize=(8, 6))
            sns.histplot(data[column], kde=True)
            plt.title(f'{column} distribution')
            plt.savefig(os.path.join(output_dir, f'{column}_distribution.png'))
            plt.close()
            
            
        # 4. Boxplots (Aykırı değer analizi)
        plt.figure(figsize=(12, 6))
        data_melted = pd.melt(data.select_dtypes(include=['float64', 'int64']))
        sns.boxplot(data=data_melted, x='variable', y='value')
        plt.title('Boxplot Analysis')
        plt.savefig(os.path.join(output_dir, 'boxplots.png'))
        plt.close()
        
        print("All graphs saved successfully.")
        
    except Exception as e:
        print(f"Error in graph creation: {str(e)}")

if __name__ == "__main__":
    analyze_data()