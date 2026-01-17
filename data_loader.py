# burda veri yükleme kısmı olucak
import pandas as pd
import os

class DataLoader:
    def __init__(self, data_path=None):
        # dataPath
        if data_path:
             self.dataPath = data_path
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            self.dataPath = os.path.join(base_dir, 'data', 'Iris.csv')
    
# data_loader.py dosyasına aktarıcaksın
    def load_and_split(self, drop_cols=[]):
        """
        Veriyi yükler, belirtilen sütunları atar ve %5'lik unseen data ayırır.
        """
        try:
            if not os.path.exists(self.dataPath):
                print(f"File path doesn't find {self.dataPath}")
                return None,None

            
            data = pd.read_csv(self.dataPath)
            
            
            # Dinamik Kolon Silme
            if drop_cols:
                # Veride mevcut olanları filtrele (Hata almamak için)
                cols_to_drop = [c for c in drop_cols if c in data.columns]
                if cols_to_drop:
                    data.drop(columns=cols_to_drop, inplace=True)
                    print(f"Deleted columns: {cols_to_drop}")

            # dataLeakge
            '''
                Verinin %5'ini rastgele seçip "Görünmeyen Veri" olarak ayir
                random_state=42 sayesinde her çaliştiğinda ayni satirlari seçer (sonuçlar değişmez)
                Unseen data en son modeli paketlemeden önce tekrar test etmek için kullanilir. (Data Leakage)
            '''
            unseen_data = data.sample(frac=0.10, random_state=42)
            train_data = data.drop(unseen_data.index)

           
            train_data.reset_index(inplace=True, drop=True)
            unseen_data.reset_index(inplace=True, drop=True)


            print(f"DataLoaded. Train data: {train_data.shape}, Unseen Data: {unseen_data.shape}")

            return train_data,unseen_data

        except Exception as e:
            print(f"Data upload error {str(e)}")
            return None,None
