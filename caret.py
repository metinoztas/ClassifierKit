import matplotlib
matplotlib.use('Agg')  # Must be set before pycaret/pyplot — prevents tkinter "main thread" crash

from pycaret.classification import *
import pandas as pd
import os
from data_loader import DataLoader
import logging
import warnings 
import shutil # Added for shutil.move

# Filtering pyCaret log file
os.environ["PYCARET_CUSTOM_LOGGING_LEVEL"] = "CRITICAL"


class AutoMLSystem:
    def __init__(self, file_path=None, target_col=None, task_type='Classification', drop_cols=None):
        self.file_path = file_path
        self.target_col = target_col
        self.task_type = task_type
        self.drop_cols = drop_cols if drop_cols else []
        self.train_data = None   # Eğitim verisi
        self.unseen_data = None  # Ayrılan test verisi (Görünmeyen)
        self.best_model = None   # En iyi model
        self.results = {}        # Sonuçlar
        self.is_classification = (task_type == 'Classification')

    def run_data_process(self):
        loader = DataLoader(data_path=self.file_path)
        self.train_data, self.unseen_data = loader.load_and_split(drop_cols=self.drop_cols)

        if self.train_data is not None:
            # Target belirleme (eğer verilmediyse son sütunu al)
            if self.target_col is None:
                self.target_col = self.train_data.columns[-1]
            return True
            
        return False

    def compareModels(self):
        # Pycaret ile modelleri yarıştırıyoruz
        
        if self.train_data is None:
            print("Veri yüklenmedi!")
            return None
        
        try:
            # Dynamic Import (Fixed to Classification)
            from pycaret.classification import setup, compare_models, pull
            
            # PyCaret Setup
            print(f"PyCaret ({self.task_type}) Kurulumu yapılıyor... Hedef Kolon: '{self.target_col}'")
            print(f"İşlenen veri boyutu: {self.train_data.shape}")
            
            s = setup(data=self.train_data, 
                      target=self.target_col, 
                      session_id=123, 
                      verbose=False, # Log kirliliğini önlemek için kapalı
                      html=False,
                      data_split_stratify=False, # Fix for 'least populated class has only 1 member'
                      )
            
           
            
            # PyCaret ile modelleri yarıştırıyoruz
            if len(self.train_data) < 1000:                                                                                                                                                                                                                  
                self.best_model = compare_models(verbose=False, exclude=['catboost'])
            else:
                self.best_model = compare_models(verbose=False, exclude=['catboost'])
                       
            
            
            # Sonuçları al
            results_grid = pull()
            
            # Model İsim Haritası (Classification Only)
            model_names_map = {
                'lr': 'Logistic Regression',
                'knn': 'K Neighbors Classifier',
                'nb': 'Naive Bayes',
                'dt': 'Decision Tree Classifier',
                'svm': 'SVM - Linear Kernel',
                'rbfsvm': 'SVM - Radial Kernel',
                'gpc': 'Gaussian Process Classifier',
                'mlp': 'MLP Classifier',
                'ridge': 'Ridge Classifier',
                'rf': 'Random Forest Classifier',
                'qda': 'Quadratic Discriminant Analysis',
                'ada': 'Ada Boost Classifier',
                'gbc': 'Gradient Boosting Classifier',
                'lda': 'Linear Discriminant Analysis',
                'et': 'Extra Trees Classifier',
                'xgboost': 'Extreme Gradient Boosting',
                'lightgbm': 'Light Gradient Boosting Machine',
                'dummy': 'Dummy Classifier'
            }
            
            # Liderlik Tablosunu Hazırla (Leaderboard)
            leaderboard = []
            for index, row in results_grid.iterrows():
                model_id = index
                full_name = model_names_map.get(model_id, model_id)
                
                # Metrics rounded for display safely
                metrics = {}
                for k, v in row.to_dict().items():
                    # Normalize Training Time key
                    if k == 'TT (Sec)' or k == 'TT':
                        metrics['TT'] = round(float(v), 2)
                        continue

                    try:
                        metrics[k] = round(float(v), 4)
                    except (ValueError, TypeError):
                        metrics[k] = v
                
                # Ensure TT exists effectively (fallback)
                if 'TT' not in metrics and 'TT (Sec)' in metrics:
                     metrics['TT'] = metrics['TT (Sec)']
                
                leaderboard.append({
                    'id': model_id,
                    'name': full_name,
                    'metrics': metrics
                })

            # En iyi modelin bilgileri
            best_model_id = results_grid.index[0]
            best_model_full_name = model_names_map.get(best_model_id, best_model_id)
            best_model_metrics = results_grid.iloc[0].to_dict()

            self.results = {
                'best_model_name': best_model_full_name, # Full human readable name
                'best_model_id': best_model_id,    # Technical ID
                'metrics': best_model_metrics,
                'leaderboard': leaderboard,
                'task_type': self.task_type
            }

            
            return self.results
        except Exception as e:
            print(f"Model karşılaştırma hatası : {e}")
            import traceback
            traceback.print_exc()
            return None

    def saveBestModel(self, output_dir="models"):
        if self.best_model is None:
            return None
        
        try:
            if self.is_classification:
                from pycaret.classification import save_model
            else:
                from pycaret.regression import save_model

            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            model_path = os.path.join(output_dir, "best_caret_model")
            save_model(self.best_model, model_path)
            # return full path with .pkl extension
            return model_path + ".pkl"
        except Exception as e:
            print(f"Model save error : {e}")
            return None

    def evaluate_best_model_on_unseen(self):
        """ Evaluates the best model on the unseen (test) dataset """
        if self.best_model is None or self.unseen_data is None:
            print("Model veya validation verisi bulunamadı.")
            return None
            
        try:
            # test on unseen data
            # Dynamic import based on task
            # Dynamic import (Fixed to Classification)
            from pycaret.classification import predict_model
            from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
            is_classification = True

            
            # Predict
            predictions = predict_model(self.best_model, data=self.unseen_data)
            
            # Calculate metrics using sklearn manually for full control
            
            # PyCaret predictions usually have 'prediction_label' or 'Label' column
            # Target column is self.target_col
            
            y_true = predictions[self.target_col]
            y_pred = predictions['prediction_label']
            
            test_metrics = {}
            
            if is_classification:
                acc = accuracy_score(y_true, y_pred)
                f1 = f1_score(y_true, y_pred, average='weighted')
                kappa = cohen_kappa_score(y_true, y_pred)
                
                test_metrics = {
                    'Accuracy': round(acc, 4),
                    'F1': round(f1, 4),
                    'Kappa': round(kappa, 4)
                }
            else:
                r2 = r2_score(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                mse = mean_squared_error(y_true, y_pred)
                
                test_metrics = {
                    'R2': round(r2, 4),
                    'MAE': round(mae, 4),
                    'MSE': round(mse, 4)
                }
            
            self.results['test_metrics'] = test_metrics
            
            return test_metrics
            
        except Exception as e:
            print(f"Test (unseen) değerlendirmesi sırasında hata: {e}")
            # Try to print columns to help debugging
            if 'predictions' in locals():
                print(f"Columns in prediction: {predictions.columns.tolist()}")
            return None
            return None
            
    def extractFeatureImportance(self):
        """ Extracts feature importance values for UI display """
        if self.best_model is None:
            return None
            
        try:
            model = self.best_model
            
            # Unwrap Pipeline if necessary
            # Check if it has 'steps' attribute (sklearn Pipeline)
            if hasattr(model, 'steps'):
                # Get the final estimator
                model = model.steps[-1][1]
            
            # Check if model has feature_importances_ or coef_
            importances = None
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                # For linear models (take abs value for importance magnitude)
                # coef_ might be (n_classes, n_features) or (1, n_features)
                if hasattr(model.coef_, 'shape') and len(model.coef_.shape) > 1:
                     importances = abs(model.coef_[0]) # Take first class for binary/multiclass approximation
                else:
                     importances = abs(model.coef_)
            
            if importances is not None:
                # Get Feature Names
                try:
                    # PyCaret specific way to get feature names
                    if self.is_classification:
                        from pycaret.classification import get_config
                    else:
                        from pycaret.regression import get_config
                        
                    feature_names = get_config('X_train').columns.tolist()
                    
                    # Create DataFrame
                    fi_df = pd.DataFrame({'Feature': feature_names, 'Value': importances})
                    fi_df = fi_df.sort_values(by='Value', ascending=False).head(10) # Top 10
                    
                    # Normalize to %
                    total = fi_df['Value'].sum()
                    if total > 0:
                        fi_df['Percentage'] = (fi_df['Value'] / total) * 100
                    else:
                        fi_df['Percentage'] = 0
                        
                    # Convert to list of dicts
                    return fi_df.to_dict(orient='records')
                    
                except Exception as e:
                    print(f"Error getting feature names: {e}")
                    return None
            return None

        except Exception as e:
            print(f"Feature importance extraction error: {e}")
            return None

    def generateTargetDistributionPlot(self, output_dir="static/analysis_results"):
        """ Generates Actual vs Predicted Class Distribution Comparison """
        if self.best_model is None or self.unseen_data is None:
            return None
            
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Predict on Unseen
            if self.is_classification:
                from pycaret.classification import predict_model
            else:
                from pycaret.regression import predict_model
                
            predictions = predict_model(self.best_model, data=self.unseen_data)
            
            # Prepare Data
            y_true = predictions[self.target_col]
            y_pred = predictions['prediction_label']
            
            # Plotting
            plt.figure(figsize=(8, 6))
            sns.set_style("darkgrid")
            # Set dark background for the plot to match UI
            plt.style.use('dark_background')
            
            # For Classification: Compare Counts (as Bar or specialized Line/Area)
            # The user wants "Target Variable Distribution" - "Prediction vs Actual"
            # Since it's 'Classification', let's show the count of each class
            
            df_plot = pd.DataFrame({
                'Gerçek (Actual)': y_true,
                'Tahmin (Predicted)': y_pred
            })
            
            # Melt for Seaborn
            df_melted = df_plot.melt(var_name='Type', value_name='Class')
            
            # Plot
            sns.countplot(data=df_melted, x='Class', hue='Type', palette={'Gerçek (Actual)': '#3b82f6', 'Tahmin (Predicted)': '#637588'})
            
            plt.title('Hedef Değişken Dağılımı (Gerçek vs Tahmin)', color='white')
            plt.xlabel('Sınıf', color='gray')
            plt.ylabel('Adet', color='gray')
            plt.legend(title='')
            plt.tight_layout()
            
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
                
            save_path = os.path.join(output_dir, 'target_distribution.png')
            plt.savefig(save_path, transparent=True)
            plt.close()
            
            return 'analysis_results/target_distribution.png'

        except Exception as e:
            print(f"Target distribution plot error: {e}")
            import traceback
            traceback.print_exc()
            return None

    def extractFeatureImportance(self):
        """ Extracts feature importance values for UI display """
        if self.best_model is None:
            return None
            
        try:
            # Check if model has feature_importances_ or coef_
            importances = None
            if hasattr(self.best_model, 'feature_importances_'):
                importances = self.best_model.feature_importances_
            elif hasattr(self.best_model, 'coef_'):
                # For linear models (take abs value for importance magnitude)
                importances = abs(self.best_model.coef_[0])
            
            if importances is not None:
                # Get Feature Names
                try:
                    # PyCaret specific way to get feature names
                    if self.is_classification:
                        from pycaret.classification import get_config
                    else:
                        from pycaret.regression import get_config
                        
                    feature_names = get_config('X_train').columns.tolist()
                    
                    # Create DataFrame (Top 5 for UI)
                    fi_df = pd.DataFrame({'Feature': feature_names, 'Value': importances})
                    fi_df = fi_df.sort_values(by='Value', ascending=False).head(5) 
                    
                    # Normalize to %
                    total = fi_df['Value'].sum()
                    if total > 0:
                        fi_df['Percentage'] = (fi_df['Value'] / total) * 100
                    else:
                        fi_df['Percentage'] = 0
                        
                    # Convert to list of dicts
                    return fi_df.to_dict(orient='records')
                except Exception as e:
                    print(f"Error getting feature names: {e}")
                    return None
            return None
        except Exception as e:
            print(f"Feature importance extraction error: {e}")
            return None

    def generateTargetDistributionPlot(self, output_dir="static/analysis_results"):
        """ Generates Actual vs Predicted Class Distribution Comparison """
        if self.best_model is None or self.unseen_data is None:
            return None
            
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Predict on Unseen
            if self.is_classification:
                from pycaret.classification import predict_model
            else:
                from pycaret.regression import predict_model
                
            predictions = predict_model(self.best_model, data=self.unseen_data)
            
            # Prepare Data
            y_true = predictions[self.target_col]
            y_pred = predictions['prediction_label']
            
            # Plotting
            plt.figure(figsize=(7, 5))
            # Set dark background for the plot to match UI
            plt.style.use('dark_background')
            sns.set_context("notebook", font_scale=0.9)
            
            df_plot = pd.DataFrame({
                'Gerçek (Actual)': y_true,
                'Tahmin (Predicted)': y_pred
            })
            
            # Melt for Seaborn
            df_melted = df_plot.melt(var_name='Type', value_name='Class')
            
            # Plot
            ax = sns.countplot(data=df_melted, x='Class', hue='Type', palette={'Gerçek (Actual)': '#3b82f6', 'Tahmin (Predicted)': '#637588'}, alpha=0.9)
            
            # Remove borders
            sns.despine(left=True, bottom=True)
            
            plt.title('', color='white') 
            plt.xlabel('Sınıf', color='#9ca3af')
            plt.ylabel('Sayı', color='#9ca3af')
            plt.tick_params(colors='#9ca3af')
            plt.legend(title='', frameon=False, labelcolor='#9ca3af')
            plt.tight_layout()
            
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
                
            save_path = os.path.join(output_dir, 'target_distribution.png')
            plt.savefig(save_path, transparent=True, dpi=120)
            plt.close()
            
            return 'analysis_results/target_distribution.png'

        except Exception as e:
            print(f"Target distribution plot error: {e}")
            import traceback
            traceback.print_exc()
            return None

if __name__ == '__main__':
    # Test block
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'data', 'Iris.csv')
    
    automl = AutoMLSystem(file_path=data_path)
    if automl.run_data_process():      
        results = automl.compareModels()
        print(results)
        automl.saveBestModel("best_model")     