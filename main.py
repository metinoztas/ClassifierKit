
import matplotlib
matplotlib.use('Agg')  # MUST be first — prevents "RuntimeError: main thread is not in main loop"

from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify, send_from_directory
import os
import shutil
import threading
import time
from data_analysis import analyze_data
from caret import AutoMLSystem
import data_loader as dl
from dotenv import load_dotenv


# .env dosyasını oku
load_dotenv()


app = Flask(__name__)
# Şifreyi .env dosyasından alır, bulamazsa 'dev_key' kullanır
app.secret_key = os.environ.get('SECRET_KEY', 'dev_key_for_local')

@app.route('/favicon.ico')
def favicon():
    return send_from_directory(os.path.join(app.root_path, 'static'),
                               'favicon.ico', mimetype='image/vnd.microsoft.icon')

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
STATIC_ANALYSIS_FOLDER = os.path.join(BASE_DIR, 'static', 'analysis_results')
MODELS_FOLDER = os.path.join(BASE_DIR, 'models')

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MODELS_FOLDER'] = MODELS_FOLDER

# Ensure directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_ANALYSIS_FOLDER, exist_ok=True)
os.makedirs(MODELS_FOLDER, exist_ok=True)

# Global State
current_file_path = None
analysis_status = "idle" # idle, running, completed, error
logs = []
automl_results = {}
best_model_path = None

def add_log(message):
    global logs
    timestamp = time.strftime("%H:%M:%S")
    log_entry = f"[{timestamp}] {message}"
    logs.append(log_entry)
    # Print removed to avoid recursion with CaptureStdOut
    # Console output is handled by CaptureStdOut.write

import sys
from io import StringIO

class CaptureStdOut:
    def __init__(self, log_func):
        self.log_func = log_func
        self.original_stdout = sys.stdout
        self.buffer = ""

    def __enter__(self):
        sys.stdout = self
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # Flush remaining buffer
        if self.buffer.strip():
            self.log_func(self.buffer.strip())
            # Also write to original stdout
            self.original_stdout.write(self.buffer + '\n')
            
        sys.stdout = self.original_stdout
        
    def write(self, data):
        # Write to original stdout immediately for debugging
        self.original_stdout.write(data)
        
        # Ignore carriage returns for web logs
        if '\r' in data:
            return
            
        self.buffer += data
        
        if '\n' in self.buffer:
            lines = self.buffer.split('\n')
            # Process complete lines
            for line in lines[:-1]:
                clean_line = line.strip()
                if clean_line:
                    self.log_func(clean_line)
            
            self.buffer = lines[-1]
            
    def flush(self):
        self.original_stdout.flush()

import pandas as pd # Ensure pandas is imported

def run_analysis_task(file_path, target_col, task_type, drop_cols=[], create_charts=True):
    global analysis_status, automl_results, best_model_path
    
    analysis_status = "running"
    
    # Wrap execution with CaptureStdOut
    with CaptureStdOut(add_log):
        # Veri boyutunu kontrol et
        try:
            # Hızlı okuma (tüm veriyi okumadan önce sadece satır sayısını öğrenmek zor, mecbur okuyoruz veya metadataya bakıyoruz)
            # Ancak process içinde zaten okuyacağız. Burada hızlı check yapalım.
            df_check = pd.read_csv(file_path)
            rows = len(df_check)
            
            if rows < 10:
                add_log(f"Hata: Veri yetersiz ({rows} satır). En az 10 satır gerekli.")
                analysis_status = "error"
                return # Fonksiyonu burada durdur ve çık (Aşağıdaki kodlar çalışmaz)

            if rows > 200:
                add_log(f"Uyarı: Veri boyutu büyük ({rows} satır). İşlem zaman alabilir.")
                # Uyarı durumunda durmuyoruz, devam ediyoruz.
                
        except Exception as e:
            add_log(f"Dosya okuma hatası: {e}")
            analysis_status = "error"
            return
           

        add_log(f"İşlem Başlatıldı. Hedef: '{target_col}', Tür: '{task_type}'")

        if drop_cols:
            add_log(f"Silinecek Kolonlar: {drop_cols}")
        
        try:
            # 1. Step: Data Analysis (Graphics)
            if create_charts:
                add_log("Veri Analizi ve Grafikler hazırlanıyor...")
                analyze_data(file_path=file_path, output_dir=STATIC_ANALYSIS_FOLDER, show_plot=False, drop_cols=drop_cols, create_charts=True, target_col=target_col)
                add_log("Grafikler oluşturuldu.")
            else:
                 add_log("Grafik oluşturma kullanıcı tarafından atlandı.")
            
            # 2. Step: AutoML (Caret)
            add_log(f"AutoML sistemi ({task_type}) başlatılıyor...")
            
            # Initialize with user selections
            automl = AutoMLSystem(file_path=file_path, target_col=target_col, task_type=task_type, drop_cols=drop_cols)
            
            if automl.run_data_process():
                add_log("Veri yüklendi ve işlendi.")
                
                results = automl.compareModels()
                
                if results:
                    automl_results = results
                    
                    # Save Model
                    saved_path = automl.saveBestModel(output_dir=MODELS_FOLDER)
                    if saved_path:
                        best_model_path = saved_path
                        add_log("En iyi model dosyası kaydedildi.")
                    
                    # Evaluate on Unseen Data 
                    automl.evaluate_best_model_on_unseen()
                    
                    # New: Extract Feature Importance Raw Data
                    fi_data = automl.extractFeatureImportance()
                    if fi_data:
                        automl_results['feature_importance'] = fi_data
                        automl_results['has_feature_importance'] = True
                    else:
                        automl_results['has_feature_importance'] = False

                    # New: Target Distribution Plot
                    dist_plot = automl.generateTargetDistributionPlot(output_dir=STATIC_ANALYSIS_FOLDER)
                    if dist_plot:
                        automl_results['target_distribution_plot'] = dist_plot

                    analysis_status = "completed"
                    add_log("Tüm işlemler başarıyla tamamlandı.")
                else:
                     add_log("Hata: Model karşılaştırma işlemi başarısız veya veri yetersiz.")
                     analysis_status = "error"
            else:
                 add_log("Hata: Veri yükleme başarısız.")
                 analysis_status = "error"

        except Exception as e:
            add_log(f"KRİTİK HATA: {str(e)}")
            import traceback
            traceback.print_exc()
            analysis_status = "error"

@app.route('/')
def index():
    global current_file_path, analysis_status, logs, automl_results
    filename = os.path.basename(current_file_path) if current_file_path else None
    
    columns = []
    if current_file_path and os.path.exists(current_file_path):
        try:
            # Quick read to get columns
            df_preview = pd.read_csv(current_file_path, nrows=0) # Only read header
            columns = df_preview.columns.tolist()
        except Exception:
            # Fallback for excel/json if needed, or simple error pass
            pass

    is_done = (analysis_status == "completed")
    
    return render_template('index.html', 
                         filename=filename, 
                         columns=columns, # Pass columns to frontend
                         analysis_done=is_done, 
                         logs=logs,
                         results=automl_results)

@app.route('/visualizations')
def visualizations():
    # Helper to check if file exists
    charts = []
    if os.path.exists(os.path.join(STATIC_ANALYSIS_FOLDER, 'correlation_heatmap.png')):
        charts.append({'title': 'Korelasyon Matrisi', 'file': 'analysis_results/correlation_heatmap.png'})
    if os.path.exists(os.path.join(STATIC_ANALYSIS_FOLDER, 'pairplot.png')):
        charts.append({'title': 'Pairplot Dağılımı', 'file': 'analysis_results/pairplot.png'})
    if os.path.exists(os.path.join(STATIC_ANALYSIS_FOLDER, 'boxplots.png')):
        charts.append({'title': 'Aykırı Değer Analizi (Boxplots)', 'file': 'analysis_results/boxplots.png'})
        
    return render_template('visualizations.html', charts=charts)

@app.route('/upload', methods=['POST'])
def upload_file():
    global current_file_path, analysis_status, logs, automl_results, best_model_path
    
    if 'file' not in request.files:
        flash('Dosya bulunamadı.')
        return redirect(request.url)
    
    file = request.files['file']
    
    if file.filename == '':
        flash('Dosya seçilmedi.')
        return redirect(request.url)
    
    if file:
        filename = file.filename
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        current_file_path = file_path
        # Reset State
        analysis_status = "idle" 
        logs = [] 
        automl_results = {}
        best_model_path = None
        
        # Clear previous analysis results (Charts)
        if os.path.exists(STATIC_ANALYSIS_FOLDER):
            for f in os.listdir(STATIC_ANALYSIS_FOLDER):
                if f.endswith('.png'):
                    try:
                        os.remove(os.path.join(STATIC_ANALYSIS_FOLDER, f))
                    except Exception as e:
                        print(f"Error deleting old chart {f}: {e}")

        add_log(f"Dosya sisteme yüklendi: {filename}")
        
        return redirect(url_for('index'))

@app.route('/start_analysis', methods=['POST'])
def start_analysis():
    global current_file_path, analysis_status, logs
    
    if not current_file_path:
        return jsonify({'error': 'Dosya yüklenmedi'}), 400
    
    if analysis_status == "running":
         return jsonify({'message': 'Analiz zaten devam ediyor.'}), 200
    
    # Get parameters from request
    data = request.get_json()
    target_col = data.get('target_col')
    drop_cols = data.get('drop_cols', []) # List of columns to drop
    task_type = 'Classification' # Force Classification regardless of input
    # task_type = data.get('task_type', 'Classification')
    
    create_charts = data.get('create_charts', False)

    if not target_col:
        return jsonify({'error': 'Hedef kolon seçilmedi.'}), 400

    # Start Thread
    logs = [] # Clear logs on new run
    thread = threading.Thread(target=run_analysis_task, args=(current_file_path, target_col, task_type, drop_cols, create_charts))
    thread.start()
    
    return jsonify({'status': 'started'})

@app.route('/get_logs')
def get_logs():
    return jsonify({'logs': logs, 'status': analysis_status})

@app.route('/download_model')
def download_model():
    global best_model_path
    if best_model_path and os.path.exists(best_model_path):
        return send_file(best_model_path, as_attachment=True)
    else:
        return "Model dosyası bulunamadı.", 404

if __name__ == '__main__':
    app.run(debug=True, port=5000)
