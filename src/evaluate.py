import joblib
import json
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def run_evaluation():
    # Memuat Pipeline Utuh dan Test Set tunggal
    pipeline = joblib.load("models/model.joblib")
    X_test, y_test = joblib.load("models/test_data.joblib")
    
    # Aturan Wajib: Test set disentuh hanya SEKALI di skrip evaluasi akhir ini
    y_pred = pipeline.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print("=== TAHAP 3: EVALUASI FINAL PADA TEST SET ===")
    print(f"Mean Absolute Error (MAE)       : {mae:.2f}")
    print(f"Root Mean Squared Error (RMSE)  : {rmse:.2f}")
    print(f"R-squared Score (R2)            : {r2:.4f}")
    
    # Analisis 5 Kesalahan Terburuk (Kriteria Nilai Sempurna Rubrik)
    errors = np.abs(y_test - y_pred)
    top_5_idx = np.argsort(errors)[-5:][::-1]
    
    print("\n--- ANALISIS 5 KESALAHAN PREDIKSI TERBURUK (LARGEST ERRORS) ---")
    for i, idx in enumerate(top_5_idx):
        actual = y_test.iloc[idx]
        predicted = y_pred[idx]
        diff = errors.iloc[idx]
        print(f"{i+1}. Indeks Data #{y_test.index[idx]} -> Nilai Aktual: {actual}, Hasil Prediksi: {predicted:.2f}, Selisih Error: {diff:.2f}")
        
    # Update dokumen metadata.json dengan metrics evaluasi akhir
    with open("models/metadata.json", "r") as f:
        meta = json.load(f)
        
    meta["final_test_metrics"] = {"mae": float(mae), "rmse": float(rmse), "r2": float(r2)}
    
    with open("models/metadata.json", "w") as f:
        json.dump(meta, f, indent=4)

if __name__ == "__main__":
    run_evaluation()