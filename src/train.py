import pandas as pd
import numpy as np
import json
import joblib
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor

def run_training():
    df = pd.read_csv("data/cleaned_car_price_prediction_rapi.csv", skiprows=1)
    
    # --- DATA CLEANING (Menangani 3 kekotoran data nyata sebelum Split) ---
    # 1. Hapus duplikat implisit (tanpa menghitung ID)
    df = df.drop_duplicates(subset=df.columns.difference(['ID']))
    # 2. Hapus outlier Mileage palsu ekstrim (Bug batas atas integer sistem)
    df = df[df['Mileage'] < 10000000]
    # 3. Hapus data cacat (Engine volume 0 dan Harga tidak valid)
    df = df[df['Engine volume'] > 0]
    df = df[df['Price'] > 10]
    
    # Kolom ID wajib dibuang agar terhindar dari leakage data / overfitting menghafal urutan
    X = df.drop(columns=['ID', 'Price'])
    y = df['Price']
    
    # Aturan Wajib: Split dilakukan SEBELUM preprocessing apa pun
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    
    # Aturan Wajib: Seluruh preprocessing dibungkus utuh di dalam ColumnTransformer & Pipeline
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])
    
    # Membandingkan minimal TIGA algoritma dengan 5-fold Cross Validation
    models_to_compare = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1)
    }
    
    print("=== TAHAP 3: EVALUASI CROSS-VALIDATION (METRIK: MAE) ===")
    best_score = float('inf')
    best_model_name = ""
    cv_results = {}
    
    for name, model in models_to_compare.items():
        pipeline_cv = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
        scores = cross_val_score(pipeline_cv, X_train, y_train, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1)
        mae_scores = -scores
        mean_mae = np.mean(mae_scores)
        std_mae = np.std(mae_scores)
        cv_results[name] = {"mean_mae": float(mean_mae), "std_mae": float(std_mae)}
        print(f"{name} -> Rata-rata MAE: {mean_mae:.2f} (+/- {std_mae:.2f})")
        
        if mean_mae < best_score:
            best_score = mean_mae
            best_model_name = name
            
    print(f"\nModel Paling Unggul: {best_model_name}")
    
    # Train pipeline utuh dengan model terbaik terpilih
    final_model = models_to_compare[best_model_name]
    final_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', final_model)])
    final_pipeline.fit(X_train, y_train)
    
    # Simpan test set secara lokal agar dievaluasi eksklusif hanya sekali oleh evaluate.py
    os.makedirs("models", exist_ok=True)
    joblib.dump((X_test, y_test), "models/test_data.joblib")
    
    # Simpan Pipeline Utuh (Bukan model telanjang) ke dalam berkas berkstensi .joblib
    joblib.dump(final_pipeline, "models/model.joblib")
    
    # Simpan file metadata.json wajib
    metadata = {
        "best_model": best_model_name,
        "metrics_cv": cv_results,
        "features_used": {"num_cols": num_cols, "cat_cols": cat_cols}
    }
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    print("Pipeline utuh dan berkas metadata.json sukses disimpan di folder 'models/'")

if __name__ == "__main__":
    run_training()