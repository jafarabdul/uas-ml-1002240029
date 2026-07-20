import pandas as pd
import os

def run_load_data():
    filepath = "data/cleaned_car_price_prediction_rapi.csv"
    if not os.path.exists(filepath):
        print(f"Error: File {filepath} tidak ditemukan. Pastikan file berada di folder data/")
        return
    
    # Skiprows=1 digunakan karena baris pertama file berisi 'sep=,'
    df = pd.read_csv(filepath, skiprows=1)
    
    print("=== TAHAP 1: PEMUATAN DATA SUCCESS ===")
    print(f"Jumlah Baris : {df.shape[0]}")
    print(f"Jumlah Kolom : {df.shape[1]}")
    print("\nTipe Tiap Kolom:")
    print(df.dtypes)
    print("\nJumlah Nilai Hilang (Missing Values) Per Kolom:")
    print(df.isna().sum())
    return df

if __name__ == "__main__":
    run_load_data()