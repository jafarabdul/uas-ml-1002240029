import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_eda():
    df = pd.read_csv("data/cleaned_car_price_prediction_rapi.csv", skiprows=1)
    os.makedirs("reports", exist_ok=True)
    
    # Grafik 1: Sebaran Target (Histogram Harga dengan Filter batas atas untuk visualisasi)
    plt.figure(figsize=(8, 5))
    sns.histplot(df[df['Price'] < 100000]['Price'], bins=50, kde=True, color='blue')
    plt.title("Distribusi Harga Mobil (Price < 100,000)")
    plt.xlabel("Harga (Price)")
    plt.ylabel("Frekuensi")
    plt.tight_layout()
    plt.savefig("reports/target_distribution.png")
    plt.close()
    
    # Grafik 2: Bar Jumlah Nilai Hilang Per Kolom
    plt.figure(figsize=(10, 5))
    missing_data = df.isna().sum()
    sns.barplot(x=missing_data.index, y=missing_data.values, color='red')
    plt.title("Jumlah Nilai Hilang Per Kolom")
    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Jumlah Missing Values")
    plt.tight_layout()
    plt.savefig("reports/missing_values.png")
    plt.close()
    
    # Grafik 3: Tren Non-Linear Hubungan Tahun Produksi vs Harga Mobil
    plt.figure(figsize=(8, 5))
    df_filtered = df[(df['Prod. year'] > 1990) & (df['Price'] < 100000)]
    sns.scatterplot(data=df_filtered, x='Prod. year', y='Price', alpha=0.3, color='green')
    plt.title("Hubungan Tahun Produksi vs Harga Mobil")
    plt.xlabel("Tahun Produksi")
    plt.ylabel("Harga")
    plt.tight_layout()
    plt.savefig("reports/year_vs_price.png")
    plt.close()
    
    # Grafik 4: Boxplot Tipe Gear Box vs Harga
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df[df['Price'] < 100000], x='Gear box type', y='Price', palette='Set2')
    plt.title("Distribusi Harga Berdasarkan Tipe Gear Box")
    plt.xlabel("Tipe Gear Box")
    plt.ylabel("Harga")
    plt.tight_layout()
    plt.savefig("reports/gearbox_vs_price.png")
    plt.close()
    
    print("=== TAHAP 2: EDA BERHASIL ===")
    print("4 Grafik PNG analisis wajib berhasil disimpan ke dalam folder 'reports/'")

if __name__ == "__main__":
    run_eda()