import os
import logging
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

model_pipeline = None

# Memuat model secara aman menggunakan fungsi lifespan FastAPI
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_pipeline
    model_path = "models/model.joblib"
    if os.path.exists(model_path):
        model_pipeline = joblib.load(model_path)
        logger.info("Model Machine Learning Berhasil Dimuat dari Lifespan!")
    else:
        logger.warning("File model.joblib tidak ditemukan!")
    yield
    logger.info("Mematikan Layanan API.")

app = FastAPI(title="Layanan Estimasi Harga Mobil - ITTS", version="1.0.0", lifespan=lifespan)

# Pydantic Input Schema untuk validasi tipe data, range rentang nilai, dan enum teks
class CarInput(BaseModel):
    Manufacturer: str = Field(..., examples=["ACURA"])
    Model: str = Field(..., examples=["MDX"])
    Prod_year: int = Field(..., alias="Prod. year", ge=1900, le=2026, examples=[2011])
    Category: str = Field(..., examples=["Jeep"])
    Engine_volume: float = Field(..., alias="Engine volume", ge=0.1, le=10.0, examples=[3.7])
    Cylinders: float = Field(..., ge=1.0, le=16.0, examples=[6.0])
    Fuel_type: str = Field(..., alias="Fuel type", examples=["Petrol"])
    Gear_box_type: str = Field(..., alias="Gear box type", examples=["Automatic"])
    Drive_wheels: str = Field(..., alias="Drive wheels", examples=["4x4"])
    Doors: str = Field(..., examples=["4-5"])
    Leather_interior: str = Field(..., alias="Leather interior", examples=["Yes"])
    Wheel: str = Field(..., examples=["Left wheel"])
    Color: str = Field(..., examples=["Brown"])
    Airbags: int = Field(..., ge=0, le=16, examples=[12])
    Mileage: int = Field(..., ge=0, le=10000000, examples=[181970])
    Levy: int = Field(..., ge=0, examples=[1234])

    @field_validator('Leather_interior')
    @classmethod
    def check_leather_value(cls, v: str) -> str:
        if v not in ['Yes', 'No']:
            raise ValueError("Kolom Leather interior harus bernilai 'Yes' atau 'No'")
        return v

    class Config:
        populate_by_name = True

@app.get("/")
def read_root():
    return {
        "service": "Car Price Prediction API End-to-End",
        "institution": "Institut Teknologi Tangerang Selatan",
        "status": "Running"
    }

@app.get("/health")
def health_check():
    if model_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, 
            detail="Server aktif, tetapi berkas model ML tidak siap di memori."
        )
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict-harga")
def predict_harga(payload: CarInput):
    if model_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model Machine Learning belum termuat."
        )
    try:
        # Konstruksi Dictionary dengan mencocokkan Nama Kolom Asli Dataset untuk Pipeline
        input_data = {
            "Manufacturer": payload.Manufacturer,
            "Model": payload.Model,
            "Prod. year": payload.Prod_year,
            "Category": payload.Category,
            "Engine volume": payload.Engine_volume,
            "Cylinders": payload.Cylinders,
            "Fuel type": payload.Fuel_type,
            "Gear box type": payload.Gear_box_type,
            "Drive wheels": payload.Drive_wheels,
            "Doors": payload.Doors,
            "Leather interior": payload.Leather_interior,
            "Wheel": payload.Wheel,
            "Color": payload.Color,
            "Airbags": payload.Airbags,
            "Mileage": payload.Mileage,
            "Levy": payload.Levy
        }
        
        df_features = pd.DataFrame([input_data])
        predicted_val = model_pipeline.predict(df_features)[0]
        
        # Logging hasil prediksi ke console server secara otomatis
        logger.info(f"API PREDICTION SUCCESS - Mobil: {payload.Manufacturer} ({payload.Prod_year}) -> Prediksi Harga: {predicted_val:.2f}")
        
        return {
            "status": "success",
            "predicted_price": float(round(predicted_val, 2)),
            "currency": "USD / Satuan Dataset Asli"
        }
    except Exception as error:
        logger.error(f"Gagal melakukan estimasi prediksi: {str(error)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal Server Error: {str(error)}"
        )