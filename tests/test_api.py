import pytest
from fastapi.testclient import TestClient
from app.main import app

# Menggunakan fungsi fixture dengan perintah 'with' agar proses lifespan (loading model) dipicu aktif saat pengujian
@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c

BASE_VALID_CAR = {
    "Manufacturer": "ACURA",
    "Model": "MDX",
    "Prod. year": 2015,
    "Category": "Jeep",
    "Engine volume": 3.5,
    "Cylinders": 6.0,
    "Fuel type": "Petrol",
    "Gear box type": "Automatic",
    "Drive wheels": "4x4",
    "Doors": "4-5",
    "Leather interior": "Yes",
    "Wheel": "Left wheel",
    "Color": "Black",
    "Airbags": 10,
    "Mileage": 60000,
    "Levy": 1000
}

# --- 4 AUTOMATED MECHANICAL TESTS ---

def test_endpoint_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True

def test_prediction_with_valid_input(client):
    response = client.post("/predict-harga", json=BASE_VALID_CAR)
    assert response.status_code == 200
    res_json = response.json()
    assert res_json["status"] == "success"
    assert "predicted_price" in res_json

def test_prediction_missing_required_field(client):
    invalid_car = BASE_VALID_CAR.copy()
    del invalid_car["Manufacturer"]
    response = client.post("/predict-harga", json=invalid_car)
    assert response.status_code == 422

def test_prediction_invalid_enum_constraint(client):
    invalid_car = BASE_VALID_CAR.copy()
    invalid_car["Leather interior"] = "Mungkin"
    response = client.post("/predict-harga", json=invalid_car)
    assert response.status_code == 422

# --- 2 AUTOMATED BEHAVIORAL TESTS ---

def test_behavioral_older_car_should_be_cheaper(client):
    car_young = BASE_VALID_CAR.copy()
    car_young["Prod. year"] = 2019
    
    car_old = BASE_VALID_CAR.copy()
    car_old["Prod. year"] = 2008
    
    price_young = client.post("/predict-harga", json=car_young).json()["predicted_price"]
    price_old = client.post("/predict-harga", json=car_old).json()["predicted_price"]
    
    assert price_old < price_young

def test_behavioral_higher_mileage_should_be_cheaper(client):
    car_low_mileage = BASE_VALID_CAR.copy()
    car_low_mileage["Mileage"] = 15000
    
    car_high_mileage = BASE_VALID_CAR.copy()
    car_high_mileage["Mileage"] = 250000
    
    price_low = client.post("/predict-harga", json=car_low_mileage).json()["predicted_price"]
    price_high = client.post("/predict-harga", json=car_high_mileage).json()["predicted_price"]
    
    assert price_high < price_low