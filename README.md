# AI-Based Air Quality Prediction

## 📌 Overview

This project is an AI-based urban air quality prediction system that uses a Long Short-Term Memory (LSTM) deep learning model to forecast future PM2.5 levels. The system integrates real-time weather data from the OpenWeather API and displays air quality information through an interactive Streamlit dashboard.

---

## 🚀 Features

- Predicts future PM2.5 concentration using LSTM
- Real-time weather data using OpenWeather API
- Displays Air Quality Index (AQI)
- Provides health recommendations based on AQI
- Interactive Streamlit dashboard
- Time-series forecasting using historical air quality data

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- OpenWeather API
- Joblib

---

## 📊 Dataset

- Dataset: PRSA Beijing Air Quality Dataset
- Time Period: March 2013 – February 2017
- Data Type: Hourly Air Quality and Weather Data
- Monitoring Stations: 12
- Target Variable: PM2.5

---

## 📥 Input Features

- PM2.5
- PM10
- SO₂
- NO₂
- CO
- O₃
- Temperature
- Pressure
- Humidity
- Rainfall
- Wind Speed

---

## 🤖 Model

- Long Short-Term Memory (LSTM)
- Deep Learning Model
- Time-Series Forecasting

---

## 📈 Model Performance

- R² Score: 95.78%
- RMSE: 0.019
- MAE: 0.0107

---

## 📂 Project Structure

```
AI-Based-Air-Quality-Prediction/
│
├── app.py
├── air_quality_lstm.keras
├── scaler.pkl
├── requirements.txt
├── README.md
```

---

## ▶️ How to Run

1. Clone the repository

```bash
git clone https://github.com/sailakshmiim21/AI-Based-Air-Quality-Prediction.git
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the application

```bash
streamlit run app.py
```

---

## 🔮 Future Scope

- Use recent Indian air quality datasets
- Add more AI models for comparison
- Integrate IoT air quality sensors
- Develop a mobile application
- Improve prediction accuracy using hybrid models

---

## 👩‍💻 Author

**Sai Lakshmi**

MCA Student

NMAM Institute of Technology, Nitte

---

## 📜 License

This project is developed for academic and educational purposes.
