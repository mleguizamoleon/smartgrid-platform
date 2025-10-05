import os
import sys
import logging
import warnings
import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import requests
import datetime
import holidays
import time
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, classification_report
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import scipy.stats as stats
import mlflow
from pydataxm import ReadDB

# --- CONFIGURACIÓN INICIAL ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s', stream=sys.stdout)
warnings.filterwarnings('ignore')

# --- CLASE DE CONFIGURACIÓN CENTRALIZADA ---
class Config:
    """Centraliza las configuraciones del pipeline."""
    TARGET_VARIABLE_PREDICTION = 'DemandaSIN'
    TARGET_VARIABLE_FAULT = 'is_price_anomaly'
    PREDICTION_MODEL_NAME = 'SmartGrid_Demand_Forecast_XGB'
    FAULT_MODEL_NAME = 'SmartGrid_Price_Anomaly_Detector_GBC'
    SCALER_FAULT_NAME = 'SmartGrid_Price_Anomaly_Scaler'
    MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000')
    MLFLOW_S3_ENDPOINT_URL = os.getenv('MLFLOW_S3_ENDPOINT_URL', 'http://minio:9000')
    AWS_ACCESS_KEY_ID = os.getenv('AWS_ACCESS_KEY_ID', 'minioadmin')
    AWS_SECRET_ACCESS_KEY = os.getenv('AWS_SECRET_ACCESS_KEY', 'minioadmin')

# --- CLASES DE PROCESAMIENTO ---
class DataManager:
    """Gestiona la adquisición y fusión de datos de XM y clima."""
    def __init__(self, config):
        self.config = config
        logging.info("DataManager inicializado para datos de XM Colombia.")

    def get_clean_data(self):
        logging.info("Iniciando descarga de datos históricos de XM (Demanda y Precio)...")
        try:
            xm_client = ReadDB()
            end_date = datetime.date.today()
            start_date = end_date - datetime.timedelta(days=5*365) # 5 años de datos
            df_demand = xm_client.get_collections("DmanSIN", "Hora", start_date, end_date)
            df_demand.rename(columns={'Value': self.config.TARGET_VARIABLE_PREDICTION}, inplace=True)
            df_price = xm_client.get_collections("PrecioBolsaNacional", "Hora", start_date, end_date)
            df_price.rename(columns={'Value': 'PrecioBolsa'}, inplace=True)
            df_merged = df_demand.join(df_price, how='inner')
            df_merged.index.name = 'datetime'
            df_merged.dropna(inplace=True)
            
            for col in df_merged.columns:
                df_merged[col] = pd.to_numeric(df_merged[col], errors='coerce')
            df_merged.dropna(inplace=True)
            logging.info(f"✅ Datos de XM descargados y unidos: {df_merged.shape} registros horarios.")
            df_enriched = self._add_weather_data(df_merged)
            return df_enriched
        except Exception as e:
            logging.error(f"Error al descargar datos de XM: {e}", exc_info=True)
            return pd.DataFrame()

    def _add_weather_data(self, df: pd.DataFrame) -> pd.DataFrame:
        logging.info("Descargando y uniendo datos meteorológicos para Bogotá...")
        start_date_str = df.index.min().strftime('%Y-%m-%d')
        end_date_str = df.index.max().strftime('%Y-%m-%d')
        WEATHER_API_URL = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": 4.6097, "longitude": -74.0817, # Bogotá
            "start_date": start_date_str,
            "end_date": end_date_str,
            "hourly": "temperature_2m,relative_humidity_2m"
        }
        try:
            response = requests.get(WEATHER_API_URL, params=params, timeout=120)
            response.raise_for_status()
            data = response.json()['hourly']
            df_weather = pd.DataFrame(data)
            df_weather['time'] = pd.to_datetime(df_weather['time'])
            df_weather.set_index('time', inplace=True)
            df_weather.rename(columns={'temperature_2m': 'temperature', 'relative_humidity_2m': 'humidity'}, inplace=True)
            df_final = df.join(df_weather, how='inner')
            df_final.dropna(inplace=True)
            logging.info("✅ Datos de clima unidos exitosamente.")
            return df_final
        except Exception as e:
            logging.error(f"❌ Error al procesar datos meteorológicos: {e}. Se continuará sin ellos.")
            return df

class FeatureEngineer:
    """Crea un conjunto de características robustas para el modelado."""
    def __init__(self, target_variable):
        self.target_variable = target_variable
        logging.info("FeatureEngineer inicializado.")

    def transform(self, df):
        logging.info("Ejecutando ingeniería de características avanzada...")
        df_featured = df.copy()
        df_featured['hour'] = df_featured.index.hour
        df_featured['dayofweek'] = df_featured.index.dayofweek
        df_featured['quarter'] = df_featured.index.quarter
        df_featured['month'] = df_featured.index.month
        df_featured['year'] = df_featured.index.year
        df_featured['dayofyear'] = df_featured.index.dayofyear
        df_featured['is_weekend'] = (df_featured.index.dayofweek >= 5).astype(int)
        
        co_holidays = holidays.Colombia(years=np.arange(df_featured.index.year.min(), df_featured.index.year.max() + 1))
        df_featured['is_holiday'] = df_featured.index.to_series().apply(lambda x: x.date() in co_holidays).astype(int)
        
        for lag in [24, 48, 168]:
            df_featured[f'lag_{self.target_variable}_{lag}h'] = df_featured[self.target_variable].shift(lag)
            
        shifted_target = df_featured[self.target_variable].shift(24)
        df_featured[f'rolling_mean_{self.target_variable}_24h'] = shifted_target.rolling(window=24).mean()
        df_featured[f'rolling_std_{self.target_variable}_24h'] = shifted_target.rolling(window=24).std()
        df_featured.dropna(inplace=True)
        logging.info("✅ Ingeniería de características completada.")
        return df_featured

def create_sequences(X, y, time_steps=24):
    """Crea secuencias de datos para modelos LSTM."""
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        v = X.iloc[i:(i + time_steps)].values
        Xs.append(v)
        ys.append(y.iloc[i + time_steps])
    return np.array(Xs), np.array(ys)

# --- CLASE DE ENTRENAMIENTO MLOPS ---
class MLOpsTrainingPipeline:
    def __init__(self, config):
        self.config = config
        self.setup_mlflow()
        self.data_manager = DataManager(config)
        self.feature_engineer_pred = FeatureEngineer(config.TARGET_VARIABLE_PREDICTION)

    def setup_mlflow(self):
        os.environ['MLFLOW_S3_ENDPOINT_URL'] = self.config.MLFLOW_S3_ENDPOINT_URL
        os.environ['AWS_ACCESS_KEY_ID'] = self.config.AWS_ACCESS_KEY_ID
        os.environ['AWS_SECRET_ACCESS_KEY'] = self.config.AWS_SECRET_ACCESS_KEY
        mlflow.set_tracking_uri(self.config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment("SmartGrid_Training_Real_Data")
        logging.info(f"MLflow configurado para comunicarse con {self.config.MLFLOW_TRACKING_URI}")

    def run(self):
        logging.info("--- INICIANDO PIPELINE DE ENTRENAMIENTO MLOPS CON DATOS REALES ---")
        df_raw = self.data_manager.get_clean_data()
        if df_raw.empty:
            logging.error("No se pudieron obtener los datos. Abortando.")
            return
        
        self._run_prediction_flow(df_raw.copy())
        self._run_price_anomaly_flow(df_raw.copy())
        
        logging.info("--- PIPELINE DE ENTRENAMIENTO MLOPS COMPLETADO ---")
        logging.info("Visita http://localhost:5000 para ver los resultados en MLflow.")
        logging.info("Recuerda promover los mejores modelos a 'Production' en la UI de MLflow.")

    def _run_prediction_flow(self, df):
        with mlflow.start_run(run_name="Demand_Prediction_Models_Comparison") as run:
            logging.info("\n--- [Flujo 1]: Entrenamiento para Predicción de Demanda ---")
            df_featured = self.feature_engineer_pred.transform(df)
            
            split_date = df_featured.index.max() - pd.DateOffset(years=1)
            train_df = df_featured[df_featured.index <= split_date]
            test_df = df_featured[df_featured.index > split_date]
            
            features = [col for col in df_featured.columns if col != self.config.TARGET_VARIABLE_PREDICTION]
            
            X_train, y_train = train_df[features], train_df[self.config.TARGET_VARIABLE_PREDICTION]
            X_test, y_test = test_df[features], test_df[self.config.TARGET_VARIABLE_PREDICTION]
            
            # --- MODELO 1: XGBoost ---
            logging.info("\n--- Entrenando Modelo 1: XGBoost con Optimización ---")
            xgb_base = xgb.XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1, early_stopping_rounds=10)
            param_dist = {'n_estimators': stats.randint(500, 1500), 'learning_rate': stats.uniform(0.01, 0.08), 'max_depth': stats.randint(3, 8)}
            tuner = RandomizedSearchCV(xgb_base, param_dist, n_iter=5, cv=3, scoring='neg_mean_absolute_error', random_state=42, n_jobs=-1)
            tuner.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
            modelo_optimizado_xgb = tuner.best_estimator_
            y_pred_xgb = modelo_optimizado_xgb.predict(X_test)
            metrics_xgb = self._evaluate_regression("XGBoost", y_test, y_pred_xgb)
            mlflow.log_params(tuner.best_params_)
            mlflow.log_metrics({f"xgb_{k}": v for k, v in metrics_xgb.items()})
            mlflow.xgboost.log_model(
                xgb_model=modelo_optimizado_xgb,
                artifact_path="demand_forecast_model_xgb",
                registered_model_name=self.config.PREDICTION_MODEL_NAME
            )
            logging.info(f"✅ Modelo XGBoost registrado. R2: {metrics_xgb['r2']:.3f}")
            
            # --- MODELO 2: LightGBM ---
            logging.info("\n--- Entrenando Modelo 2: LightGBM como Benchmark ---")
            lgbm = lgb.LGBMRegressor(random_state=42, n_estimators=1000, learning_rate=0.05, n_jobs=-1)
            lgbm.fit(X_train, y_train, eval_set=[(X_test, y_test)], callbacks=[lgb.early_stopping(10, verbose=False)])
            y_pred_lgbm = lgbm.predict(X_test)
            metrics_lgbm = self._evaluate_regression("LightGBM", y_test, y_pred_lgbm)
            mlflow.log_metrics({f"lgbm_{k}": v for k, v in metrics_lgbm.items()})
            logging.info(f"✅ Modelo LightGBM evaluado. R2: {metrics_lgbm['r2']:.3f}")
            
            # --- MODELO 3: LSTM ---
            logging.info("\n--- Entrenando Modelo 3: Red Neuronal LSTM ---")
            feature_scaler = MinMaxScaler()
            target_scaler = MinMaxScaler()
            X_train_scaled = feature_scaler.fit_transform(X_train)
            y_train_scaled = target_scaler.fit_transform(y_train.values.reshape(-1, 1))
            X_test_scaled = feature_scaler.transform(X_test)
            
            TIME_STEPS = 24
            X_train_seq, y_train_seq = create_sequences(pd.DataFrame(X_train_scaled, index=X_train.index), pd.Series(y_train_scaled.flatten(), index=y_train.index), TIME_STEPS)
            X_test_seq, _ = create_sequences(pd.DataFrame(X_test_scaled, index=X_test.index), pd.Series(y_test.values, index=y_test.index), TIME_STEPS)
            
            if X_train_seq.shape[0] > 0 and X_test_seq.shape[0] > 0:
                lstm_model = Sequential([
                    LSTM(units=50, activation='relu', input_shape=(X_train_seq.shape[1], X_train_seq.shape[2]), return_sequences=True),
                    Dropout(0.2),
                    LSTM(units=50, activation='relu'),
                    Dropout(0.2),
                    Dense(units=1)
                ])
                lstm_model.compile(optimizer='adam', loss='mean_squared_error')
                early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
                lstm_model.fit(
                    X_train_seq, y_train_seq,
                    epochs=50, batch_size=32,
                    validation_split=0.1,
                    callbacks=[early_stopping], verbose=0
                )
                y_pred_scaled = lstm_model.predict(X_test_seq)
                y_pred_lstm = target_scaler.inverse_transform(y_pred_scaled).flatten()
                
                y_test_eval_lstm = y_test.iloc[TIME_STEPS:TIME_STEPS + len(y_pred_lstm)]
                
                metrics_lstm = self._evaluate_regression("LSTM", y_test_eval_lstm, y_pred_lstm)
                mlflow.log_metrics({f"lstm_{k}": v for k, v in metrics_lstm.items()})
                logging.info(f"✅ Modelo LSTM evaluado. R2: {metrics_lstm['r2']:.3f}")
            else:
                logging.warning("No se generaron suficientes secuencias para entrenar el modelo LSTM.")

    def _run_price_anomaly_flow(self, df):
        with mlflow.start_run(run_name="Price_Anomaly_Detection_GBC") as run:
            logging.info("\n--- [Flujo 2]: Detección de Anomalías de Precio (Supervisado) ---")
            df_featured = df.copy()
            
            df_featured['price_rolling_mean_30d'] = df_featured['PrecioBolsa'].rolling(window=24*30).mean()
            df_featured['price_rolling_std_30d'] = df_featured['PrecioBolsa'].rolling(window=24*30).std()
            df_featured[self.config.TARGET_VARIABLE_FAULT] = (df_featured['PrecioBolsa'] > (df_featured['price_rolling_mean_30d'] + 3 * df_featured['price_rolling_std_30d'])).astype(int)
            
            df_featured['hour'] = df_featured.index.hour
            df_featured['dayofweek'] = df_featured.index.dayofweek
            df_featured['is_weekend'] = (df_featured.index.dayofweek >= 5).astype(int)
            co_holidays = holidays.Colombia(years=np.arange(df_featured.index.year.min(), df_featured.index.year.max() + 1))
            df_featured['is_holiday'] = df_featured.index.to_series().apply(lambda x: x.date() in co_holidays).astype(int)
            df_featured['lag_DemandaSIN_24h'] = df_featured['DemandaSIN'].shift(24)
            df_featured.dropna(inplace=True)
            
            if df_featured[self.config.TARGET_VARIABLE_FAULT].sum() < 20:
                logging.warning("Pocas anomalías de precio detectadas. El modelo de clasificación puede no ser robusto.")
                return
            
            features = ['DemandaSIN', 'PrecioBolsa', 'hour', 'dayofweek', 'is_weekend', 'is_holiday', 'lag_DemandaSIN_24h']
            if 'temperature' in df_featured.columns and 'humidity' in df_featured.columns:
                features.extend(['temperature', 'humidity'])
                logging.info("Utilizando características de clima para el modelo de anomalías.")
            else:
                logging.warning("No se encontraron datos de clima. El modelo de anomalías se entrenará sin ellos.")
            
            X = df_featured[features]
            y = df_featured[self.config.TARGET_VARIABLE_FAULT]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            smote = SMOTE(random_state=42)
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
            
            gbc_model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42)
            gbc_model.fit(X_train_resampled, y_train_resampled)
            y_pred = gbc_model.predict(X_test_scaled)
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            logging.info("\n--- Reporte de Clasificación (Detección de Anomalías de Precio) ---")
            print(classification_report(y_test, y_pred, zero_division=0))
            
            mlflow.log_metric("accuracy", report['accuracy'])
            if '1' in report:
                mlflow.log_metric("f1_score_anomaly", report['1']['f1-score'])
                mlflow.log_metric("precision_anomaly", report['1']['precision'])
                mlflow.log_metric("recall_anomaly", report['1']['recall'])
            
            mlflow.sklearn.log_model(
                sk_model=gbc_model,
                artifact_path="price_anomaly_model",
                registered_model_name=self.config.FAULT_MODEL_NAME
            )
            mlflow.sklearn.log_model(
                sk_model=scaler,
                artifact_path="price_anomaly_scaler",
                registered_model_name=self.config.SCALER_FAULT_NAME
            )
            logging.info("✅ Modelo de anomalías de precio y scaler registrados en MLflow.")

    def _evaluate_regression(self, model_name, y_true, y_pred):
        metrics = {
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2': r2_score(y_true, y_pred)
        }
        logging.info(f"--- Métricas ({model_name}) ---\n" + "".join([f"  {k}: {v:.4f}\n" for k, v in metrics.items()]))
        return metrics

# --- PUNTO DE ENTRADA ---
if __name__ == "__main__":
    config = Config()
    pipeline = MLOpsTrainingPipeline(config)
    pipeline.run()
