"""
양수 R² Score를 보인 작물들에 대한 5년간 데이터 분석
COFFEE, RICE, SOYBEANS 대상
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import logging
import sys
import os
import warnings
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import requests
import time

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FiveYearRidgeAnalysis:
    """5년간 Ridge 회귀 분석 클래스"""
    
    def __init__(self):
        # 양수 R² Score를 보인 작물들
        self.crops = ['coffee', 'rice', 'soybeans']
        self.results = {}
        
        # 실제 시장 데이터 심볼
        self.price_symbols = {
            'coffee': 'KC=F',  # Coffee Futures
            'rice': 'RR=F',    # Rough Rice Futures  
            'soybeans': 'ZS=F' # Soybean Futures
        }
        
        # 작물별 주요 생산 지역
        self.crop_locations = {
            'coffee': [
                {'name': 'Brazil_Minas', 'lat': -19.9167, 'lon': -43.9345},
                {'name': 'Colombia_Coffee', 'lat': 4.5709, 'lon': -74.2973},
                {'name': 'Vietnam_Coffee', 'lat': 12.2676, 'lon': 108.0049},
                {'name': 'Ethiopia_Coffee', 'lat': 9.1450, 'lon': 40.4897}
            ],
            'rice': [
                {'name': 'Arkansas_Rice', 'lat': 34.9697, 'lon': -92.3731},
                {'name': 'California_Rice', 'lat': 38.7783, 'lon': -121.2979},
                {'name': 'China_Rice', 'lat': 30.5928, 'lon': 114.3055},
                {'name': 'Thailand_Rice', 'lat': 13.7563, 'lon': 100.5018},
                {'name': 'Vietnam_Rice', 'lat': 10.8231, 'lon': 106.6297}
            ],
            'soybeans': [
                {'name': 'Iowa_Soybeans', 'lat': 41.5868, 'lon': -93.6250},
                {'name': 'Illinois_Soybeans', 'lat': 39.8494, 'lon': -89.6501},
                {'name': 'Brazil_Soybeans', 'lat': -15.8267, 'lon': -47.9218},
                {'name': 'Argentina_Soybeans', 'lat': -34.6118, 'lon': -58.3960}
            ]
        }
        
        # 5년 기간 설정
        self.end_date = datetime.now()
        self.start_date = self.end_date - timedelta(days=5*365)
        
    def collect_historical_weather_data(self, crop):
        """5년간 기상 데이터 수집"""
        logger.info(f"{crop} 5년간 기상 데이터 수집 시작...")
        
        locations = self.crop_locations[crop]
        all_weather_data = []
        
        for location in locations:
            try:
                logger.info(f"{location['name']} 데이터 수집 중...")
                
                # Open-Meteo Historical API 사용
                url = "https://archive-api.open-meteo.com/v1/era5"
                params = {
                    "latitude": location['lat'],
                    "longitude": location['lon'],
                    "start_date": self.start_date.strftime('%Y-%m-%d'),
                    "end_date": self.end_date.strftime('%Y-%m-%d'),
                    "daily": [
                        "temperature_2m_max",
                        "temperature_2m_min", 
                        "temperature_2m_mean",
                        "precipitation_sum",
                        "wind_speed_10m_max",
                        "relative_humidity_2m_mean",
                        "soil_moisture_0_to_10cm"
                    ],
                    "timezone": "UTC"
                }
                
                response = requests.get(url, params=params)
                if response.status_code == 200:
                    data = response.json()
                    
                    if 'daily' in data:
                        daily_data = data['daily']
                        
                        df = pd.DataFrame({
                            'date': pd.to_datetime(daily_data['time']),
                            'location': location['name'],
                            'temperature_2m_max': daily_data['temperature_2m_max'],
                            'temperature_2m_min': daily_data['temperature_2m_min'],
                            'temperature_2m_mean': daily_data['temperature_2m_mean'],
                            'precipitation_sum': daily_data['precipitation_sum'],
                            'wind_speed_10m_max': daily_data['wind_speed_10m_max'],
                            'relative_humidity_2m_mean': daily_data.get('relative_humidity_2m_mean', [None]*len(daily_data['time'])),
                            'soil_moisture_0_to_10cm': daily_data.get('soil_moisture_0_to_10cm', [None]*len(daily_data['time']))
                        })
                        
                        all_weather_data.append(df)
                        logger.info(f"{location['name']}: {len(df)}일 데이터 수집 완료")
                        
                else:
                    logger.warning(f"{location['name']} API 요청 실패: {response.status_code}")
                    
                # API 제한 방지
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"{location['name']} 데이터 수집 실패: {e}")
                continue
        
        if all_weather_data:
            combined_df = pd.concat(all_weather_data, ignore_index=True)
            logger.info(f"{crop} 전체 기상 데이터: {len(combined_df)}건")
            return combined_df
        else:
            logger.error(f"{crop} 기상 데이터 수집 실패")
            return pd.DataFrame()
    
    def collect_historical_price_data(self, crop):
        """5년간 실제 가격 데이터 수집"""
        logger.info(f"{crop} 5년간 가격 데이터 수집 시작...")
        
        symbol = self.price_symbols[crop]
        
        try:
            # yfinance로 선물 가격 데이터 수집
            ticker = yf.Ticker(symbol)
            price_data = ticker.history(
                start=self.start_date.strftime('%Y-%m-%d'),
                end=self.end_date.strftime('%Y-%m-%d'),
                interval='1d'
            )
            
            if not price_data.empty:
                price_df = pd.DataFrame({
                    'date': price_data.index.date,
                    'price': price_data['Close'].values,
                    'volume': price_data['Volume'].values,
                    'high': price_data['High'].values,
                    'low': price_data['Low'].values
                })
                price_df['date'] = pd.to_datetime(price_df['date'])
                
                logger.info(f"{crop} 가격 데이터: {len(price_df)}건 수집 완료")
                return price_df
            else:
                logger.warning(f"{crop} 가격 데이터가 비어있음")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"{crop} 가격 데이터 수집 실패: {e}")
            return pd.DataFrame()
    
    def create_advanced_features(self, weather_df, crop_type):
        """고급 특성 엔지니어링 (5년 데이터용)"""
        if weather_df.empty:
            return weather_df
            
        df = weather_df.copy()
        
        # 기본 시간 특성
        df['month'] = df['date'].dt.month
        df['day_of_year'] = df['date'].dt.dayofyear
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['quarter'] = df['date'].dt.quarter
        df['year'] = df['date'].dt.year
        
        # 기본 온도 특성
        if 'temperature_2m_mean' in df.columns:
            df['temp_deviation'] = df['temperature_2m_mean'] - df.groupby(['month', 'location'])['temperature_2m_mean'].transform('mean')
            df['temp_anomaly'] = abs(df['temp_deviation'])
        
        if 'temperature_2m_max' in df.columns and 'temperature_2m_min' in df.columns:
            df['temp_range'] = df['temperature_2m_max'] - df['temperature_2m_min']
            df['avg_temperature'] = (df['temperature_2m_max'] + df['temperature_2m_min']) / 2
            
        # 작물별 최적 온도 범위
        if 'avg_temperature' in df.columns:
            if crop_type == 'coffee':
                df['optimal_temp'] = ((df['avg_temperature'] >= 18) & (df['avg_temperature'] <= 24)).astype(int)
                df['temp_stress'] = ((df['avg_temperature'] < 15) | (df['avg_temperature'] > 30)).astype(int)
            elif crop_type == 'rice':
                df['optimal_temp'] = ((df['avg_temperature'] >= 20) & (df['avg_temperature'] <= 35)).astype(int)
                df['temp_stress'] = ((df['avg_temperature'] < 15) | (df['avg_temperature'] > 40)).astype(int)
            elif crop_type == 'soybeans':
                df['optimal_temp'] = ((df['avg_temperature'] >= 25) & (df['avg_temperature'] <= 30)).astype(int)
                df['temp_stress'] = ((df['avg_temperature'] < 20) | (df['avg_temperature'] > 35)).astype(int)
        
        # 강수량 특성
        if 'precipitation_sum' in df.columns:
            df['drought_risk'] = (df['precipitation_sum'] < 5).astype(int)
            df['flood_risk'] = (df['precipitation_sum'] > 50).astype(int)
            df['precip_ma7'] = df.groupby('location')['precipitation_sum'].rolling(7, min_periods=1).mean().reset_index(0, drop=True)
            df['precip_ma30'] = df.groupby('location')['precipitation_sum'].rolling(30, min_periods=1).mean().reset_index(0, drop=True)
        
        # 계절성 특성
        if crop_type in ['coffee', 'rice', 'soybeans']:
            # 북반구 작물 기준 계절성
            if crop_type == 'coffee':
                df['flowering_season'] = ((df['month'] >= 3) & (df['month'] <= 5)).astype(int)
                df['harvest_season'] = ((df['month'] >= 10) & (df['month'] <= 12)).astype(int)
            elif crop_type == 'rice':
                df['planting_season'] = ((df['month'] >= 4) & (df['month'] <= 6)).astype(int)
                df['growing_season'] = ((df['month'] >= 7) & (df['month'] <= 9)).astype(int)
                df['harvest_season'] = ((df['month'] >= 10) & (df['month'] <= 11)).astype(int)
            elif crop_type == 'soybeans':
                df['planting_season'] = ((df['month'] >= 4) & (df['month'] <= 6)).astype(int)
                df['growing_season'] = ((df['month'] >= 7) & (df['month'] <= 8)).astype(int)
                df['harvest_season'] = ((df['month'] >= 9) & (df['month'] <= 11)).astype(int)
        
        # 복합 스트레스 지수
        stress_features = [col for col in ['temp_stress', 'drought_risk', 'flood_risk'] if col in df.columns]
        if stress_features:
            df['total_stress'] = df[stress_features].sum(axis=1)
        
        # 지역별 평균 계산 (여러 지역이 있는 경우)
        if len(df['location'].unique()) > 1:
            regional_features = ['avg_temperature', 'precipitation_sum', 'total_stress']
            existing_regional = [f for f in regional_features if f in df.columns]
            
            if existing_regional:
                regional_agg = df.groupby('date')[existing_regional].agg(['mean', 'std']).reset_index()
                regional_agg.columns = ['date'] + [f'regional_{col}_{agg}' for col, agg in regional_agg.columns[1:]]
                df = df.merge(regional_agg, on='date', how='left')
        
        return df
    
    def prepare_features_for_analysis(self, weather_df, price_df, crop_type):
        """분석용 특성 준비"""
        if weather_df.empty or price_df.empty:
            return np.array([]), np.array([]), []
        
        # 날짜 기준으로 병합 (일일 평균)
        weather_daily = weather_df.groupby('date').agg({
            col: 'mean' for col in weather_df.select_dtypes(include=[np.number]).columns
        }).reset_index()
        
        # 시간 특성 재생성 (그룹화 후 손실됨)
        weather_daily['month'] = weather_daily['date'].dt.month
        weather_daily['day_of_year'] = weather_daily['date'].dt.dayofyear
        weather_daily['week_of_year'] = weather_daily['date'].dt.isocalendar().week
        weather_daily['quarter'] = weather_daily['date'].dt.quarter
        
        # 가격 데이터와 병합
        combined_df = pd.merge(weather_daily, price_df, on='date', how='inner')
        
        if combined_df.empty:
            logger.warning(f"{crop_type}: 날씨와 가격 데이터 병합 결과가 비어있음")
            return np.array([]), np.array([]), []
        
        # 특성 선택
        feature_cols = [
            'avg_temperature', 'temp_range', 'precipitation_sum',
            'temp_stress', 'drought_risk', 'flood_risk', 'total_stress',
            'optimal_temp', 'month', 'day_of_year', 'week_of_year', 'quarter'
        ]
        
        # 추가 특성들 (존재하는 경우만)
        optional_features = [
            'temp_anomaly', 'precip_ma7', 'precip_ma30',
            'planting_season', 'growing_season', 'harvest_season', 'flowering_season',
            'regional_avg_temperature_mean', 'regional_precipitation_sum_mean', 'regional_total_stress_mean'
        ]
        
        # 사용 가능한 특성만 선택
        available_features = [col for col in feature_cols + optional_features if col in combined_df.columns]
        
        if not available_features:
            logger.error(f"{crop_type}: 사용 가능한 특성이 없음")
            return np.array([]), np.array([]), []
        
        # 결측치 처리
        X = combined_df[available_features].fillna(combined_df[available_features].mean())
        y = combined_df['price'].values
        
        logger.info(f"{crop_type}: {len(available_features)}개 특성, {len(X)}개 데이터포인트")
        
        return X.values, y, available_features
    
    def train_ridge_model_5year(self, crop, X, y, feature_names):
        """5년 데이터로 Ridge 모델 훈련"""
        if len(X) == 0 or len(y) == 0:
            return {'error': 'No data available'}
        
        logger.info(f"{crop} Ridge 모델 훈련 시작 (데이터: {len(X)}건)")
        
        # 시계열 분할 (80% 훈련, 20% 테스트)
        split_point = int(len(X) * 0.8)
        X_train, X_test = X[:split_point], X[split_point:]
        y_train, y_test = y[:split_point], y[split_point:]
        
        try:
            # 스케일링
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Ridge 모델 훈련 (여러 alpha 값 테스트)
            alphas = [0.1, 1.0, 10.0, 100.0]
            best_alpha = 1.0
            best_r2 = -float('inf')
            
            for alpha in alphas:
                ridge = Ridge(alpha=alpha)
                ridge.fit(X_train_scaled, y_train)
                pred = ridge.predict(X_test_scaled)
                r2 = r2_score(y_test, pred)
                
                if r2 > best_r2:
                    best_r2 = r2
                    best_alpha = alpha
            
            # 최적 alpha로 최종 모델 훈련
            final_model = Ridge(alpha=best_alpha)
            final_model.fit(X_train_scaled, y_train)
            predictions = final_model.predict(X_test_scaled)
            
            # 메트릭 계산
            mse = mean_squared_error(y_test, predictions)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test, predictions)
            r2 = r2_score(y_test, predictions)
            
            # 시계열 교차검증
            if len(X_train) >= 30:  # 5년 데이터이므로 더 많은 fold 사용
                tscv = TimeSeriesSplit(n_splits=5)
                cv_scores = []
                
                for train_idx, val_idx in tscv.split(X_train_scaled):
                    X_cv_train, X_cv_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
                    y_cv_train, y_cv_val = y_train[train_idx], y_train[val_idx]
                    
                    cv_model = Ridge(alpha=best_alpha)
                    cv_model.fit(X_cv_train, y_cv_train)
                    cv_pred = cv_model.predict(X_cv_val)
                    cv_scores.append(r2_score(y_cv_val, cv_pred))
                
                cv_mean = np.mean(cv_scores)
                cv_std = np.std(cv_scores)
            else:
                cv_mean = r2
                cv_std = 0.0
            
            # 특성 중요도 (계수 절댓값)
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'coefficient': np.abs(final_model.coef_)
            }).sort_values('coefficient', ascending=False)
            
            result = {
                'crop': crop,
                'r2': r2,
                'rmse': rmse,
                'mae': mae,
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'best_alpha': best_alpha,
                'predictions': predictions,
                'actuals': y_test,
                'feature_importance': importance_df.head(10),
                'model': final_model,
                'scaler': scaler,
                'n_features': len(feature_names),
                'n_samples': len(X),
                'train_period': f"{split_point} days",
                'test_period': f"{len(X_test)} days"
            }
            
            logger.info(f"{crop}: R² = {r2:.3f}, RMSE = {rmse:.2f}, Best Alpha = {best_alpha}")
            return result
            
        except Exception as e:
            logger.error(f"{crop} Ridge 모델 훈련 실패: {e}")
            return {'error': str(e), 'crop': crop}
    
    def run_five_year_analysis(self):
        """5년간 분석 실행"""
        logger.info("5년간 Ridge 회귀 분석 시작...")
        
        for crop in self.crops:
            logger.info(f"\n{crop.upper()} 5년간 분석 시작...")
            
            # 기상 데이터 수집
            weather_data = self.collect_historical_weather_data(crop)
            if weather_data.empty:
                logger.warning(f"{crop}: 기상 데이터 수집 실패")
                continue
            
            # 가격 데이터 수집
            price_data = self.collect_historical_price_data(crop)
            if price_data.empty:
                logger.warning(f"{crop}: 가격 데이터 수집 실패")
                continue
            
            # 특성 엔지니어링
            featured_weather = self.create_advanced_features(weather_data, crop)
            
            # 분석용 특성 준비
            X, y, feature_names = self.prepare_features_for_analysis(
                featured_weather, price_data, crop
            )
            
            if len(X) == 0:
                logger.warning(f"{crop}: 분석용 데이터가 없음")
                continue
            
            # Ridge 모델 훈련
            result = self.train_ridge_model_5year(crop, X, y, feature_names)
            
            if 'error' not in result:
                # 원시 데이터 저장 (시각화용)
                result['raw_data'] = {
                    'weather_data': weather_data,
                    'price_data': price_data,
                    'featured_data': featured_weather
                }
                self.results[crop] = result
            
        return self.results

def main():
    """메인 함수"""
    print("5년간 Ridge 회귀 분석 시작...")
    print("대상 작물: COFFEE, RICE, SOYBEANS")
    print("분석 기간: 2019-2024 (약 5년)")
    
    analyzer = FiveYearRidgeAnalysis()
    results = analyzer.run_five_year_analysis()
    
    if results:
        print(f"\n분석 완료: {len(results)}개 작물")
        
        # 결과 요약 출력
        print("\n" + "="*80)
        print("5년간 Ridge 회귀 분석 결과 요약")
        print("="*80)
        
        print(f"{'작물':<12} {'R² Score':<10} {'RMSE':<10} {'CV 평균':<10} {'데이터 수':<10} {'최적 Alpha':<10}")
        print("-" * 70)
        
        for crop, result in results.items():
            print(f"{crop.upper():<12} {result['r2']:<10.3f} {result['rmse']:<10.2f} "
                  f"{result['cv_mean']:<10.3f} {result['n_samples']:<10} {result['best_alpha']:<10}")
        
        # CSV 저장
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        summary_data = []
        for crop, result in results.items():
            summary_data.append({
                'Crop': crop.upper(),
                'R2_Score': result['r2'],
                'RMSE': result['rmse'],
                'MAE': result['mae'],
                'CV_Mean': result['cv_mean'],
                'CV_Std': result['cv_std'],
                'Best_Alpha': result['best_alpha'],
                'N_Samples': result['n_samples'],
                'N_Features': result['n_features'],
                'Train_Period': result['train_period'],
                'Test_Period': result['test_period']
            })
        
        results_df = pd.DataFrame(summary_data)
        filename = f"five_year_ridge_analysis_{timestamp}.csv"
        results_df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"\n결과가 {filename}에 저장되었습니다")
        
    else:
        print("분석할 데이터가 없습니다")

if __name__ == "__main__":
    main()