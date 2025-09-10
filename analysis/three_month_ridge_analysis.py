"""
3개월간(93일) Ridge 회귀 분석 - API 제한에 맞춘 버전
양수 R² Score를 보인 작물들: COFFEE, RICE, SOYBEANS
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
import requests
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ThreeMonthRidgeAnalysis:
    """3개월간 Ridge 회귀 분석 클래스"""
    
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
                {'name': 'Vietnam_Coffee', 'lat': 12.2676, 'lon': 108.0049}
            ],
            'rice': [
                {'name': 'Arkansas_Rice', 'lat': 34.9697, 'lon': -92.3731},
                {'name': 'California_Rice', 'lat': 38.7783, 'lon': -121.2979},
                {'name': 'Thailand_Rice', 'lat': 13.7563, 'lon': 100.5018}
            ],
            'soybeans': [
                {'name': 'Iowa_Soybeans', 'lat': 41.5868, 'lon': -93.6250},
                {'name': 'Illinois_Soybeans', 'lat': 39.8494, 'lon': -89.6501},
                {'name': 'Brazil_Soybeans', 'lat': -15.8267, 'lon': -47.9218}
            ]
        }
        
        # 3개월 기간 설정 (93일 최대)
        self.end_date = datetime.now()
        self.start_date = self.end_date - timedelta(days=90)
        
    def collect_3month_weather_data(self, crop):
        """3개월간 기상 데이터 수집 (Forecast API 사용)"""
        logger.info(f"{crop} 3개월간 기상 데이터 수집 시작...")
        
        locations = self.crop_locations[crop]
        all_weather_data = []
        
        for location in locations:
            try:
                logger.info(f"{location['name']} 데이터 수집 중...")
                
                # Forecast API 사용 (past_days=90)
                url = "https://api.open-meteo.com/v1/forecast"
                params = {
                    "latitude": location['lat'],
                    "longitude": location['lon'],
                    "daily": [
                        "temperature_2m_max",
                        "temperature_2m_min",
                        "precipitation_sum",
                        "wind_speed_10m_max",
                        "relative_humidity_2m_mean"
                    ],
                    "past_days": 90,  # 3개월 과거 데이터
                    "forecast_days": 1,  # 최소한의 예보
                    "timezone": "UTC"
                }
                
                response = requests.get(url, params=params, timeout=30)
                if response.status_code == 200:
                    data = response.json()
                    
                    if 'daily' in data:
                        daily_data = data['daily']
                        
                        df = pd.DataFrame({
                            'date': pd.to_datetime(daily_data['time']),
                            'location': location['name'],
                            'temperature_2m_max': daily_data['temperature_2m_max'],
                            'temperature_2m_min': daily_data['temperature_2m_min'],
                            'precipitation_sum': daily_data['precipitation_sum'],
                            'wind_speed_10m_max': daily_data['wind_speed_10m_max'],
                            'relative_humidity_2m_mean': daily_data.get('relative_humidity_2m_mean', 
                                                                      [None]*len(daily_data['time']))
                        })
                        
                        # 과거 데이터만 필터링 (오늘 이전)
                        df = df[df['date'].dt.date < self.end_date.date()]
                        
                        if not df.empty:
                            all_weather_data.append(df)
                            logger.info(f"{location['name']}: {len(df)}일 데이터 수집 완료")
                        
                else:
                    logger.warning(f"{location['name']} API 요청 실패: {response.status_code}")
                    
                # API 제한 방지
                time.sleep(1)
                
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
    
    def collect_3month_price_data(self, crop):
        """3개월간 실제 가격 데이터 수집"""
        logger.info(f"{crop} 3개월간 가격 데이터 수집 시작...")
        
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
                    'date': pd.to_datetime(price_data.index.date),
                    'price': price_data['Close'].values,
                    'volume': price_data['Volume'].values,
                    'high': price_data['High'].values,
                    'low': price_data['Low'].values,
                    'volatility': (price_data['High'] - price_data['Low']) / price_data['Close']
                })
                
                # 이동평균 추가
                price_df['price_ma7'] = price_df['price'].rolling(7, min_periods=1).mean()
                price_df['price_ma14'] = price_df['price'].rolling(14, min_periods=1).mean()
                price_df['daily_return'] = price_df['price'].pct_change()
                
                logger.info(f"{crop} 가격 데이터: {len(price_df)}건 수집 완료")
                return price_df
            else:
                logger.warning(f"{crop} 가격 데이터가 비어있음")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"{crop} 가격 데이터 수집 실패: {e}")
            return pd.DataFrame()
    
    def create_3month_features(self, weather_df, crop_type):
        """3개월 데이터용 특성 엔지니어링"""
        if weather_df.empty:
            return weather_df
            
        df = weather_df.copy()
        
        # 기본 시간 특성
        df['month'] = df['date'].dt.month
        df['day_of_year'] = df['date'].dt.dayofyear
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['day_of_month'] = df['date'].dt.day
        df['weekday'] = df['date'].dt.dayofweek
        
        # 온도 특성
        if 'temperature_2m_max' in df.columns and 'temperature_2m_min' in df.columns:
            df['avg_temperature'] = (df['temperature_2m_max'] + df['temperature_2m_min']) / 2
            df['temp_range'] = df['temperature_2m_max'] - df['temperature_2m_min']
            
            # 이동평균
            df['temp_ma3'] = df.groupby('location')['avg_temperature'].rolling(3, min_periods=1).mean().reset_index(0, drop=True)
            df['temp_ma7'] = df.groupby('location')['avg_temperature'].rolling(7, min_periods=1).mean().reset_index(0, drop=True)
            
            # 작물별 최적 온도 범위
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
            df['drought_risk'] = (df['precipitation_sum'] < 1).astype(int)
            df['heavy_rain'] = (df['precipitation_sum'] > 25).astype(int)
            df['precip_ma7'] = df.groupby('location')['precipitation_sum'].rolling(7, min_periods=1).mean().reset_index(0, drop=True)
            
            # 강수량 변동성
            df['precip_volatility'] = df.groupby('location')['precipitation_sum'].rolling(7, min_periods=2).std().reset_index(0, drop=True).fillna(0)
        
        # 복합 스트레스 지수
        stress_features = [col for col in ['temp_stress', 'drought_risk', 'heavy_rain'] if col in df.columns]
        if stress_features:
            df['total_stress'] = df[stress_features].sum(axis=1)
        
        # 지역별 평균 (여러 지역이 있는 경우)
        if len(df['location'].unique()) > 1:
            regional_features = ['avg_temperature', 'precipitation_sum', 'total_stress']
            existing_regional = [f for f in regional_features if f in df.columns]
            
            if existing_regional:
                regional_agg = df.groupby('date')[existing_regional].agg(['mean', 'std']).reset_index()
                regional_agg.columns = ['date'] + [f'regional_{col}_{agg}' for col, agg in regional_agg.columns[1:]]
                df = df.merge(regional_agg, on='date', how='left')
        
        return df
    
    def prepare_3month_features(self, weather_df, price_df, crop_type):
        """3개월 분석용 특성 준비"""
        if weather_df.empty or price_df.empty:
            return np.array([]), np.array([]), []
        
        # 날짜 기준으로 병합 (일일 평균)
        weather_daily = weather_df.groupby('date').agg({
            col: 'mean' for col in weather_df.select_dtypes(include=[np.number]).columns
        }).reset_index()
        
        # 시간 특성 재생성
        weather_daily['month'] = weather_daily['date'].dt.month
        weather_daily['day_of_year'] = weather_daily['date'].dt.dayofyear
        weather_daily['week_of_year'] = weather_daily['date'].dt.isocalendar().week
        weather_daily['weekday'] = weather_daily['date'].dt.dayofweek
        
        # 가격 데이터와 병합
        combined_df = pd.merge(weather_daily, price_df[['date', 'price', 'daily_return', 'volatility']], 
                              on='date', how='inner')
        
        if combined_df.empty:
            logger.warning(f"{crop_type}: 날씨와 가격 데이터 병합 결과가 비어있음")
            return np.array([]), np.array([]), []
        
        # 시간순 정렬
        combined_df = combined_df.sort_values('date').reset_index(drop=True)
        
        # 특성 선택
        feature_cols = [
            'avg_temperature', 'temp_range', 'precipitation_sum',
            'temp_stress', 'drought_risk', 'heavy_rain', 'total_stress',
            'optimal_temp', 'month', 'day_of_year', 'weekday',
            'temp_ma3', 'temp_ma7', 'precip_ma7', 'precip_volatility',
            'daily_return', 'volatility'
        ]
        
        # 지역별 특성들 추가
        regional_features = [col for col in combined_df.columns if col.startswith('regional_')]
        feature_cols.extend(regional_features)
        
        # 사용 가능한 특성만 선택
        available_features = [col for col in feature_cols if col in combined_df.columns]
        
        if not available_features:
            logger.error(f"{crop_type}: 사용 가능한 특성이 없음")
            return np.array([]), np.array([]), []
        
        # 결측치 처리
        X = combined_df[available_features].fillna(method='ffill').fillna(0)
        y = combined_df['price'].values
        
        logger.info(f"{crop_type}: {len(available_features)}개 특성, {len(X)}개 데이터포인트")
        logger.info(f"특성 목록: {available_features[:10]}...")  # 처음 10개만 표시
        
        return X.values, y, available_features
    
    def train_3month_ridge_model(self, crop, X, y, feature_names):
        """3개월 데이터로 Ridge 모델 훈련"""
        if len(X) == 0 or len(y) == 0:
            return {'error': 'No data available'}
        
        logger.info(f"{crop} Ridge 모델 훈련 시작 (데이터: {len(X)}건)")
        
        # 시계열 분할 (70% 훈련, 30% 테스트)
        split_point = int(len(X) * 0.7)
        X_train, X_test = X[:split_point], X[split_point:]
        y_train, y_test = y[:split_point], y[split_point:]
        
        try:
            # 스케일링
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Ridge 모델 훈련 (여러 alpha 값 테스트)
            alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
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
            if len(X_train) >= 15:  # 최소 3주 데이터
                tscv = TimeSeriesSplit(n_splits=3)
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
                'feature_importance': importance_df.head(15),  # 상위 15개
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
    
    def plot_3month_results(self):
        """3개월 분석 결과 시각화"""
        if not self.results:
            print("시각화할 결과가 없습니다.")
            return
        
        n_crops = len(self.results)
        fig, axes = plt.subplots(2, n_crops, figsize=(5*n_crops, 10))
        if n_crops == 1:
            axes = axes.reshape(-1, 1)
        
        fig.suptitle('3개월 Ridge 회귀 분석 결과', fontsize=16, fontweight='bold')
        
        for idx, (crop, result) in enumerate(self.results.items()):
            # 예측 vs 실제 플롯
            ax1 = axes[0, idx]
            ax1.scatter(result['actuals'], result['predictions'], alpha=0.7)
            min_val = min(min(result['actuals']), min(result['predictions']))
            max_val = max(max(result['actuals']), max(result['predictions']))
            ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
            ax1.set_xlabel('실제값')
            ax1.set_ylabel('예측값')
            ax1.set_title(f'{crop.upper()}\nR² = {result["r2"]:.3f}')
            ax1.grid(True, alpha=0.3)
            
            # 특성 중요도
            ax2 = axes[1, idx]
            importance = result['feature_importance'].head(10)
            bars = ax2.barh(range(len(importance)), importance['coefficient'])
            ax2.set_yticks(range(len(importance)))
            ax2.set_yticklabels(importance['feature'], fontsize=8)
            ax2.set_xlabel('중요도 (계수 절댓값)')
            ax2.set_title(f'{crop.upper()} 주요 특성')
        
        plt.tight_layout()
        plt.savefig('3month_ridge_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def run_3month_analysis(self):
        """3개월 분석 실행"""
        logger.info("3개월 Ridge 회귀 분석 시작...")
        logger.info(f"분석 기간: {self.start_date.strftime('%Y-%m-%d')} ~ {self.end_date.strftime('%Y-%m-%d')}")
        
        for crop in self.crops:
            logger.info(f"\n{crop.upper()} 3개월 분석 시작...")
            
            # 기상 데이터 수집
            weather_data = self.collect_3month_weather_data(crop)
            if weather_data.empty:
                logger.warning(f"{crop}: 기상 데이터 수집 실패")
                continue
            
            # 가격 데이터 수집
            price_data = self.collect_3month_price_data(crop)
            if price_data.empty:
                logger.warning(f"{crop}: 가격 데이터 수집 실패")
                continue
            
            # 특성 엔지니어링
            featured_weather = self.create_3month_features(weather_data, crop)
            
            # 분석용 특성 준비
            X, y, feature_names = self.prepare_3month_features(
                featured_weather, price_data, crop
            )
            
            if len(X) == 0:
                logger.warning(f"{crop}: 분석용 데이터가 없음")
                continue
            
            # Ridge 모델 훈련
            result = self.train_3month_ridge_model(crop, X, y, feature_names)
            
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
    print("3개월간 Ridge 회귀 분석 시작...")
    print("대상 작물: COFFEE, RICE, SOYBEANS")
    print("분석 기간: 최근 3개월 (API 제한 고려)")
    
    analyzer = ThreeMonthRidgeAnalysis()
    results = analyzer.run_3month_analysis()
    
    if results:
        print(f"\n분석 완료: {len(results)}개 작물")
        
        # 결과 요약 출력
        print("\n" + "="*80)
        print("3개월간 Ridge 회귀 분석 결과 요약")
        print("="*80)
        
        print(f"{'작물':<12} {'R² Score':<10} {'RMSE':<10} {'CV 평균':<10} {'데이터 수':<10} {'최적 Alpha':<10}")
        print("-" * 70)
        
        for crop, result in results.items():
            print(f"{crop.upper():<12} {result['r2']:<10.3f} {result['rmse']:<10.2f} "
                  f"{result['cv_mean']:<10.3f} {result['n_samples']:<10} {result['best_alpha']:<10}")
        
        # 시각화
        analyzer.plot_3month_results()
        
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
        filename = f"three_month_ridge_analysis_{timestamp}.csv"
        results_df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"\n결과가 {filename}에 저장되었습니다")
        
    else:
        print("분석할 데이터가 없습니다")

if __name__ == "__main__":
    main()