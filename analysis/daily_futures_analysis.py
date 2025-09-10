"""
일별 선물 가격 + 일별 기상 데이터 Ridge 회귀 분석
고빈도 데이터를 활용한 실시간 가격 예측 모델
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import logging
import warnings
import glob
import sys
import os

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

# 부모 디렉터리에서 데이터 파서 import
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'data_collection'))
from investing_parser import InvestingDataParser

# 한글 폰트 설정 (에러 방지를 위해 try-except)
try:
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
except:
    pass

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DailyFuturesAnalysis:
    """일별 선물 데이터 기반 Ridge 회귀 분석"""
    
    def __init__(self):
        self.investing_parser = InvestingDataParser()
        self.results = {}
        
    def load_real_weather_data(self, crop):
        """저장된 실제 기상 데이터 로드"""
        try:
            # 가장 최근 파일 찾기 (루트 디렉터리에서)
            pattern = f"../../real_weather_{crop}_*.csv"
            files = glob.glob(pattern)
            
            if not files:
                logger.error(f"{crop}: 실제 기상 데이터 파일을 찾을 수 없습니다")
                return pd.DataFrame()
            
            latest_file = max(files)
            logger.info(f"{crop}: {latest_file} 로드")
            
            df = pd.read_csv(latest_file)
            df['date'] = pd.to_datetime(df['date'])
            
            logger.info(f"{crop}: 실제 기상 데이터 {len(df)}일 로드됨")
            return df
            
        except Exception as e:
            logger.error(f"{crop} 실제 기상 데이터 로드 실패: {e}")
            return pd.DataFrame()
    
    def get_daily_futures_data(self, crop):
        """일별 선물 가격 데이터 수집"""
        try:
            logger.info(f"{crop} 일별 선물 데이터 수집 중...")
            
            # 인베스팅닷컴 데이터 로드
            futures_data = self.investing_parser.load_commodity_data(crop)
            
            if futures_data.empty:
                logger.warning(f"{crop}: 선물 데이터 없음")
                return pd.DataFrame()
            
            # 필요한 컬럼만 추출
            price_df = futures_data[['date', 'close', 'open', 'high', 'low', 'volume']].copy()
            price_df.rename(columns={'close': 'price'}, inplace=True)
            
            # 결측치 제거
            price_df = price_df.dropna(subset=['price'])
            price_df = price_df[price_df['price'] > 0]
            
            logger.info(f"{crop}: 선물 가격 데이터 {len(price_df)}일 수집됨")
            return price_df
            
        except Exception as e:
            logger.error(f"{crop} 선물 데이터 수집 실패: {e}")
            return pd.DataFrame()
    
    def prepare_daily_data(self, weather_df, price_df, crop):
        """일별 데이터 준비 및 병합"""
        if weather_df.empty or price_df.empty:
            return np.array([]), np.array([]), []
        
        logger.info(f"{crop}: 기상 데이터 {len(weather_df)}일, 선물 가격 데이터 {len(price_df)}일")
        
        # 날짜를 기준으로 병합
        combined = pd.merge(weather_df, price_df, on='date', how='inner')
        
        if len(combined) < 30:  # 최소 1개월 데이터
            logger.warning(f"{crop}: 공통 기간 부족 ({len(combined)}일)")
            return np.array([]), np.array([]), []
        
        logger.info(f"{crop}: 공통 기간 {len(combined)}일")
        
        # 추가 특성 생성 (일별 고빈도 분석용)
        combined['price_volatility'] = (combined['high'] - combined['low']) / combined['price']
        combined['price_change'] = combined['price'].pct_change()
        combined['price_ma7'] = combined['price'].rolling(7).mean()
        combined['price_ma30'] = combined['price'].rolling(30).mean()
        
        # 기상 관련 특성
        combined['temp_volatility'] = combined['temp_range']
        combined['precip_intensity'] = combined['precipitation']
        combined['extreme_temp'] = ((combined['temp_max'] > 35) | (combined['temp_min'] < 0)).astype(int)
        combined['seasonal_factor'] = np.sin(2 * np.pi * combined['date'].dt.dayofyear / 365)
        combined['month'] = combined['date'].dt.month
        combined['day_of_year'] = combined['date'].dt.dayofyear
        
        # 계절별 구분
        combined['growth_season'] = ((combined['month'] >= 4) & (combined['month'] <= 9)).astype(int)
        combined['harvest_season'] = ((combined['month'] >= 9) & (combined['month'] <= 11)).astype(int)
        combined['planting_season'] = ((combined['month'] >= 3) & (combined['month'] <= 5)).astype(int)
        
        # 지연 효과 (전일, 3일전, 7일전 기상이 오늘 가격에 영향)
        combined = combined.sort_values('date')
        for lag in [1, 3, 7]:
            combined[f'temp_avg_lag{lag}'] = combined['temp_avg'].shift(lag)
            combined[f'precipitation_lag{lag}'] = combined['precipitation'].shift(lag)
            combined[f'stress_lag{lag}'] = combined['stress'].shift(lag)
        
        # 결측치 제거
        combined = combined.dropna()
        
        # 특성 선택
        feature_cols = [
            # 기본 기상 특성
            'temp_avg', 'temp_max', 'temp_min', 'temp_range', 'temp_volatility',
            'precipitation', 'precip_intensity', 'windspeed',
            'stress', 'drought', 'total_stress', 'extreme_temp',
            
            # 시간 특성
            'month', 'day_of_year', 'seasonal_factor',
            'growth_season', 'harvest_season', 'planting_season',
            
            # 지연 효과
            'temp_avg_lag1', 'precipitation_lag1', 'stress_lag1',
            'temp_avg_lag3', 'precipitation_lag3', 'stress_lag3',
            'temp_avg_lag7', 'precipitation_lag7', 'stress_lag7',
            
            # 가격 기술적 지표
            'price_volatility', 'volume'
        ]
        
        # 사용 가능한 특성만 선택
        available_features = [col for col in feature_cols if col in combined.columns]
        
        X = combined[available_features].fillna(combined[available_features].mean())
        y = combined['price'].values
        
        logger.info(f"{crop}: 최종 {len(combined)}일, 특성 {len(available_features)}개")
        
        return X.values, y, available_features
    
    def train_daily_ridge_model(self, crop, X, y, feature_names):
        """일별 데이터로 Ridge 모델 훈련"""
        if len(X) < 30:
            return {'error': 'Insufficient data'}
        
        try:
            # 시계열 교차 검증 (일별 데이터용)
            tscv = TimeSeriesSplit(n_splits=min(5, len(X)//10))
            
            # 다양한 alpha 값 테스트
            alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
            best_alpha = 1.0
            best_score = -np.inf
            
            # Alpha 튜닝
            for alpha in alphas:
                scores = []
                for train_idx, val_idx in tscv.split(X):
                    X_train_fold, X_val_fold = X[train_idx], X[val_idx]
                    y_train_fold, y_val_fold = y[train_idx], y[val_idx]
                    
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train_fold)
                    X_val_scaled = scaler.transform(X_val_fold)
                    
                    model = Ridge(alpha=alpha)
                    model.fit(X_train_scaled, y_train_fold)
                    
                    pred = model.predict(X_val_scaled)
                    score = r2_score(y_val_fold, pred)
                    scores.append(score)
                
                avg_score = np.mean(scores)
                if avg_score > best_score:
                    best_score = avg_score
                    best_alpha = alpha
            
            # 최종 모델 훈련 (80/20 분할)
            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            model = Ridge(alpha=best_alpha)
            model.fit(X_train_scaled, y_train)
            predictions = model.predict(X_test_scaled)
            
            # 메트릭 계산
            mse = mean_squared_error(y_test, predictions)
            r2 = r2_score(y_test, predictions)
            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(mse)
            
            # 특성 중요도
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'coefficient': np.abs(model.coef_)
            }).sort_values('coefficient', ascending=False)
            
            # 가격 예측 정확도 평가
            price_accuracy = 1 - (mae / np.mean(y_test))
            
            result = {
                'crop': crop,
                'r2': r2,
                'rmse': rmse, 
                'mae': mae,
                'price_accuracy': price_accuracy,
                'predictions': predictions,
                'actuals': y_test,
                'feature_importance': importance_df,
                'n_samples': len(X),
                'n_features': len(feature_names),
                'alpha': best_alpha,
                'cv_score': best_score,
                'model': model,
                'scaler': scaler
            }
            
            logger.info(f"{crop}: R2 = {r2:.3f} (CV = {best_score:.3f}), RMSE = {rmse:.2f}, 정확도 = {price_accuracy:.1%}")
            return result
            
        except Exception as e:
            logger.error(f"{crop} 일별 Ridge 모델 훈련 실패: {e}")
            return {'error': str(e)}
    
    def run_daily_analysis(self):
        """일별 데이터 기반 메인 분석"""
        logger.info("일별 선물 가격 + 일별 기상 데이터 Ridge 분석 시작")
        
        # 분석할 상품들 (충분한 데이터가 있는 것만)
        commodities = ['corn', 'wheat', 'soybeans', 'rice', 'coffee']
        
        for crop in commodities:
            logger.info(f"\n{crop.upper()} 일별 데이터 분석...")
            
            # 1. 실제 기상 데이터 로드
            weather_data = self.load_real_weather_data(crop)
            if weather_data.empty:
                logger.warning(f"{crop}: 실제 기상 데이터 없음")
                continue
            
            # 2. 일별 선물 가격 데이터 수집
            price_data = self.get_daily_futures_data(crop)
            if price_data.empty:
                logger.warning(f"{crop}: 선물 가격 데이터 없음")
                continue
            
            # 3. 데이터 준비
            X, y, feature_names = self.prepare_daily_data(weather_data, price_data, crop)
            if len(X) == 0:
                logger.warning(f"{crop}: 분석 데이터 없음")
                continue
            
            # 4. Ridge 모델 훈련
            result = self.train_daily_ridge_model(crop, X, y, feature_names)
            if 'error' not in result:
                result['price_range'] = f"${y.min():.2f}-${y.max():.2f}"
                self.results[crop] = result
        
        return self.results
    
    def plot_daily_results(self):
        """일별 데이터 분석 결과 시각화"""
        if not self.results:
            print("시각화할 결과가 없습니다")
            return
        
        n_crops = len(self.results)
        fig, axes = plt.subplots(3, n_crops, figsize=(5*n_crops, 15))
        
        if n_crops == 1:
            axes = axes.reshape(3, 1)
        
        fig.suptitle('Daily Futures Price Ridge Analysis Results', fontsize=16, fontweight='bold')
        
        for idx, (crop, result) in enumerate(self.results.items()):
            # 특성 중요도
            ax1 = axes[0, idx]
            importance = result['feature_importance'].head(10)
            bars = ax1.barh(range(len(importance)), importance['coefficient'])
            ax1.set_yticks(range(len(importance)))
            ax1.set_yticklabels(importance['feature'])
            ax1.set_xlabel('Importance')
            ax1.set_title(f'{crop.upper()} - Feature Importance\nR2 = {result["r2"]:.3f}')
            
            # 예측 vs 실제
            ax2 = axes[1, idx]
            ax2.scatter(result['actuals'], result['predictions'], alpha=0.7)
            ax2.plot([result['actuals'].min(), result['actuals'].max()],
                    [result['actuals'].min(), result['actuals'].max()], 'r--')
            ax2.set_xlabel('Actual Futures Price ($)')
            ax2.set_ylabel('Predicted Futures Price ($)')
            ax2.set_title(f'Accuracy = {result["price_accuracy"]:.1%}')
            
            # 성능 메트릭
            ax3 = axes[2, idx]
            metrics = ['R2', 'CV Score', 'Price Accuracy']
            values = [result['r2'], result['cv_score'], result['price_accuracy']]
            colors = ['blue' if v > 0 else 'red' for v in values]
            
            bars = ax3.bar(metrics, values, color=colors, alpha=0.7)
            ax3.set_ylabel('Score')
            ax3.set_title(f'Performance Metrics\nRMSE = ${result["rmse"]:.2f}')
            ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            
            # 값 표시
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01 if height >= 0 else height - 0.05,
                        f'{value:.3f}', ha='center', va='bottom' if height >= 0 else 'top')
        
        plt.tight_layout()
        plt.savefig('daily_futures_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """메인 함수"""
    print("Daily Futures Price + Weather Data Ridge Analysis")
    print("=" * 60)
    print("- Investing.com: Daily futures price data")
    print("- Open-Meteo Archive: Daily historical weather data")
    print("- Ridge Regression: Hyperparameter tuning included")
    
    analyzer = DailyFuturesAnalysis()
    results = analyzer.run_daily_analysis()
    
    if results:
        print(f"\nDaily analysis success: {len(results)} commodities")
        print("\n=== FINAL RESULTS ===")
        print("-" * 80)
        
        for crop, result in results.items():
            print(f"{crop.upper():>8}: R2 = {result['r2']:6.3f}, "
                  f"CV = {result['cv_score']:6.3f}, "
                  f"RMSE = ${result['rmse']:5.2f}, "
                  f"Accuracy = {result['price_accuracy']:5.1%}, "
                  f"Features = {result['n_features']}, "
                  f"Data = {result['n_samples']} days")
        
        # 시각화
        analyzer.plot_daily_results()
        
        # CSV 저장
        summary_data = []
        for crop, result in results.items():
            summary_data.append({
                'Crop': crop.upper(),
                'R2_Score': result['r2'],
                'CV_Score': result['cv_score'],
                'RMSE': result['rmse'],
                'MAE': result['mae'],
                'Price_Accuracy': result['price_accuracy'],
                'N_Features': result['n_features'],
                'N_Samples': result['n_samples'],
                'Alpha': result['alpha'],
                'Price_Range': result['price_range'],
                'Data_Source': 'DAILY_INVESTING+OpenMeteo'
            })
        
        df = pd.DataFrame(summary_data)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        filename = f"daily_futures_analysis_{timestamp}.csv"
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"\nResults saved: {filename}")
        
    else:
        print("\nAnalysis failed: No futures data available")

if __name__ == "__main__":
    main()