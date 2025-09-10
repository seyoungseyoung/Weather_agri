"""
개선된 선물 가격 예측 모델
1. 초기값 일치
2. 가격 변화율 예측
3. 시계열 특성 강화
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

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImprovedFuturesAnalysis:
    """개선된 선물 가격 예측 모델"""
    
    def __init__(self):
        self.investing_parser = InvestingDataParser()
        self.results = {}
        
    def load_real_weather_data(self, crop):
        """저장된 실제 기상 데이터 로드"""
        try:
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
            
            futures_data = self.investing_parser.load_commodity_data(crop)
            
            if futures_data.empty:
                logger.warning(f"{crop}: 선물 데이터 없음")
                return pd.DataFrame()
            
            price_df = futures_data[['date', 'close', 'open', 'high', 'low', 'volume']].copy()
            price_df.rename(columns={'close': 'price'}, inplace=True)
            
            price_df = price_df.dropna(subset=['price'])
            price_df = price_df[price_df['price'] > 0]
            
            logger.info(f"{crop}: 선물 가격 데이터 {len(price_df)}일 수집됨")
            return price_df
            
        except Exception as e:
            logger.error(f"{crop} 선물 데이터 수집 실패: {e}")
            return pd.DataFrame()
    
    def calculate_technical_indicators(self, price_series):
        """기술적 지표 계산"""
        indicators = {}
        
        # 이동평균
        indicators['ma_5'] = price_series.rolling(5).mean()
        indicators['ma_10'] = price_series.rolling(10).mean()
        indicators['ma_20'] = price_series.rolling(20).mean()
        
        # 볼린저 밴드
        ma_20 = price_series.rolling(20).mean()
        std_20 = price_series.rolling(20).std()
        indicators['bb_upper'] = ma_20 + (std_20 * 2)
        indicators['bb_lower'] = ma_20 - (std_20 * 2)
        indicators['bb_position'] = (price_series - indicators['bb_lower']) / (indicators['bb_upper'] - indicators['bb_lower'])
        
        # RSI (단순 버전)
        delta = price_series.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta).where(delta < 0, 0).rolling(14).mean()
        rs = gain / loss
        indicators['rsi'] = 100 - (100 / (1 + rs))
        
        # 가격 변화율
        indicators['return_1d'] = price_series.pct_change()
        indicators['return_3d'] = price_series.pct_change(3)
        indicators['return_7d'] = price_series.pct_change(7)
        
        # 변동성
        indicators['volatility_5d'] = price_series.rolling(5).std()
        indicators['volatility_20d'] = price_series.rolling(20).std()
        
        return pd.DataFrame(indicators)
    
    def prepare_improved_data(self, weather_df, price_df, crop):
        """개선된 데이터 준비 - 변화율 예측 중심"""
        if weather_df.empty or price_df.empty:
            return np.array([]), np.array([]), [], pd.DataFrame()
        
        logger.info(f"{crop}: 기상 데이터 {len(weather_df)}일, 선물 가격 데이터 {len(price_df)}일")
        
        # 날짜를 기준으로 병합
        combined = pd.merge(weather_df, price_df, on='date', how='inner')
        
        if len(combined) < 50:  # 최소 50일 데이터
            logger.warning(f"{crop}: 공통 기간 부족 ({len(combined)}일)")
            return np.array([]), np.array([]), [], pd.DataFrame()
        
        logger.info(f"{crop}: 공통 기간 {len(combined)}일")
        
        # 날짜 순 정렬
        combined = combined.sort_values('date').reset_index(drop=True)
        
        # 기술적 지표 계산
        tech_indicators = self.calculate_technical_indicators(combined['price'])
        combined = pd.concat([combined, tech_indicators], axis=1)
        
        # 기상 특성 강화
        combined['temp_volatility'] = combined['temp_range']
        combined['precip_intensity'] = combined['precipitation']
        combined['extreme_temp'] = ((combined['temp_max'] > 35) | (combined['temp_min'] < 0)).astype(int)
        combined['seasonal_factor'] = np.sin(2 * np.pi * combined['date'].dt.dayofyear / 365)
        combined['month'] = combined['date'].dt.month
        combined['day_of_year'] = combined['date'].dt.dayofyear
        combined['day_of_week'] = combined['date'].dt.dayofweek
        
        # 계절별 구분
        combined['growth_season'] = ((combined['month'] >= 4) & (combined['month'] <= 9)).astype(int)
        combined['harvest_season'] = ((combined['month'] >= 9) & (combined['month'] <= 11)).astype(int)
        combined['planting_season'] = ((combined['month'] >= 3) & (combined['month'] <= 5)).astype(int)
        
        # 기상 지연 효과 (1, 3, 7, 14일)
        for lag in [1, 3, 7, 14]:
            combined[f'temp_avg_lag{lag}'] = combined['temp_avg'].shift(lag)
            combined[f'precipitation_lag{lag}'] = combined['precipitation'].shift(lag)
            combined[f'stress_lag{lag}'] = combined['stress'].shift(lag)
            combined[f'temp_range_lag{lag}'] = combined['temp_range'].shift(lag)
        
        # 기상 이동평균 (스무딩 효과)
        for window in [3, 7, 14]:
            combined[f'temp_avg_ma{window}'] = combined['temp_avg'].rolling(window).mean()
            combined[f'precipitation_ma{window}'] = combined['precipitation'].rolling(window).mean()
        
        # 기상-가격 상호작용 특성
        combined['temp_price_interaction'] = combined['temp_avg'] * combined['ma_5']
        combined['precip_volatility_interaction'] = combined['precipitation'] * combined['volatility_5d']
        
        # 결측치 제거
        combined = combined.dropna()
        
        if len(combined) < 30:
            logger.warning(f"{crop}: 특성 생성 후 데이터 부족 ({len(combined)}일)")
            return np.array([]), np.array([]), [], pd.DataFrame()
        
        # 특성 선택 (가격 변화율 예측용)
        feature_cols = [
            # 기본 기상 특성
            'temp_avg', 'temp_max', 'temp_min', 'temp_range', 'temp_volatility',
            'precipitation', 'precip_intensity', 'windspeed',
            'stress', 'drought', 'total_stress', 'extreme_temp',
            
            # 시간 특성
            'month', 'day_of_year', 'day_of_week', 'seasonal_factor',
            'growth_season', 'harvest_season', 'planting_season',
            
            # 기상 지연 효과
            'temp_avg_lag1', 'precipitation_lag1', 'stress_lag1',
            'temp_avg_lag3', 'precipitation_lag3', 'stress_lag3',
            'temp_avg_lag7', 'precipitation_lag7', 'stress_lag7',
            
            # 기상 이동평균
            'temp_avg_ma3', 'precipitation_ma3',
            'temp_avg_ma7', 'precipitation_ma7',
            
            # 상호작용 특성
            'temp_price_interaction', 'precip_volatility_interaction',
            
            # 기술적 지표 (가격 기반이므로 lag 적용)
            'rsi', 'bb_position', 'volatility_5d', 'volume'
        ]
        
        # 사용 가능한 특성만 선택
        available_features = [col for col in feature_cols if col in combined.columns]
        
        X = combined[available_features].fillna(combined[available_features].mean())
        
        # 타겟: 다음날 가격 변화율 예측
        combined['next_return'] = combined['price'].shift(-1) / combined['price'] - 1
        y = combined['next_return'].dropna().values
        
        # X도 동일하게 맞춤
        X = X.iloc[:-1]  # 마지막 행 제거 (next_return이 없음)
        
        logger.info(f"{crop}: 최종 {len(X)}일, 특성 {len(available_features)}개")
        
        return X.values, y, available_features, combined.iloc[:-1]  # combined도 맞춤
    
    def train_improved_model(self, crop, X, y, feature_names, combined_df):
        """개선된 모델 훈련 - 변화율 예측 + 초기값 일치"""
        if len(X) < 30:
            return {'error': 'Insufficient data'}
        
        try:
            # 시계열 교차 검증
            tscv = TimeSeriesSplit(n_splits=min(5, len(X)//10))
            
            # Alpha 튜닝
            alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
            best_alpha = 1.0
            best_score = -np.inf
            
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
            
            # 디버깅: 크기 확인
            logger.info(f"X shape: {X.shape}, y shape: {y.shape}")
            logger.info(f"combined_df shape: {combined_df.shape}")
            logger.info(f"split_idx: {split_idx}, X_test length: {len(X_test)}, y_test length: {len(y_test)}")
            logger.info(f"combined_df price from {split_idx} to {split_idx + len(y_test)}")
            
            # 크기 확인 및 조정
            max_test_idx = min(len(X_test), len(y_test), len(combined_df) - split_idx - 1)
            X_test = X_test[:max_test_idx]
            y_test = y_test[:max_test_idx]
            
            logger.info(f"Adjusted - X_test: {len(X_test)}, y_test: {len(y_test)}")
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            model = Ridge(alpha=best_alpha)
            model.fit(X_train_scaled, y_train)
            predicted_returns = model.predict(X_test_scaled)
            
            # 변화율을 가격으로 변환 (초기값 일치)
            # y_test는 next_return이므로 split_idx+1부터 시작해야 함
            test_start_idx = split_idx + 1  # next_return 시작점
            actual_next_prices = combined_df['price'].iloc[test_start_idx:test_start_idx+len(y_test)].values
            initial_price = combined_df['price'].iloc[split_idx]  # 예측 시작점
            
            # 예측 가격 계산 (cumulative product)
            predicted_prices = []
            current_price = initial_price
            for ret in predicted_returns:
                next_price = current_price * (1 + ret)
                predicted_prices.append(next_price)
                current_price = next_price
            
            predicted_prices = np.array(predicted_prices)
            actual_prices = actual_next_prices
            
            # 가격 기준 메트릭 계산
            price_mse = mean_squared_error(actual_prices, predicted_prices)
            price_r2 = r2_score(actual_prices, predicted_prices)
            price_mae = mean_absolute_error(actual_prices, predicted_prices)
            price_rmse = np.sqrt(price_mse)
            
            # 변화율 기준 메트릭
            return_r2 = r2_score(y_test, predicted_returns)
            return_mae = mean_absolute_error(y_test, predicted_returns)
            
            # 특성 중요도
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'coefficient': np.abs(model.coef_)
            }).sort_values('coefficient', ascending=False)
            
            # 가격 예측 정확도
            price_accuracy = 1 - (price_mae / np.mean(actual_prices))
            
            result = {
                'crop': crop,
                'price_r2': price_r2,
                'return_r2': return_r2,
                'price_rmse': price_rmse,
                'price_mae': price_mae,
                'return_mae': return_mae,
                'price_accuracy': price_accuracy,
                'predicted_prices': predicted_prices,
                'actual_prices': actual_prices,
                'predicted_returns': predicted_returns,
                'actual_returns': y_test,
                'feature_importance': importance_df,
                'n_samples': len(X),
                'n_features': len(feature_names),
                'alpha': best_alpha,
                'cv_score': best_score,
                'model': model,
                'scaler': scaler,
                'initial_price': initial_price
            }
            
            logger.info(f"{crop}: 가격 R² = {price_r2:.3f}, 변화율 R² = {return_r2:.3f}, 가격 RMSE = {price_rmse:.2f}")
            return result
            
        except Exception as e:
            logger.error(f"{crop} 개선된 모델 훈련 실패: {e}")
            return {'error': str(e)}
    
    def run_improved_analysis(self):
        """개선된 분석 실행"""
        logger.info("개선된 선물 가격 예측 분석 시작")
        
        commodities = ['corn', 'wheat']
        
        for crop in commodities:
            logger.info(f"\n{crop.upper()} 개선된 분석...")
            
            # 1. 기상 데이터 로드
            weather_data = self.load_real_weather_data(crop)
            if weather_data.empty:
                logger.warning(f"{crop}: 기상 데이터 없음")
                continue
            
            # 2. 선물 가격 데이터 수집
            price_data = self.get_daily_futures_data(crop)
            if price_data.empty:
                logger.warning(f"{crop}: 선물 가격 데이터 없음")
                continue
            
            # 3. 개선된 데이터 준비
            X, y, feature_names, combined_df = self.prepare_improved_data(weather_data, price_data, crop)
            if len(X) == 0:
                logger.warning(f"{crop}: 분석 데이터 없음")
                continue
            
            # 4. 개선된 모델 훈련
            result = self.train_improved_model(crop, X, y, feature_names, combined_df)
            if 'error' not in result:
                result['price_range'] = f"${result['actual_prices'].min():.2f}-${result['actual_prices'].max():.2f}"
                self.results[crop] = result
        
        return self.results
    
    def plot_improved_results(self):
        """개선된 결과 시각화"""
        if not self.results:
            print("시각화할 결과가 없습니다")
            return
        
        n_crops = len(self.results)
        fig, axes = plt.subplots(4, n_crops, figsize=(6*n_crops, 20))
        
        if n_crops == 1:
            axes = axes.reshape(4, 1)
        
        fig.suptitle('Improved Futures Price Prediction Results', fontsize=16, fontweight='bold')
        
        for idx, (crop, result) in enumerate(self.results.items()):
            # 1. 특성 중요도
            ax1 = axes[0, idx]
            importance = result['feature_importance'].head(10)
            bars = ax1.barh(range(len(importance)), importance['coefficient'])
            ax1.set_yticks(range(len(importance)))
            ax1.set_yticklabels(importance['feature'], fontsize=8)
            ax1.set_xlabel('Importance')
            ax1.set_title(f'{crop.upper()} - Feature Importance\nPrice R² = {result["price_r2"]:.3f}')
            
            # 2. 가격 예측 vs 실제 (초기값 일치됨)
            ax2 = axes[1, idx]
            dates = range(len(result['actual_prices']))
            ax2.plot(dates, result['actual_prices'], 'b-', label='Actual', alpha=0.7)
            ax2.plot(dates, result['predicted_prices'], 'r--', label='Predicted', alpha=0.7)
            ax2.set_xlabel('Days')
            ax2.set_ylabel('Price ($)')
            ax2.set_title(f'Price Prediction (Initial Match)\nAccuracy = {result["price_accuracy"]:.1%}')
            ax2.legend()
            
            # 3. 예측 vs 실제 산점도
            ax3 = axes[2, idx]
            ax3.scatter(result['actual_prices'], result['predicted_prices'], alpha=0.6)
            ax3.plot([result['actual_prices'].min(), result['actual_prices'].max()],
                    [result['actual_prices'].min(), result['actual_prices'].max()], 'r--')
            ax3.set_xlabel('Actual Price ($)')
            ax3.set_ylabel('Predicted Price ($)')
            ax3.set_title(f'Price Correlation\nR² = {result["price_r2"]:.3f}')
            
            # 4. 성능 메트릭 비교
            ax4 = axes[3, idx]
            metrics = ['Price R²', 'Return R²', 'Price Accuracy']
            values = [result['price_r2'], result['return_r2'], result['price_accuracy']]
            colors = ['blue' if v > 0 else 'red' for v in values]
            
            bars = ax4.bar(metrics, values, color=colors, alpha=0.7)
            ax4.set_ylabel('Score')
            ax4.set_title(f'Performance Metrics\nRMSE = ${result["price_rmse"]:.2f}')
            ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
            
            # 값 표시
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., 
                        height + 0.01 if height >= 0 else height - 0.05,
                        f'{value:.3f}', ha='center', va='bottom' if height >= 0 else 'top')
        
        plt.tight_layout()
        plt.savefig('improved_futures_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """메인 함수"""
    print("Improved Futures Price Prediction Analysis")
    print("=" * 60)
    print("- Initial value matching")
    print("- Return-based prediction")  
    print("- Enhanced time series features")
    
    analyzer = ImprovedFuturesAnalysis()
    results = analyzer.run_improved_analysis()
    
    if results:
        print(f"\nImproved analysis success: {len(results)} commodities")
        print("\n=== IMPROVED RESULTS ===")
        print("-" * 80)
        
        for crop, result in results.items():
            print(f"{crop.upper():>8}: Price R² = {result['price_r2']:6.3f}, "
                  f"Return R² = {result['return_r2']:6.3f}, "
                  f"RMSE = ${result['price_rmse']:5.2f}, "
                  f"Accuracy = {result['price_accuracy']:5.1%}")
        
        # 시각화
        analyzer.plot_improved_results()
        
        # 결과 저장
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        filename = f"improved_futures_analysis_{timestamp}.csv"
        
        summary_data = []
        for crop, result in results.items():
            summary_data.append({
                'Crop': crop.upper(),
                'Price_R2': result['price_r2'],
                'Return_R2': result['return_r2'],
                'Price_RMSE': result['price_rmse'],
                'Price_MAE': result['price_mae'],
                'Price_Accuracy': result['price_accuracy'],
                'N_Features': result['n_features'],
                'N_Samples': result['n_samples'],
                'Alpha': result['alpha'],
                'Price_Range': result['price_range'],
                'Model_Type': 'IMPROVED_RETURN_BASED'
            })
        
        df = pd.DataFrame(summary_data)
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"\nResults saved: {filename}")
        
    else:
        print("\nImproved analysis failed")

if __name__ == "__main__":
    main()