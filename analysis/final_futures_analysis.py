"""
최종 개선된 선물 가격 예측 모델
1. 3일 변화율 예측 (노이즈 감소)
2. 특성 선택 강화
3. 초기값 일치
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import logging
import warnings
import glob
import sys
import os

from sklearn.linear_model import Ridge
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

# 부모 디렉터리에서 데이터 파서 import
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'data_collection'))
from investing_parser import InvestingDataParser

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinalFuturesAnalysis:
    """최종 개선된 선물 가격 예측 모델"""
    
    def __init__(self):
        self.investing_parser = InvestingDataParser()
        self.results = {}
        
    def load_real_weather_data(self, crop):
        """저장된 실제 기상 데이터 로드"""
        try:
            pattern = f"../../real_weather_{crop}_*.csv"
            files = glob.glob(pattern)
            
            if not files:
                logger.error(f"{crop}: 기상 데이터 파일을 찾을 수 없습니다")
                return pd.DataFrame()
            
            latest_file = max(files)
            logger.info(f"{crop}: {latest_file} 로드")
            
            df = pd.read_csv(latest_file)
            df['date'] = pd.to_datetime(df['date'])
            
            logger.info(f"{crop}: 기상 데이터 {len(df)}일 로드됨")
            return df
            
        except Exception as e:
            logger.error(f"{crop} 기상 데이터 로드 실패: {e}")
            return pd.DataFrame()
    
    def get_daily_futures_data(self, crop):
        """일별 선물 가격 데이터 수집"""
        try:
            logger.info(f"{crop} 선물 데이터 수집 중...")
            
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
    
    def prepare_final_data(self, weather_df, price_df, crop):
        """최종 개선된 데이터 준비"""
        if weather_df.empty or price_df.empty:
            return np.array([]), np.array([]), [], pd.DataFrame()
        
        logger.info(f"{crop}: 기상 데이터 {len(weather_df)}일, 선물 가격 데이터 {len(price_df)}일")
        
        # 날짜를 기준으로 병합
        combined = pd.merge(weather_df, price_df, on='date', how='inner')
        
        if len(combined) < 60:
            logger.warning(f"{crop}: 공통 기간 부족 ({len(combined)}일)")
            return np.array([]), np.array([]), [], pd.DataFrame()
        
        logger.info(f"{crop}: 공통 기간 {len(combined)}일")
        
        # 날짜 순 정렬
        combined = combined.sort_values('date').reset_index(drop=True)
        
        # 핵심 기상 특성만 선택 (과적합 방지)
        combined['temp_volatility'] = combined['temp_range']
        combined['extreme_temp'] = ((combined['temp_max'] > 35) | (combined['temp_min'] < 0)).astype(int)
        combined['seasonal_factor'] = np.sin(2 * np.pi * combined['date'].dt.dayofyear / 365)
        combined['month'] = combined['date'].dt.month
        combined['day_of_year'] = combined['date'].dt.dayofyear
        
        # 계절별 구분
        combined['growth_season'] = ((combined['month'] >= 4) & (combined['month'] <= 9)).astype(int)
        combined['harvest_season'] = ((combined['month'] >= 9) & (combined['month'] <= 11)).astype(int)
        
        # 핵심 지연 효과만 (1, 7일)
        for lag in [1, 7]:
            combined[f'temp_avg_lag{lag}'] = combined['temp_avg'].shift(lag)
            combined[f'precipitation_lag{lag}'] = combined['precipitation'].shift(lag)
            combined[f'stress_lag{lag}'] = combined['stress'].shift(lag)
        
        # 기상 이동평균 (스무딩)
        combined['temp_avg_ma7'] = combined['temp_avg'].rolling(7).mean()
        combined['precipitation_ma7'] = combined['precipitation'].rolling(7).mean()
        
        # 가격 기술적 지표 (간단한 것만)
        combined['price_ma5'] = combined['price'].rolling(5).mean()
        combined['price_ma20'] = combined['price'].rolling(20).mean()
        combined['price_volatility'] = combined['price'].rolling(5).std()
        
        # 결측치 제거
        combined = combined.dropna()
        
        if len(combined) < 30:
            logger.warning(f"{crop}: 특성 생성 후 데이터 부족 ({len(combined)}일)")
            return np.array([]), np.array([]), [], pd.DataFrame()
        
        # 핵심 특성만 선택 (15개 이하로 제한)
        feature_cols = [
            # 핵심 기상 특성
            'temp_avg', 'temp_max', 'temp_min', 'temp_volatility',
            'precipitation', 'windspeed', 'stress', 'extreme_temp',
            
            # 시간 특성
            'seasonal_factor', 'growth_season', 'harvest_season',
            
            # 지연 효과 (핵심만)
            'temp_avg_lag1', 'precipitation_lag7', 'stress_lag7',
            
            # 이동평균
            'temp_avg_ma7'
        ]
        
        # 사용 가능한 특성만 선택
        available_features = [col for col in feature_cols if col in combined.columns]
        
        X = combined[available_features].fillna(combined[available_features].mean())
        
        # 타겟: 3일 후 가격 변화율 (노이즈 감소)
        combined['return_3d'] = combined['price'].shift(-3) / combined['price'] - 1
        y = combined['return_3d'].dropna().values
        
        # X도 동일하게 맞춤
        X = X.iloc[:-3]  # 마지막 3행 제거
        
        logger.info(f"{crop}: 최종 {len(X)}일, 특성 {len(available_features)}개")
        
        return X.values, y, available_features, combined.iloc[:-3]
    
    def train_final_model(self, crop, X, y, feature_names, combined_df):
        """최종 모델 훈련"""
        if len(X) < 30:
            return {'error': 'Insufficient data'}
        
        try:
            # 특성 선택 (상위 10개만)
            selector = SelectKBest(f_regression, k=min(10, len(feature_names)))
            X_selected = selector.fit_transform(X, y)
            selected_features = [feature_names[i] for i in selector.get_support(indices=True)]
            
            logger.info(f"{crop}: 선택된 특성 {len(selected_features)}개")
            
            # 시계열 교차 검증
            tscv = TimeSeriesSplit(n_splits=3)
            
            # Alpha 튜닝
            alphas = [0.1, 1.0, 10.0, 100.0]
            best_alpha = 1.0
            best_score = -np.inf
            
            for alpha in alphas:
                scores = []
                for train_idx, val_idx in tscv.split(X_selected):
                    X_train_fold, X_val_fold = X_selected[train_idx], X_selected[val_idx]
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
            
            # 최종 모델 훈련 (70/30 분할)
            split_idx = int(len(X_selected) * 0.7)
            X_train, X_test = X_selected[:split_idx], X_selected[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            model = Ridge(alpha=best_alpha)
            model.fit(X_train_scaled, y_train)
            predicted_returns = model.predict(X_test_scaled)
            
            # 3일 변화율을 가격으로 변환
            test_start_idx = split_idx + 3  # 3일 후 가격
            if test_start_idx + len(y_test) > len(combined_df):
                # 범위 조정
                available_length = len(combined_df) - test_start_idx
                y_test = y_test[:available_length]
                predicted_returns = predicted_returns[:available_length]
            
            initial_prices = combined_df['price'].iloc[split_idx:split_idx+len(y_test)].values
            actual_prices = combined_df['price'].iloc[test_start_idx:test_start_idx+len(y_test)].values
            
            # 예측 가격 계산
            predicted_prices = initial_prices * (1 + predicted_returns)
            
            # 메트릭 계산
            price_r2 = r2_score(actual_prices, predicted_prices)
            return_r2 = r2_score(y_test, predicted_returns)
            price_rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
            price_mae = mean_absolute_error(actual_prices, predicted_prices)
            price_accuracy = 1 - (price_mae / np.mean(actual_prices))
            
            # 특성 중요도
            importance_df = pd.DataFrame({
                'feature': selected_features,
                'coefficient': np.abs(model.coef_)
            }).sort_values('coefficient', ascending=False)
            
            result = {
                'crop': crop,
                'price_r2': price_r2,
                'return_r2': return_r2,
                'price_rmse': price_rmse,
                'price_mae': price_mae,
                'price_accuracy': price_accuracy,
                'predicted_prices': predicted_prices,
                'actual_prices': actual_prices,
                'predicted_returns': predicted_returns,
                'actual_returns': y_test,
                'feature_importance': importance_df,
                'selected_features': selected_features,
                'n_samples': len(X_selected),
                'n_features': len(selected_features),
                'alpha': best_alpha,
                'cv_score': best_score
            }
            
            logger.info(f"{crop}: Price R² = {price_r2:.3f}, Return R² = {return_r2:.3f}, RMSE = ${price_rmse:.2f}")
            return result
            
        except Exception as e:
            logger.error(f"{crop} 최종 모델 훈련 실패: {e}")
            return {'error': str(e)}
    
    def run_final_analysis(self):
        """최종 분석 실행"""
        logger.info("최종 선물 가격 예측 분석 시작")
        
        commodities = ['corn', 'wheat']
        
        for crop in commodities:
            logger.info(f"\n{crop.upper()} 최종 분석...")
            
            # 1. 기상 데이터 로드
            weather_data = self.load_real_weather_data(crop)
            if weather_data.empty:
                continue
            
            # 2. 선물 가격 데이터 수집
            price_data = self.get_daily_futures_data(crop)
            if price_data.empty:
                continue
            
            # 3. 최종 데이터 준비
            X, y, feature_names, combined_df = self.prepare_final_data(weather_data, price_data, crop)
            if len(X) == 0:
                continue
            
            # 4. 최종 모델 훈련
            result = self.train_final_model(crop, X, y, feature_names, combined_df)
            if 'error' not in result:
                self.results[crop] = result
        
        return self.results
    
    def plot_final_results(self):
        """최종 결과 시각화"""
        if not self.results:
            print("시각화할 결과가 없습니다")
            return
        
        n_crops = len(self.results)
        fig, axes = plt.subplots(2, n_crops, figsize=(8*n_crops, 12))
        
        if n_crops == 1:
            axes = axes.reshape(2, 1)
        
        fig.suptitle('Final Futures Price Prediction Results', fontsize=16, fontweight='bold')
        
        for idx, (crop, result) in enumerate(self.results.items()):
            # 1. 가격 예측 시계열
            ax1 = axes[0, idx]
            dates = range(len(result['actual_prices']))
            ax1.plot(dates, result['actual_prices'], 'b-', label='Actual', alpha=0.8, linewidth=2)
            ax1.plot(dates, result['predicted_prices'], 'r--', label='Predicted', alpha=0.8, linewidth=2)
            ax1.set_xlabel('Days (3-day ahead prediction)')
            ax1.set_ylabel('Price ($)')
            ax1.set_title(f'{crop.upper()} - Price Prediction\nR² = {result["price_r2"]:.3f}, Accuracy = {result["price_accuracy"]:.1%}')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. 특성 중요도
            ax2 = axes[1, idx]
            importance = result['feature_importance'].head(8)
            bars = ax2.barh(range(len(importance)), importance['coefficient'])
            ax2.set_yticks(range(len(importance)))
            ax2.set_yticklabels(importance['feature'], fontsize=10)
            ax2.set_xlabel('Feature Importance')
            ax2.set_title(f'Top Features (Total: {result["n_features"]})\nCV Score = {result["cv_score"]:.3f}')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('final_futures_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """메인 함수"""
    print("Final Futures Price Prediction Analysis")
    print("=" * 60)
    print("- 3-day return prediction (noise reduction)")
    print("- Feature selection (top 10)")
    print("- Initial value matching")
    
    analyzer = FinalFuturesAnalysis()
    results = analyzer.run_final_analysis()
    
    if results:
        print(f"\nFinal analysis success: {len(results)} commodities")
        print("\n=== FINAL RESULTS ===")
        print("-" * 80)
        
        for crop, result in results.items():
            print(f"{crop.upper():>8}: Price R² = {result['price_r2']:6.3f}, "
                  f"Return R² = {result['return_r2']:6.3f}, "
                  f"RMSE = ${result['price_rmse']:5.2f}, "
                  f"Accuracy = {result['price_accuracy']:5.1%}, "
                  f"Features = {result['n_features']}")
        
        # 시각화
        analyzer.plot_final_results()
        
        print(f"\n=== 주요 특성 (옥수수) ===")
        if 'corn' in results:
            corn_features = results['corn']['feature_importance'].head(5)
            for _, row in corn_features.iterrows():
                print(f"  {row['feature']}: {row['coefficient']:.3f}")
        
    else:
        print("\nFinal analysis failed")

if __name__ == "__main__":
    main()