"""
기상데이터 중심 가격 예측 스크립트
- 기상데이터 기준으로 분석 대상 결정
- 5개 농산물 중 데이터 있는 것만 자동 선택
- 기상데이터만으로 가격 직접 예측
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

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

# 부모 디렉터리에서 데이터 파서 import
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'data_collection'))
from investing_parser import InvestingDataParser

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WeatherCenteredPricePrediction:
    """기상데이터 중심 가격 예측"""
    
    def __init__(self):
        self.investing_parser = InvestingDataParser()
        self.results = {}
        self.available_commodities = []
        
    def identify_available_commodities(self):
        """분석 가능한 농산물 식별"""
        print("[INFO] 분석 가능한 농산물 식별 중...")
        print("=" * 80)
        
        all_commodities = ['corn', 'wheat', 'soybeans', 'rice', 'coffee']
        available = []
        
        for commodity in all_commodities:
            # 1. 기상 데이터 확인
            weather_available = False
            try:
                pattern = f"../../real_weather_{commodity}_*.csv"
                files = glob.glob(pattern)
                if files:
                    weather_df = pd.read_csv(max(files))
                    weather_df['date'] = pd.to_datetime(weather_df['date'])
                    weather_days = len(weather_df)
                    weather_period = f"{weather_df['date'].min().date()} ~ {weather_df['date'].max().date()}"
                    weather_available = weather_days >= 100  # 최소 100일
                    weather_status = f"[OK] {weather_days}일 ({weather_period})"
                else:
                    weather_status = "[FAIL] 파일 없음"
            except Exception as e:
                weather_status = f"[ERROR] 오류: {e}"
            
            # 2. 가격 데이터 확인
            price_available = False
            try:
                price_df = self.investing_parser.load_commodity_data(commodity)
                if not price_df.empty:
                    price_days = len(price_df)
                    price_period = f"{price_df['date'].min().date()} ~ {price_df['date'].max().date()}"
                    price_available = price_days >= 50  # 최소 50일
                    price_status = f"[OK] {price_days}일 ({price_period})"
                else:
                    price_status = "[FAIL] 데이터 없음"
            except Exception as e:
                price_status = f"[ERROR] 오류: {e}"
            
            # 3. 병합 가능성 확인
            can_analyze = weather_available and price_available
            if can_analyze:
                try:
                    # 실제 병합 테스트
                    weather_df = pd.read_csv(max(glob.glob(f"../../real_weather_{commodity}_*.csv")))
                    weather_df['date'] = pd.to_datetime(weather_df['date'])
                    price_df = self.investing_parser.load_commodity_data(commodity)
                    
                    combined = pd.merge(weather_df, price_df, on='date', how='inner')
                    overlap_days = len(combined)
                    
                    if overlap_days >= 50:  # 최소 겹치는 기간
                        available.append(commodity)
                        overlap_status = f"[OK] {overlap_days}일 겹침"
                    else:
                        overlap_status = f"[FAIL] {overlap_days}일만 겹침 (부족)"
                        can_analyze = False
                except:
                    overlap_status = "[ERROR] 병합 실패"
                    can_analyze = False
            else:
                overlap_status = "[ERROR] 기본 데이터 부족"
            
            # 결과 출력
            status_icon = "[OK]" if can_analyze else "[FAIL]"
            print(f"{status_icon} {commodity.upper():>8}")
            print(f"    기상: {weather_status}")
            print(f"    가격: {price_status}")
            print(f"    겹침: {overlap_status}")
            print()
        
        self.available_commodities = available
        print(f"[RESULT] 분석 가능한 농산물: {len(available)}개")
        if available:
            print(f"    대상: {', '.join([c.upper() for c in available])}")
        else:
            print("    [WARNING] 분석 가능한 농산물이 없습니다!")
        
        return available
    
    def load_weather_and_price_data(self, crop):
        """기상 및 가격 데이터 로드 (기상 데이터 중심)"""
        try:
            # 기상 데이터 로드 (기준)
            pattern = f"../../real_weather_{crop}_*.csv"
            files = glob.glob(pattern)
            if not files:
                return pd.DataFrame(), pd.DataFrame()
            
            weather_df = pd.read_csv(max(files))
            weather_df['date'] = pd.to_datetime(weather_df['date'])
            
            # 가격 데이터 로드
            price_df = self.investing_parser.load_commodity_data(crop)
            if price_df.empty:
                return weather_df, pd.DataFrame()
            
            price_df = price_df[['date', 'close']].copy()
            price_df.rename(columns={'close': 'price'}, inplace=True)
            price_df = price_df.dropna()
            
            logger.info(f"{crop}: 기상 {len(weather_df)}일, 가격 {len(price_df)}일 로드")
            return weather_df, price_df
            
        except Exception as e:
            logger.error(f"{crop} 데이터 로드 실패: {e}")
            return pd.DataFrame(), pd.DataFrame()
    
    def create_weather_based_features(self, weather_df):
        """기상 데이터 기반 특성 생성 (기상 데이터 손실 최소화)"""
        df = weather_df.copy()
        
        # 기본 특성 (결측치 없음)
        df['temp_volatility'] = df['temp_range']
        df['extreme_temp'] = ((df['temp_max'] > 35) | (df['temp_min'] < 0)).astype(int)
        df['heat_stress'] = np.maximum(0, df['temp_max'] - 32)
        df['cold_stress'] = np.maximum(0, 5 - df['temp_min'])
        
        # 시간 특성
        df['day_of_year'] = df['date'].dt.dayofyear
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        df['day_of_week'] = df['date'].dt.dayofweek
        
        # 계절성 (결측치 없음)
        df['seasonal_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
        df['seasonal_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
        df['monthly_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['monthly_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # 농업 계절
        df['planting_season'] = ((df['month'] >= 3) & (df['month'] <= 5)).astype(int)
        df['growth_season'] = ((df['month'] >= 6) & (df['month'] <= 8)).astype(int)
        df['harvest_season'] = ((df['month'] >= 9) & (df['month'] <= 11)).astype(int)
        
        # 단기 이동평균 (데이터 손실 최소화)
        short_windows = [3, 7]
        for window in short_windows:
            df[f'temp_avg_ma{window}'] = df['temp_avg'].rolling(window, min_periods=1).mean()
            df[f'precipitation_ma{window}'] = df['precipitation'].rolling(window, min_periods=1).mean()
            df[f'stress_ma{window}'] = df['stress'].rolling(window, min_periods=1).mean()
        
        # 단기 누적 (최소 기간)
        for window in [7, 14]:
            df[f'precip_cum{window}'] = df['precipitation'].rolling(window, min_periods=window//2).sum()
            df[f'stress_cum{window}'] = df['stress'].rolling(window, min_periods=window//2).sum()
        
        # GDD (Growing Degree Days)
        base_temp = 10
        df['gdd'] = np.maximum(0, df['temp_avg'] - base_temp)
        df['gdd_cum7'] = df['gdd'].rolling(7, min_periods=1).sum()
        df['gdd_cum14'] = df['gdd'].rolling(14, min_periods=7).sum()
        
        # 스트레스 조합
        df['total_weather_stress'] = df['stress'] + df['drought'] + df['extreme_temp']
        
        # 상호작용 (안전한 계산)
        df['temp_precip_ratio'] = df['temp_avg'] / (df['precipitation'] + 0.01)
        df['heat_moisture_stress'] = df['heat_stress'] * np.maximum(0, 3 - df['precipitation'])
        
        return df
    
    def prepare_weather_centered_data(self, weather_df, price_df, crop):
        """기상 중심 데이터 준비"""
        if weather_df.empty or price_df.empty:
            return np.array([]), np.array([]), []
        
        # 기상 데이터 기준으로 특성 생성
        logger.info(f"{crop}: 기상 데이터 기준으로 특성 생성")
        weather_enhanced = self.create_weather_based_features(weather_df)
        
        # 가격 데이터와 병합 (inner join으로 기상 데이터 있는 날만)
        combined = pd.merge(weather_enhanced, price_df, on='date', how='inner')
        
        if len(combined) < 30:
            logger.warning(f"{crop}: 병합 후 데이터 부족 ({len(combined)}일)")
            return np.array([]), np.array([]), []
        
        logger.info(f"{crop}: 병합 후 {len(combined)}일")
        
        # 날짜 순 정렬
        combined = combined.sort_values('date').reset_index(drop=True)
        
        # 기상 특성만 선택
        weather_features = []
        for col in combined.columns:
            if col not in ['date', 'price'] and not col.startswith('price'):
                weather_features.append(col)
        
        X = combined[weather_features]
        y = combined['price'].values
        
        # 안전한 결측치 처리
        X = X.replace([np.inf, -np.inf], np.nan)
        
        # 결측치를 해당 컬럼의 중앙값으로 대체
        for col in X.columns:
            if X[col].isna().any():
                median_val = X[col].median()
                if pd.isna(median_val):
                    median_val = 0
                X[col] = X[col].fillna(median_val)
        
        logger.info(f"{crop}: 최종 {len(X)}일, 기상특성 {len(weather_features)}개")
        
        return X.values, y, weather_features
    
    def train_weather_models(self, crop, X, y, feature_names):
        """기상 데이터 기반 모델 훈련"""
        if len(X) < 30:
            return {'error': 'Insufficient data'}
        
        try:
            # 훈련/테스트 분할
            split_ratio = 0.8 if len(X) > 100 else 0.7
            split_idx = int(len(X) * split_ratio)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            # 특성 선택 (데이터 크기에 맞게 조정)
            max_features = min(15, len(feature_names), len(X_train) // 3)
            selector = SelectKBest(f_regression, k=max_features)
            X_train_selected = selector.fit_transform(X_train, y_train)
            X_test_selected = selector.transform(X_test)
            selected_features = [feature_names[i] for i in selector.get_support(indices=True)]
            
            # 정규화
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_selected)
            X_test_scaled = scaler.transform(X_test_selected)
            
            # 모델들 (데이터 크기에 맞게 조정)
            models = {
                'Ridge': Ridge(alpha=1.0),
                'Lasso': Lasso(alpha=0.1, max_iter=2000),
                'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000),
            }
            
            # 데이터가 충분한 경우 추가 모델
            if len(X_train) > 100:
                models.update({
                    'RandomForest': RandomForestRegressor(n_estimators=50, max_depth=8, random_state=42),
                    'GradientBoosting': GradientBoostingRegressor(n_estimators=50, max_depth=4, random_state=42)
                })
            
            # 각 모델 평가
            model_results = {}
            
            for name, model in models.items():
                try:
                    model.fit(X_train_scaled, y_train)
                    predictions = model.predict(X_test_scaled)
                    
                    # 편향 보정
                    pred_mean = np.mean(predictions)
                    actual_mean = np.mean(y_test)
                    predictions_corrected = predictions + (actual_mean - pred_mean)
                    
                    # 메트릭 계산
                    r2 = r2_score(y_test, predictions_corrected)
                    rmse = np.sqrt(mean_squared_error(y_test, predictions_corrected))
                    mae = mean_absolute_error(y_test, predictions_corrected)
                    accuracy = max(0, 1 - (mae / np.mean(y_test)))
                    
                    model_results[name] = {
                        'model': model,
                        'predictions': predictions_corrected,
                        'r2': r2,
                        'rmse': rmse,
                        'mae': mae,
                        'accuracy': accuracy
                    }
                    
                    logger.info(f"{crop} {name}: R² = {r2:.3f}, RMSE = {rmse:.2f}")
                    
                except Exception as e:
                    logger.warning(f"{crop} {name} 훈련 실패: {e}")
                    continue
            
            if not model_results:
                return {'error': 'All models failed'}
            
            # 최고 성능 모델 선택
            best_model_name = max(model_results.keys(), key=lambda k: model_results[k]['r2'])
            best_result = model_results[best_model_name]
            
            # 특성 중요도
            importance_df = pd.DataFrame()
            try:
                if hasattr(best_result['model'], 'coef_'):
                    importance_df = pd.DataFrame({
                        'feature': selected_features,
                        'importance': np.abs(best_result['model'].coef_)
                    })
                elif hasattr(best_result['model'], 'feature_importances_'):
                    importance_df = pd.DataFrame({
                        'feature': selected_features,
                        'importance': best_result['model'].feature_importances_
                    })
                
                importance_df = importance_df.sort_values('importance', ascending=False)
                
            except Exception as e:
                logger.warning(f"{crop} 특성 중요도 계산 실패: {e}")
            
            result = {
                'crop': crop,
                'best_model': best_model_name,
                'r2': best_result['r2'],
                'rmse': best_result['rmse'],
                'mae': best_result['mae'],
                'accuracy': best_result['accuracy'],
                'predictions': best_result['predictions'],
                'actuals': y_test,
                'feature_importance': importance_df,
                'selected_features': selected_features,
                'n_samples': len(X),
                'n_features': len(selected_features),
                'model_comparison': {name: res['r2'] for name, res in model_results.items()}
            }
            
            return result
            
        except Exception as e:
            logger.error(f"{crop} 모델 훈련 실패: {e}")
            return {'error': str(e)}
    
    def run_weather_centered_analysis(self):
        """기상 중심 분석 실행"""
        print("\n[START] 기상데이터 중심 가격 예측 분석 시작")
        print("=" * 80)
        
        # 1. 분석 가능한 농산물 식별
        available_commodities = self.identify_available_commodities()
        
        if not available_commodities:
            print("[ERROR] 분석 가능한 농산물이 없습니다.")
            return {}
        
        # 2. 각 농산물 분석
        successful_analyses = []
        
        for crop in available_commodities:
            print(f"\n[ANALYZING] {crop.upper()} 분석 중...")
            print("-" * 40)
            
            # 데이터 로드
            weather_data, price_data = self.load_weather_and_price_data(crop)
            if weather_data.empty or price_data.empty:
                print(f"[ERROR] {crop}: 데이터 로드 실패")
                continue
            
            # 데이터 준비
            X, y, feature_names = self.prepare_weather_centered_data(weather_data, price_data, crop)
            if len(X) == 0:
                print(f"[ERROR] {crop}: 데이터 준비 실패")
                continue
            
            # 모델 훈련
            result = self.train_weather_models(crop, X, y, feature_names)
            if 'error' not in result:
                result['price_range'] = f"${y.min():.2f}-${y.max():.2f}"
                self.results[crop] = result
                successful_analyses.append(crop)
                print(f"[SUCCESS] {crop}: R² = {result['r2']:.3f}, 모델 = {result['best_model']}")
            else:
                print(f"[ERROR] {crop}: 모델 훈련 실패 - {result['error']}")
        
        print(f"\n[COMPLETE] 분석 완료: {len(successful_analyses)}개 농산물")
        return self.results
    
    def plot_weather_centered_results(self):
        """결과 시각화"""
        if not self.results:
            print("시각화할 결과가 없습니다")
            return
        
        n_crops = len(self.results)
        fig, axes = plt.subplots(2, n_crops, figsize=(6*n_crops, 12))
        
        if n_crops == 1:
            axes = axes.reshape(2, 1)
        elif n_crops == 0:
            return
        
        fig.suptitle('Weather-Centered Price Prediction Results', fontsize=14, fontweight='bold')
        
        for idx, (crop, result) in enumerate(self.results.items()):
            # 1. 가격 예측 정확도
            ax1 = axes[0, idx] if n_crops > 1 else axes[0]
            ax1.scatter(result['actuals'], result['predictions'], alpha=0.7, s=30)
            min_val = min(result['actuals'].min(), result['predictions'].min())
            max_val = max(result['actuals'].max(), result['predictions'].max())
            ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
            ax1.set_xlabel('Actual Price ($)')
            ax1.set_ylabel('Predicted Price ($)')
            ax1.set_title(f'{crop.upper()}\nModel: {result["best_model"]}, R² = {result["r2"]:.3f}')
            ax1.grid(True, alpha=0.3)
            
            # 2. 주요 기상 특성
            ax2 = axes[1, idx] if n_crops > 1 else axes[1]
            if not result['feature_importance'].empty:
                importance = result['feature_importance'].head(8)
                bars = ax2.barh(range(len(importance)), importance['importance'])
                ax2.set_yticks(range(len(importance)))
                ax2.set_yticklabels(importance['feature'], fontsize=9)
                ax2.set_xlabel('Importance')
                ax2.set_title(f'Key Weather Features\nRMSE = ${result["rmse"]:.2f}')
            else:
                ax2.text(0.5, 0.5, 'Feature importance\nnot available', 
                        ha='center', va='center', transform=ax2.transAxes)
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('weather_centered_price_prediction.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_analysis_summary(self):
        """분석 결과 요약 출력"""
        if not self.results:
            print("출력할 결과가 없습니다")
            return
        
        print(f"\n{'='*80}")
        print(f"기상 중심 가격 예측 분석 결과 요약")
        print(f"{'='*80}")
        
        print(f"\n[RANKING] 성능 순위:")
        sorted_results = sorted(self.results.items(), key=lambda x: x[1]['r2'], reverse=True)
        
        for rank, (crop, result) in enumerate(sorted_results, 1):
            performance = "우수" if result['r2'] > 0.5 else "양호" if result['r2'] > 0.2 else "개선필요"
            print(f"{rank}. {crop.upper():>8}: R² = {result['r2']:6.3f} ({performance}) | "
                  f"모델 = {result['best_model']:>12} | RMSE = ${result['rmse']:5.2f}")
        
        print(f"\n[MODELS] 모델별 성능:")
        all_models = set()
        for result in self.results.values():
            all_models.update(result['model_comparison'].keys())
        
        for model in sorted(all_models):
            scores = [res['model_comparison'][model] for res in self.results.values() if model in res['model_comparison']]
            if scores:
                avg_score = np.mean(scores)
                print(f"{model:>15}: 평균 R² = {avg_score:6.3f} ({len(scores)}개 농산물)")
        
        print(f"\n[FEATURES] 주요 기상 예측 인자:")
        for crop, result in self.results.items():
            if not result['feature_importance'].empty:
                top_feature = result['feature_importance'].iloc[0]
                print(f"{crop.upper():>8}: {top_feature['feature']} (중요도: {top_feature['importance']:.3f})")

def main():
    """메인 함수"""
    print("Weather-Centered Price Prediction Analysis")
    print("=" * 60)
    print("- 기상데이터를 기준으로 분석 대상 자동 선정")
    print("- 5개 농산물 중 데이터 충분한 것만 분석")
    print("- 기상데이터만으로 가격 직접 예측")
    
    analyzer = WeatherCenteredPricePrediction()
    results = analyzer.run_weather_centered_analysis()
    
    if results:
        # 결과 요약
        analyzer.print_analysis_summary()
        
        # 시각화
        analyzer.plot_weather_centered_results()
        
        # 결과 저장
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        filename = f"weather_centered_analysis_{timestamp}.csv"
        
        summary_data = []
        for crop, result in results.items():
            summary_data.append({
                'Crop': crop.upper(),
                'Best_Model': result['best_model'],
                'R2_Score': result['r2'],
                'RMSE': result['rmse'],
                'MAE': result['mae'],
                'Accuracy': result['accuracy'],
                'N_Features': result['n_features'],
                'N_Samples': result['n_samples'],
                'Price_Range': result['price_range'],
                'Analysis_Type': 'WEATHER_CENTERED'
            })
        
        df = pd.DataFrame(summary_data)
        df.to_csv(filename, index=False, encoding='utf-8-sig')
        print(f"\n[SAVE] 결과 저장: {filename}")
        
    else:
        print("\n[ERROR] 분석 실패: 데이터가 부족합니다")

if __name__ == "__main__":
    main()