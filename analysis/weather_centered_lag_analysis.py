"""
기상데이터 중심 N일 지연 상관관계 분석
- 기상데이터 기준으로 분석 대상 결정
- 과거 N일 기상데이터와 오늘 가격의 상관관계
- 5개 농산물 중 데이터 있는 것만 자동 선택
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging
import warnings
import glob
import sys
import os
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

# 부모 디렉터리에서 데이터 파서 import
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from investing_parser import InvestingDataParser

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WeatherCenteredLagAnalysis:
    """기상데이터 중심 N일 지연 상관관계 분석"""
    
    def __init__(self):
        self.investing_parser = InvestingDataParser()
        self.results = {}
        self.available_commodities = []
        
    def identify_available_commodities(self):
        """분석 가능한 농산물 식별"""
        print("[INFO] N일 지연 분석 가능한 농산물 식별")
        print("=" * 80)
        
        all_commodities = ['corn', 'wheat', 'soybeans', 'rice', 'coffee']
        available = []
        
        for commodity in all_commodities:
            # 기상 데이터 확인
            try:
                pattern = f"../data/raw/real_weather_{commodity}_*.csv"
                files = glob.glob(pattern)
                if files:
                    weather_df = pd.read_csv(max(files))
                    weather_df['date'] = pd.to_datetime(weather_df['date'])
                    weather_days = len(weather_df)
                    weather_status = f"[OK] {weather_days}일"
                else:
                    weather_status = "[FAIL] 없음"
                    weather_days = 0
            except:
                weather_status = "[ERROR] 오류"
                weather_days = 0
            
            # 가격 데이터 확인
            try:
                price_df = self.investing_parser.load_commodity_data(commodity)
                if not price_df.empty:
                    price_days = len(price_df)
                    price_status = f"[OK] {price_days}일"
                else:
                    price_status = "[FAIL] 없음"
                    price_days = 0
            except:
                price_status = "[ERROR] 오류"
                price_days = 0
            
            # 분석 가능성 판단 (최소 60일 필요 - 30일 lag + 30일 분석)
            if weather_days >= 60 and price_days >= 30:
                try:
                    # 실제 겹치는 기간 확인
                    combined = pd.merge(weather_df, price_df[['date', 'close']], on='date', how='inner')
                    overlap_days = len(combined)
                    
                    if overlap_days >= 60:
                        available.append(commodity)
                        analysis_status = f"[OK] {overlap_days}일 분석가능"
                    else:
                        analysis_status = f"[FAIL] {overlap_days}일만 겹침"
                except:
                    analysis_status = "[ERROR] 병합실패"
            else:
                analysis_status = "[ERROR] 데이터부족"
            
            print(f"{commodity.upper():>8}: 기상{weather_status} | 가격{price_status} | {analysis_status}")
        
        self.available_commodities = available
        print(f"\n[RESULT] N일 지연 분석 가능: {len(available)}개 농산물")
        if available:
            print(f"대상: {', '.join([c.upper() for c in available])}")
        
        return available
    
    def load_data_for_lag_analysis(self, crop):
        """지연 분석용 데이터 로드"""
        try:
            # 기상 데이터 (기준)
            pattern = f"../data/raw/real_weather_{crop}_*.csv"
            files = glob.glob(pattern)
            if not files:
                return pd.DataFrame(), pd.DataFrame()
            
            weather_df = pd.read_csv(max(files))
            weather_df['date'] = pd.to_datetime(weather_df['date'])
            
            # 가격 데이터
            price_df = self.investing_parser.load_commodity_data(crop)
            if price_df.empty:
                return weather_df, pd.DataFrame()
            
            price_df = price_df[['date', 'close']].copy()
            price_df.rename(columns={'close': 'price'}, inplace=True)
            price_df = price_df.dropna()
            
            return weather_df, price_df
            
        except Exception as e:
            logger.error(f"{crop} 데이터 로드 실패: {e}")
            return pd.DataFrame(), pd.DataFrame()
    
    def calculate_weather_lag_correlations(self, weather_df, price_df, crop, max_lag=30):
        """기상 변수별 N일 지연 상관관계 계산"""
        if weather_df.empty or price_df.empty:
            return {}
        
        # 날짜 기준 병합 (기상 데이터 기준)
        combined = pd.merge(weather_df, price_df, on='date', how='inner')
        combined = combined.sort_values('date').reset_index(drop=True)
        
        if len(combined) < max_lag + 30:
            logger.warning(f"{crop}: 지연 분석용 데이터 부족 ({len(combined)}일)")
            return {}
        
        logger.info(f"{crop}: 지연 분석 대상 {len(combined)}일")
        
        # 주요 기상 변수
        weather_vars = []
        for var in ['temp_avg', 'temp_max', 'temp_min', 'temp_range', 'precipitation', 'windspeed', 'stress', 'drought']:
            if var in combined.columns and not combined[var].isna().all():
                weather_vars.append(var)
        
        lag_correlations = {}
        
        for var in weather_vars:
            var_correlations = {}
            
            for lag in range(0, max_lag + 1):
                try:
                    # lag일 전 기상데이터와 오늘 가격
                    if lag == 0:
                        weather_values = combined[var].values
                        price_values = combined['price'].values
                    else:
                        if len(combined) <= lag:
                            continue
                        weather_values = combined[var].iloc[:-lag].values
                        price_values = combined['price'].iloc[lag:].values
                    
                    # 결측치 제거
                    valid_indices = ~(pd.isna(weather_values) | pd.isna(price_values))
                    weather_clean = weather_values[valid_indices]
                    price_clean = price_values[valid_indices]
                    
                    if len(weather_clean) < 20:  # 최소 데이터 수
                        continue
                    
                    # 상관관계 계산
                    corr_pearson, p_pearson = pearsonr(weather_clean, price_clean)
                    
                    # 비선형 관계도 포착
                    corr_spearman, p_spearman = spearmanr(weather_clean, price_clean)
                    
                    var_correlations[lag] = {
                        'pearson_corr': corr_pearson,
                        'pearson_p': p_pearson,
                        'spearman_corr': corr_spearman,
                        'spearman_p': p_spearman,
                        'n_samples': len(weather_clean)
                    }
                    
                except Exception as e:
                    continue
            
            if var_correlations:
                lag_correlations[var] = var_correlations
        
        logger.info(f"{crop}: {len(lag_correlations)}개 기상변수 지연분석 완료")
        return lag_correlations
    
    def find_optimal_weather_lags(self, lag_correlations, crop):
        """기상변수별 최적 지연 기간 탐색"""
        optimal_lags = {}
        
        for var, correlations in lag_correlations.items():
            if not correlations:
                continue
            
            # 절댓값 기준 최고 상관관계
            best_lag = max(correlations.keys(), 
                          key=lambda k: abs(correlations[k]['pearson_corr']))
            
            best_corr = correlations[best_lag]['pearson_corr']
            best_p = correlations[best_lag]['pearson_p']
            
            # 통계적 유의성 (p < 0.05)
            is_significant = best_p < 0.05
            
            # 상관관계 강도 분류
            abs_corr = abs(best_corr)
            if abs_corr > 0.7:
                strength = 'Very Strong'
            elif abs_corr > 0.5:
                strength = 'Strong'
            elif abs_corr > 0.3:
                strength = 'Moderate'
            elif abs_corr > 0.1:
                strength = 'Weak'
            else:
                strength = 'Very Weak'
            
            optimal_lags[var] = {
                'best_lag': best_lag,
                'correlation': best_corr,
                'p_value': best_p,
                'significant': is_significant,
                'strength': strength,
                'direction': 'Positive' if best_corr > 0 else 'Negative'
            }
        
        return optimal_lags
    
    def analyze_cumulative_weather_effects(self, weather_df, price_df, crop):
        """누적 기상 효과 분석"""
        combined = pd.merge(weather_df, price_df, on='date', how='inner')
        combined = combined.sort_values('date').reset_index(drop=True)
        
        if len(combined) < 50:
            return {}
        
        # 주요 기상 변수
        weather_vars = []
        for var in ['temp_avg', 'precipitation', 'stress']:
            if var in combined.columns and not combined[var].isna().all():
                weather_vars.append(var)
        
        cumulative_effects = {}
        
        for var in weather_vars:
            var_effects = {}
            
            for window in [3, 7, 14, 21, 30]:
                try:
                    # N일간 이동평균
                    combined[f'{var}_ma{window}'] = combined[var].rolling(window, min_periods=window//2).mean()
                    
                    # 결측치 제거
                    valid_data = combined.dropna(subset=[f'{var}_ma{window}', 'price'])
                    
                    if len(valid_data) < 20:
                        continue
                    
                    # 상관관계 계산
                    corr, p_val = pearsonr(valid_data[f'{var}_ma{window}'], valid_data['price'])
                    
                    var_effects[window] = {
                        'correlation': corr,
                        'p_value': p_val,
                        'n_samples': len(valid_data),
                        'significant': p_val < 0.05
                    }
                    
                except Exception as e:
                    continue
            
            if var_effects:
                cumulative_effects[var] = var_effects
        
        return cumulative_effects
    
    def build_lag_based_prediction_model(self, weather_df, price_df, optimal_lags, crop):
        """지연 기반 예측 모델 구축"""
        combined = pd.merge(weather_df, price_df, on='date', how='inner')
        combined = combined.sort_values('date').reset_index(drop=True)
        
        if len(combined) < 80:
            return {}
        
        # 유의한 특성만 선택
        significant_features = []
        feature_data = []
        
        for var, info in optimal_lags.items():
            if info['significant'] and abs(info['correlation']) > 0.1:
                lag = info['best_lag']
                feature_name = f"{var}_lag{lag}"
                
                if lag == 0:
                    feature_values = combined[var].values
                else:
                    if len(combined) <= lag:
                        continue
                    # lag일만큼 앞을 NaN으로 채우고 뒤를 자름
                    feature_values = np.concatenate([
                        np.full(lag, np.nan), 
                        combined[var].iloc[:-lag].values
                    ])
                
                feature_data.append(feature_values)
                significant_features.append(feature_name)
        
        if not significant_features:
            logger.warning(f"{crop}: 유의한 지연 특성이 없음")
            return {}
        
        # 특성 행렬 구성
        X = np.column_stack(feature_data)
        y = combined['price'].values
        
        # 결측치 제거
        valid_indices = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        X_clean = X[valid_indices]
        y_clean = y[valid_indices]
        
        if len(X_clean) < 40:
            logger.warning(f"{crop}: 지연 모델용 데이터 부족 ({len(X_clean)}일)")
            return {}
        
        # 훈련/테스트 분할
        split_idx = int(len(X_clean) * 0.8)
        X_train, X_test = X_clean[:split_idx], X_clean[split_idx:]
        y_train, y_test = y_clean[:split_idx], y_clean[split_idx:]
        
        # 정규화 및 모델 훈련
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = Ridge(alpha=1.0)
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
        
        r2 = r2_score(y_test, predictions)
        
        return {
            'model': model,
            'scaler': scaler,
            'features': significant_features,
            'r2': r2,
            'n_features': len(significant_features),
            'n_samples': len(X_clean),
            'predictions': predictions,
            'actuals': y_test
        }
    
    def run_lag_analysis_for_commodity(self, crop):
        """개별 농산물 지연 분석 실행"""
        logger.info(f"{crop.upper()} 지연 상관관계 분석 시작")
        
        # 1. 데이터 로드
        weather_df, price_df = self.load_data_for_lag_analysis(crop)
        if weather_df.empty or price_df.empty:
            return {}
        
        # 2. 지연 상관관계 계산
        lag_correlations = self.calculate_weather_lag_correlations(weather_df, price_df, crop)
        if not lag_correlations:
            return {}
        
        # 3. 최적 지연 기간 탐색
        optimal_lags = self.find_optimal_weather_lags(lag_correlations, crop)
        
        # 4. 누적 효과 분석
        cumulative_effects = self.analyze_cumulative_weather_effects(weather_df, price_df, crop)
        
        # 5. 지연 기반 예측 모델
        prediction_model = self.build_lag_based_prediction_model(weather_df, price_df, optimal_lags, crop)
        
        result = {
            'crop': crop,
            'lag_correlations': lag_correlations,
            'optimal_lags': optimal_lags,
            'cumulative_effects': cumulative_effects,
            'prediction_model': prediction_model,
            'data_period': f"{weather_df['date'].min().date()} ~ {weather_df['date'].max().date()}" if not weather_df.empty else "Unknown"
        }
        
        return result
    
    def run_weather_centered_lag_analysis(self):
        """기상 중심 지연 분석 실행"""
        print("\n[START] 기상데이터 중심 N일 지연 상관관계 분석")
        print("=" * 80)
        
        # 1. 분석 가능한 농산물 식별
        available_commodities = self.identify_available_commodities()
        
        if not available_commodities:
            print("[ERROR] 지연 분석 가능한 농산물이 없습니다.")
            return {}
        
        # 2. 각 농산물 분석
        for crop in available_commodities:
            print(f"\n[ANALYZING] {crop.upper()} 지연 분석 중...")
            print("-" * 40)
            
            result = self.run_lag_analysis_for_commodity(crop)
            
            if result and result.get('optimal_lags'):
                self.results[crop] = result
                
                # 주요 결과 미리보기
                significant_vars = [(var, info) for var, info in result['optimal_lags'].items() if info['significant']]
                significant_vars.sort(key=lambda x: abs(x[1]['correlation']), reverse=True)
                
                if significant_vars:
                    best_var, best_info = significant_vars[0]
                    print(f"[BEST] 최강 예측인자: {best_var} ({best_info['best_lag']}일 전, 상관관계 {best_info['correlation']:.3f})")
                    print(f"   유의한 기상변수: {len(significant_vars)}개")
                else:
                    print("[WARNING] 유의한 지연 효과를 찾지 못함")
            else:
                print("[ERROR] 지연 분석 실패")
        
        print(f"\n[COMPLETE] 지연 분석 완료: {len(self.results)}개 농산물")
        return self.results
    
    def print_lag_analysis_summary(self):
        """지연 분석 결과 요약 출력"""
        if not self.results:
            print("출력할 지연 분석 결과가 없습니다")
            return
        
        print(f"\n{'='*80}")
        print(f"기상 지연 효과 분석 결과 요약")
        print(f"{'='*80}")
        
        for crop, result in self.results.items():
            optimal_lags = result['optimal_lags']
            cumulative_effects = result['cumulative_effects']
            prediction_model = result['prediction_model']
            
            print(f"\n[{crop.upper()}]")
            print(f"분석 기간: {result['data_period']}")
            print("-" * 60)
            
            # 유의한 지연 효과들
            significant_vars = [(var, info) for var, info in optimal_lags.items() if info['significant']]
            significant_vars.sort(key=lambda x: abs(x[1]['correlation']), reverse=True)
            
            if significant_vars:
                print(f"[주요 지연 효과] (과거 N일 기상 -> 오늘 가격)")
                for var, info in significant_vars[:5]:  # 상위 5개만
                    direction = "↗" if info['correlation'] > 0 else "↘"
                    print(f"  {var:>15}: {info['best_lag']:>2}일 전 {direction} "
                          f"상관관계 {info['correlation']:>6.3f} ({info['strength']})")
            else:
                print("[주요 지연 효과] 유의한 효과 없음")
            
            # 누적 효과 (간단히)
            if cumulative_effects:
                print(f"\n[최적 누적 기간]")
                for var, effects in cumulative_effects.items():
                    best_window = max(effects.keys(), key=lambda k: abs(effects[k]['correlation']))
                    best_corr = effects[best_window]['correlation']
                    print(f"  {var:>15}: {best_window:>2}일 평균 (상관관계 {best_corr:>6.3f})")
            
            # 예측 모델 성능
            if prediction_model and prediction_model.get('r2'):
                print(f"\n[지연 기반 예측 모델]")
                print(f"  R² 성능: {prediction_model['r2']:.3f}")
                print(f"  사용 특성: {prediction_model['n_features']}개")
                print(f"  분석 데이터: {prediction_model['n_samples']}일")
            
            print()
        
        # 전체 요약
        print(f"{'='*80}")
        print(f"전체 요약")
        print(f"{'='*80}")
        
        total_significant = 0
        best_crops = []
        
        for crop, result in self.results.items():
            significant_count = sum(1 for info in result['optimal_lags'].values() if info['significant'])
            total_significant += significant_count
            
            if result.get('prediction_model', {}).get('r2', 0) > 0.3:
                best_crops.append(crop)
        
        print(f"총 유의한 지연 효과: {total_significant}개")
        print(f"예측 성능 우수 (R²>0.3): {len(best_crops)}개 농산물")
        if best_crops:
            print(f"우수 성능: {', '.join([c.upper() for c in best_crops])}")

def main():
    """메인 함수"""
    print("Weather-Centered Lag Correlation Analysis")
    print("=" * 60)
    print("- 기상데이터 중심 N일 지연 효과 분석")
    print("- 5개 농산물 중 충분한 데이터 있는 것만 분석")
    print("- 과거 0~30일 기상과 오늘 가격의 상관관계")
    
    analyzer = WeatherCenteredLagAnalysis()
    results = analyzer.run_weather_centered_lag_analysis()
    
    if results:
        # 결과 요약 출력
        analyzer.print_lag_analysis_summary()
        
        # 결과 저장
        timestamp = datetime.now().strftime('%Y%m%d_%H%M')
        
        # 각 농산물별 최적 지연 정보 저장
        summary_data = []
        for crop, result in results.items():
            optimal_lags = result['optimal_lags']
            significant_vars = [(var, info) for var, info in optimal_lags.items() if info['significant']]
            
            if significant_vars:
                # 가장 강한 예측인자
                best_var, best_info = max(significant_vars, key=lambda x: abs(x[1]['correlation']))
                
                summary_data.append({
                    'Crop': crop.upper(),
                    'Best_Predictor': best_var,
                    'Best_Lag_Days': best_info['best_lag'],
                    'Correlation': best_info['correlation'],
                    'P_Value': best_info['p_value'],
                    'Strength': best_info['strength'],
                    'Direction': best_info['direction'],
                    'Significant_Variables': len(significant_vars),
                    'Model_R2': result.get('prediction_model', {}).get('r2', 0),
                    'Analysis_Period': result['data_period']
                })
        
        if summary_data:
            df = pd.DataFrame(summary_data)
            filename = f"weather_lag_analysis_{timestamp}.csv"
            df.to_csv(filename, index=False, encoding='utf-8-sig')
            print(f"\n[SAVE] 지연 분석 결과 저장: {filename}")
        
    else:
        print("\n[ERROR] 지연 분석 실패: 충분한 데이터가 없습니다")

if __name__ == "__main__":
    main()