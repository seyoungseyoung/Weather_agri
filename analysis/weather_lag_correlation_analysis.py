"""
과거 N일 기상데이터와 오늘 가격의 상관관계 분석
- 1일~30일 전 기상데이터가 오늘 가격에 미치는 영향
- 옥수수 중심 상세 분석
- 최적 예측 기간 탐색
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
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'data_collection'))
from investing_parser import InvestingDataParser

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WeatherLagCorrelationAnalysis:
    """과거 N일 기상데이터와 오늘 가격 상관관계 분석"""
    
    def __init__(self):
        self.investing_parser = InvestingDataParser()
        self.results = {}
        
    def load_data(self, crop):
        """기상 및 가격 데이터 로드"""
        try:
            # 기상 데이터
            pattern = f"../../real_weather_{crop}_*.csv"
            files = glob.glob(pattern)
            if not files:
                return pd.DataFrame(), pd.DataFrame()
            
            weather_df = pd.read_csv(max(files))
            weather_df['date'] = pd.to_datetime(weather_df['date'])
            
            # 가격 데이터
            futures_data = self.investing_parser.load_commodity_data(crop)
            if futures_data.empty:
                return weather_df, pd.DataFrame()
            
            price_df = futures_data[['date', 'close']].copy()
            price_df.rename(columns={'close': 'price'}, inplace=True)
            price_df = price_df.dropna()
            
            return weather_df, price_df
            
        except Exception as e:
            logger.error(f"{crop} 데이터 로드 실패: {e}")
            return pd.DataFrame(), pd.DataFrame()
    
    def calculate_lag_correlations(self, weather_df, price_df, crop, max_lag=30):
        """N일 지연 상관관계 계산"""
        if weather_df.empty or price_df.empty:
            return {}
        
        # 날짜 기준 병합
        combined = pd.merge(weather_df, price_df, on='date', how='inner')
        combined = combined.sort_values('date').reset_index(drop=True)
        
        if len(combined) < max_lag + 50:
            logger.warning(f"{crop}: 데이터 부족")
            return {}
        
        # 주요 기상 변수들
        weather_vars = [
            'temp_avg', 'temp_max', 'temp_min', 'temp_range',
            'precipitation', 'windspeed', 'stress', 'drought'
        ]
        
        lag_correlations = {}
        
        for var in weather_vars:
            if var not in combined.columns:
                continue
                
            var_correlations = {}
            
            for lag in range(0, max_lag + 1):
                try:
                    # lag일 전 기상데이터와 오늘 가격의 상관관계
                    if lag == 0:
                        weather_values = combined[var].values
                        price_values = combined['price'].values
                    else:
                        weather_values = combined[var].iloc[:-lag].values
                        price_values = combined['price'].iloc[lag:].values
                    
                    if len(weather_values) < 30:  # 최소 데이터 수
                        continue
                    
                    # Pearson 상관관계
                    corr_pearson, p_pearson = pearsonr(weather_values, price_values)
                    
                    # Spearman 상관관계 (비선형 관계 포착)
                    corr_spearman, p_spearman = spearmanr(weather_values, price_values)
                    
                    var_correlations[lag] = {
                        'pearson_corr': corr_pearson,
                        'pearson_p': p_pearson,
                        'spearman_corr': corr_spearman,
                        'spearman_p': p_spearman,
                        'n_samples': len(weather_values)
                    }
                    
                except Exception as e:
                    continue
            
            lag_correlations[var] = var_correlations
        
        logger.info(f"{crop}: {len(weather_vars)}개 기상변수, {max_lag}일 지연 상관관계 계산 완료")
        return lag_correlations
    
    def find_optimal_lag_periods(self, lag_correlations, crop):
        """최적 지연 기간 탐색"""
        optimal_lags = {}
        
        for var, correlations in lag_correlations.items():
            if not correlations:
                continue
            
            # 절댓값 기준 최고 상관관계 찾기
            best_lag = max(correlations.keys(), 
                          key=lambda k: abs(correlations[k]['pearson_corr']))
            
            best_corr = correlations[best_lag]['pearson_corr']
            best_p = correlations[best_lag]['pearson_p']
            
            # 통계적 유의성 확인 (p < 0.05)
            is_significant = best_p < 0.05
            
            optimal_lags[var] = {
                'best_lag': best_lag,
                'correlation': best_corr,
                'p_value': best_p,
                'significant': is_significant,
                'correlation_strength': 'Strong' if abs(best_corr) > 0.5 else 
                                     'Moderate' if abs(best_corr) > 0.3 else 
                                     'Weak' if abs(best_corr) > 0.1 else 'Very Weak'
            }
        
        logger.info(f"{crop}: 최적 지연 기간 분석 완료")
        return optimal_lags
    
    def calculate_cumulative_weather_effects(self, weather_df, price_df, crop):
        """누적 기상 효과 분석 (N일간 평균이 오늘 가격에 미치는 영향)"""
        combined = pd.merge(weather_df, price_df, on='date', how='inner')
        combined = combined.sort_values('date').reset_index(drop=True)
        
        if len(combined) < 50:
            return {}
        
        weather_vars = ['temp_avg', 'precipitation', 'stress']
        cumulative_effects = {}
        
        for var in weather_vars:
            if var not in combined.columns:
                continue
            
            var_effects = {}
            
            for window in [3, 7, 14, 21, 30]:
                try:
                    # N일간 이동평균 계산
                    combined[f'{var}_ma{window}'] = combined[var].rolling(window).mean()
                    
                    # 결측치 제거
                    valid_data = combined.dropna(subset=[f'{var}_ma{window}', 'price'])
                    
                    if len(valid_data) < 30:
                        continue
                    
                    # 상관관계 계산
                    corr, p_val = pearsonr(valid_data[f'{var}_ma{window}'], valid_data['price'])
                    
                    var_effects[window] = {
                        'correlation': corr,
                        'p_value': p_val,
                        'n_samples': len(valid_data)
                    }
                    
                except Exception as e:
                    continue
            
            cumulative_effects[var] = var_effects
        
        return cumulative_effects
    
    def build_optimal_prediction_model(self, weather_df, price_df, optimal_lags, crop):
        """최적 지연 기간 기반 예측 모델 구축"""
        combined = pd.merge(weather_df, price_df, on='date', how='inner')
        combined = combined.sort_values('date').reset_index(drop=True)
        
        if len(combined) < 100:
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
                    feature_values = np.concatenate([
                        np.full(lag, np.nan), 
                        combined[var].iloc[:-lag].values
                    ])
                
                feature_data.append(feature_values)
                significant_features.append(feature_name)
        
        if not significant_features:
            return {}
        
        # 특성 행렬 구성
        X = np.column_stack(feature_data)
        y = combined['price'].values
        
        # 결측치 제거
        valid_indices = ~np.isnan(X).any(axis=1)
        X_clean = X[valid_indices]
        y_clean = y[valid_indices]
        
        if len(X_clean) < 50:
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
            'n_samples': len(X_clean)
        }
    
    def run_lag_analysis(self, crop='corn'):
        """전체 지연 분석 실행"""
        logger.info(f"{crop.upper()} 지연 상관관계 분석 시작")
        
        # 1. 데이터 로드
        weather_df, price_df = self.load_data(crop)
        if weather_df.empty or price_df.empty:
            return {}
        
        # 2. 지연 상관관계 계산
        lag_correlations = self.calculate_lag_correlations(weather_df, price_df, crop)
        
        # 3. 최적 지연 기간 탐색
        optimal_lags = self.find_optimal_lag_periods(lag_correlations, crop)
        
        # 4. 누적 효과 분석
        cumulative_effects = self.calculate_cumulative_weather_effects(weather_df, price_df, crop)
        
        # 5. 최적 예측 모델 구축
        prediction_model = self.build_optimal_prediction_model(weather_df, price_df, optimal_lags, crop)
        
        result = {
            'crop': crop,
            'lag_correlations': lag_correlations,
            'optimal_lags': optimal_lags,
            'cumulative_effects': cumulative_effects,
            'prediction_model': prediction_model,
            'data_period': f"{weather_df['date'].min().date()} ~ {weather_df['date'].max().date()}"
        }
        
        self.results[crop] = result
        return result
    
    def plot_lag_analysis_results(self, crop='corn'):
        """지연 분석 결과 시각화"""
        if crop not in self.results:
            print(f"{crop} 분석 결과가 없습니다")
            return
        
        result = self.results[crop]
        lag_correlations = result['lag_correlations']
        optimal_lags = result['optimal_lags']
        
        # 전체 그래프 설정
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle(f'{crop.upper()} Weather Lag Correlation Analysis', fontsize=16, fontweight='bold')
        
        # 1. 각 기상변수별 지연 상관관계 히트맵
        weather_vars = list(lag_correlations.keys())[:8]  # 상위 8개
        
        for i, var in enumerate(weather_vars):
            if i >= 8:
                break
                
            ax = axes[i//3, i%3]
            correlations = lag_correlations[var]
            
            lags = list(correlations.keys())
            corr_values = [correlations[lag]['pearson_corr'] for lag in lags]
            
            # 선 그래프
            ax.plot(lags, corr_values, 'b-o', linewidth=2, markersize=4)
            ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
            ax.set_xlabel('Lag (days)')
            ax.set_ylabel('Correlation')
            ax.set_title(f'{var.replace("_", " ").title()}')
            ax.grid(True, alpha=0.3)
            
            # 최적 지연점 표시
            if var in optimal_lags:
                best_lag = optimal_lags[var]['best_lag']
                best_corr = optimal_lags[var]['correlation']
                ax.plot(best_lag, best_corr, 'ro', markersize=8, label=f'Best: {best_lag}d')
                ax.legend()
        
        # 8번째 subplot: 최적 지연 기간 요약
        ax_summary = axes[2, 2]
        
        if optimal_lags:
            vars_list = list(optimal_lags.keys())
            lags_list = [optimal_lags[var]['best_lag'] for var in vars_list]
            corrs_list = [optimal_lags[var]['correlation'] for var in vars_list]
            
            colors = ['red' if abs(c) > 0.3 else 'orange' if abs(c) > 0.1 else 'gray' for c in corrs_list]
            
            bars = ax_summary.barh(range(len(vars_list)), lags_list, color=colors, alpha=0.7)
            ax_summary.set_yticks(range(len(vars_list)))
            ax_summary.set_yticklabels([v.replace('_', ' ') for v in vars_list], fontsize=10)
            ax_summary.set_xlabel('Optimal Lag (days)')
            ax_summary.set_title('Best Lag Periods')
            
            # 상관관계 값 표시
            for i, (bar, corr) in enumerate(zip(bars, corrs_list)):
                width = bar.get_width()
                ax_summary.text(width + 0.5, bar.get_y() + bar.get_height()/2, 
                               f'{corr:.3f}', ha='left', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f'{crop}_weather_lag_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_analysis_summary(self, crop='corn'):
        """분석 결과 요약 출력"""
        if crop not in self.results:
            print(f"{crop} 분석 결과가 없습니다")
            return
        
        result = self.results[crop]
        optimal_lags = result['optimal_lags']
        cumulative_effects = result['cumulative_effects']
        prediction_model = result['prediction_model']
        
        print(f"\n{'='*80}")
        print(f"{crop.upper()} 기상 지연 효과 분석 결과")
        print(f"{'='*80}")
        print(f"분석 기간: {result['data_period']}")
        
        # 1. 최적 지연 기간
        print(f"\n[최적 지연 기간] 과거 N일 기상 -> 오늘 가격")
        print("-" * 60)
        
        significant_vars = [(var, info) for var, info in optimal_lags.items() if info['significant']]
        significant_vars.sort(key=lambda x: abs(x[1]['correlation']), reverse=True)
        
        for var, info in significant_vars:
            strength = info['correlation_strength']
            direction = "UP" if info['correlation'] > 0 else "DOWN"
            print(f"{var:>15}: {info['best_lag']:>2}일 전 {direction} "
                  f"상관관계 {info['correlation']:>6.3f} ({strength})")
        
        # 2. 누적 효과
        print(f"\n[누적 기상 효과] N일간 평균")
        print("-" * 60)
        
        for var, effects in cumulative_effects.items():
            print(f"\n{var.upper()}:")
            for window, stats in effects.items():
                significance = "OK" if stats['p_value'] < 0.05 else "  "
                print(f"  {window:>2}일 평균: 상관관계 {stats['correlation']:>6.3f} {significance}")
        
        # 3. 예측 모델 성능
        if prediction_model:
            print(f"\n[최적 지연 기반 예측 모델]")
            print("-" * 60)
            print(f"사용 특성: {prediction_model['n_features']}개")
            print(f"데이터 수: {prediction_model['n_samples']}일")
            print(f"예측 성능 R2: {prediction_model['r2']:.3f}")
            print(f"사용된 특성: {', '.join(prediction_model['features'])}")
        
        # 4. 주요 발견사항
        print(f"\n[주요 발견사항]")
        print("-" * 60)
        
        if significant_vars:
            strongest_var, strongest_info = significant_vars[0]
            print(f"• 가장 강한 예측인자: {strongest_var} ({strongest_info['best_lag']}일 전)")
            print(f"  상관관계: {strongest_info['correlation']:.3f}")
            
            short_term = [v for v, i in significant_vars if i['best_lag'] <= 3]
            medium_term = [v for v, i in significant_vars if 4 <= i['best_lag'] <= 10]
            long_term = [v for v, i in significant_vars if i['best_lag'] > 10]
            
            print(f"• 단기 효과 (1-3일): {len(short_term)}개 변수")
            print(f"• 중기 효과 (4-10일): {len(medium_term)}개 변수")
            print(f"• 장기 효과 (11일+): {len(long_term)}개 변수")
        
        print(f"\n{'='*80}")

def main():
    """메인 함수"""
    print("Weather Lag Correlation Analysis for All Commodities")
    print("=" * 60)
    print("- Analyzing 0-30 days weather lag effects")
    print("- Finding optimal prediction periods")  
    print("- Building lag-based prediction model")
    print("- 5개 농산물: 옥수수, 밀, 대두, 쌀, 커피")
    
    analyzer = WeatherLagCorrelationAnalysis()
    
    # 5개 농산물 모두 분석
    commodities = ['corn', 'wheat', 'soybeans', 'rice', 'coffee']
    successful_results = []
    
    for crop in commodities:
        print(f"\n{'='*80}")
        print(f"{crop.upper()} 분석 중...")
        print(f"{'='*80}")
        
        result = analyzer.run_lag_analysis(crop)
        
        if result:
            successful_results.append(crop)
            # 결과 출력
            analyzer.print_analysis_summary(crop)
            
            # 시각화
            try:
                analyzer.plot_lag_analysis_results(crop)
            except Exception as e:
                print(f"{crop} 시각화 실패: {e}")
        else:
            print(f"{crop} 분석 실패")
    
    # 전체 요약
    print(f"\n{'='*80}")
    print(f"전체 분석 요약")
    print(f"{'='*80}")
    print(f"성공적으로 분석된 농산물: {len(successful_results)}개")
    print(f"분석 완료: {', '.join([c.upper() for c in successful_results])}")
    
    if successful_results:
        print(f"\n🏆 각 농산물별 최적 예측 특성:")
        for crop in successful_results:
            if crop in analyzer.results:
                optimal_lags = analyzer.results[crop]['optimal_lags']
                significant_vars = [(var, info) for var, info in optimal_lags.items() if info['significant']]
                if significant_vars:
                    best_var, best_info = max(significant_vars, key=lambda x: abs(x[1]['correlation']))
                    print(f"{crop.upper():>8}: {best_var} ({best_info['best_lag']}일 전, 상관관계 {best_info['correlation']:.3f})")
    else:
        print("\n모든 분석 실패")

if __name__ == "__main__":
    main()