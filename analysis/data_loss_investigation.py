"""
데이터 손실 원인 분석
- Raw 데이터 vs 처리된 데이터 기간 비교
- 전처리 과정에서 데이터 손실 추적
- 기상 데이터와 가격 데이터 매칭 문제 분석
"""
import pandas as pd
import numpy as np
from datetime import datetime
import logging
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'data_collection'))
from investing_parser import InvestingDataParser

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLossInvestigation:
    """데이터 손실 조사"""
    
    def __init__(self):
        self.investing_parser = InvestingDataParser()
        
    def analyze_raw_data_coverage(self):
        """Raw 데이터 커버리지 분석"""
        print("="*80)
        print("RAW 데이터 커버리지 분석")
        print("="*80)
        
        # 1. 선물 가격 데이터 확인
        print("\n[선물 가격 데이터]")
        commodities = ['corn', 'wheat', 'soybeans', 'rice', 'coffee']
        
        for commodity in commodities:
            try:
                data = self.investing_parser.load_commodity_data(commodity)
                if not data.empty:
                    start_date = data['date'].min()
                    end_date = data['date'].max()
                    total_days = len(data)
                    print(f"{commodity.upper():>8}: {start_date.date()} ~ {end_date.date()} ({total_days}일)")
                else:
                    print(f"{commodity.upper():>8}: 데이터 없음")
            except Exception as e:
                print(f"{commodity.upper():>8}: 오류 - {e}")
        
        # 2. 기상 데이터 확인
        print("\n[기상 데이터]")
        import glob
        
        for commodity in commodities:
            try:
                pattern = f"../../real_weather_{commodity}_*.csv"
                files = glob.glob(pattern)
                if files:
                    latest_file = max(files)
                    df = pd.read_csv(latest_file)
                    df['date'] = pd.to_datetime(df['date'])
                    start_date = df['date'].min()
                    end_date = df['date'].max()
                    total_days = len(df)
                    print(f"{commodity.upper():>8}: {start_date.date()} ~ {end_date.date()} ({total_days}일)")
                    print(f"         파일: {os.path.basename(latest_file)}")
                else:
                    print(f"{commodity.upper():>8}: 파일 없음")
            except Exception as e:
                print(f"{commodity.upper():>8}: 오류 - {e}")
    
    def trace_data_processing_steps(self, commodity='corn'):
        """데이터 처리 단계별 추적"""
        print(f"\n{'='*80}")
        print(f"{commodity.upper()} 데이터 처리 단계별 추적")
        print(f"{'='*80}")
        
        # 1. Raw 기상 데이터 로드
        print(f"\n[단계 1] Raw 기상 데이터 로드")
        try:
            import glob
            pattern = f"../../real_weather_{commodity}_*.csv"
            files = glob.glob(pattern)
            if not files:
                print("기상 데이터 파일 없음")
                return
            
            weather_df = pd.read_csv(max(files))
            weather_df['date'] = pd.to_datetime(weather_df['date'])
            print(f"기상 데이터: {weather_df['date'].min().date()} ~ {weather_df['date'].max().date()} ({len(weather_df)}일)")
            
        except Exception as e:
            print(f"기상 데이터 로드 실패: {e}")
            return
        
        # 2. Raw 가격 데이터 로드
        print(f"\n[단계 2] Raw 가격 데이터 로드")
        try:
            price_df = self.investing_parser.load_commodity_data(commodity)
            if price_df.empty:
                print("가격 데이터 없음")
                return
            
            print(f"가격 데이터: {price_df['date'].min().date()} ~ {price_df['date'].max().date()} ({len(price_df)}일)")
            
        except Exception as e:
            print(f"가격 데이터 로드 실패: {e}")
            return
        
        # 3. 날짜 매칭 전 상태
        print(f"\n[단계 3] 날짜 매칭 전 상태")
        weather_dates = set(weather_df['date'].dt.date)
        price_dates = set(price_df['date'].dt.date)
        
        print(f"기상 데이터 날짜 수: {len(weather_dates)}")
        print(f"가격 데이터 날짜 수: {len(price_dates)}")
        print(f"공통 날짜 수: {len(weather_dates & price_dates)}")
        
        # 4. 병합 후 상태
        print(f"\n[단계 4] 병합 후 상태")
        combined = pd.merge(weather_df, price_df, on='date', how='inner')
        combined = combined.sort_values('date').reset_index(drop=True)
        
        print(f"병합 후: {combined['date'].min().date()} ~ {combined['date'].max().date()} ({len(combined)}일)")
        
        # 5. 특성 생성 후 결측치 제거
        print(f"\n[단계 5] 특성 생성 및 결측치 제거 시뮬레이션")
        
        # 간단한 특성 생성 (lag 효과)
        for lag in [1, 7, 14, 30]:
            combined[f'temp_avg_lag{lag}'] = combined['temp_avg'].shift(lag)
            combined[f'precipitation_lag{lag}'] = combined['precipitation'].shift(lag)
        
        # 이동평균
        for window in [7, 14, 30]:
            combined[f'temp_avg_ma{window}'] = combined['temp_avg'].rolling(window).mean()
            combined[f'precipitation_ma{window}'] = combined['precipitation'].rolling(window).mean()
        
        print(f"특성 생성 후: {len(combined)}일")
        
        # 결측치 제거
        combined_clean = combined.dropna()
        print(f"결측치 제거 후: {combined_clean['date'].min().date()} ~ {combined_clean['date'].max().date()} ({len(combined_clean)}일)")
        
        # 6. 손실된 데이터 분석
        print(f"\n[단계 6] 데이터 손실 분석")
        initial_days = len(weather_df)
        final_days = len(combined_clean)
        loss_days = initial_days - final_days
        loss_percentage = (loss_days / initial_days) * 100
        
        print(f"총 손실: {loss_days}일 ({loss_percentage:.1f}%)")
        
        # 손실 구간 분석
        lost_start_period = weather_df['date'].min().date()
        final_start_period = combined_clean['date'].min().date()
        
        start_loss_days = (pd.to_datetime(final_start_period) - pd.to_datetime(lost_start_period)).days
        print(f"시작 구간 손실: {start_loss_days}일 ({lost_start_period} ~ {final_start_period})")
        
        return {
            'initial_weather_days': len(weather_df),
            'initial_price_days': len(price_df),
            'common_days': len(weather_dates & price_dates),
            'merged_days': len(combined),
            'final_days': len(combined_clean),
            'total_loss': loss_days,
            'start_period_loss': start_loss_days,
            'weather_start': weather_df['date'].min().date(),
            'price_start': price_df['date'].min().date(),
            'final_start': combined_clean['date'].min().date()
        }
    
    def analyze_missing_data_patterns(self, commodity='corn'):
        """결측 데이터 패턴 분석"""
        print(f"\n{'='*80}")
        print(f"{commodity.upper()} 결측 데이터 패턴 분석")
        print(f"{'='*80}")
        
        try:
            # 기상 데이터
            import glob
            pattern = f"../../real_weather_{commodity}_*.csv"
            files = glob.glob(pattern)
            weather_df = pd.read_csv(max(files))
            weather_df['date'] = pd.to_datetime(weather_df['date'])
            
            # 가격 데이터
            price_df = self.investing_parser.load_commodity_data(commodity)
            
            # 병합
            combined = pd.merge(weather_df, price_df, on='date', how='inner')
            combined = combined.sort_values('date')
            
            print(f"\n[기상 데이터 결측치 패턴]")
            weather_cols = ['temp_avg', 'temp_max', 'temp_min', 'precipitation', 'windspeed', 'stress', 'drought']
            for col in weather_cols:
                if col in combined.columns:
                    missing_count = combined[col].isna().sum()
                    missing_percent = (missing_count / len(combined)) * 100
                    print(f"{col:>15}: {missing_count:>4}개 ({missing_percent:>5.1f}%)")
            
            print(f"\n[날짜 연속성 분석]")
            combined['date_diff'] = combined['date'].diff().dt.days
            gaps = combined[combined['date_diff'] > 1]
            
            if len(gaps) > 0:
                print(f"날짜 gap 발견: {len(gaps)}개")
                for idx, row in gaps.head(10).iterrows():
                    prev_date = combined.iloc[idx-1]['date'].date()
                    curr_date = row['date'].date()
                    gap_days = row['date_diff']
                    print(f"  {prev_date} -> {curr_date} ({gap_days}일 gap)")
            else:
                print("날짜 연속성 정상")
            
            # 월별 데이터 분포
            print(f"\n[월별 데이터 분포]")
            combined['year_month'] = combined['date'].dt.to_period('M')
            monthly_counts = combined.groupby('year_month').size()
            
            print("연월별 데이터 수:")
            for period, count in monthly_counts.items():
                print(f"  {period}: {count:>2}일")
            
        except Exception as e:
            print(f"결측 데이터 분석 실패: {e}")
    
    def recommend_data_recovery_solutions(self):
        """데이터 복구 방안 제안"""
        print(f"\n{'='*80}")
        print(f"데이터 복구 방안 제안")
        print(f"{'='*80}")
        
        print(f"\n[1. 특성 생성 최적화]")
        print(f"  • 30일 lag/이동평균 -> 14일로 축소")
        print(f"  • 필수 특성만 생성하여 결측치 최소화")
        print(f"  • forward fill 또는 interpolation 적용")
        
        print(f"\n[2. 기상 데이터 보완]")
        print(f"  • 누락된 초기 기간 기상 데이터 재수집")
        print(f"  • 다른 기상 데이터 소스 활용")
        print(f"  • 주변 지역 데이터로 보간")
        
        print(f"\n[3. 분석 방법 조정]")
        print(f"  • 결측치 허용하는 모델 사용")
        print(f"  • 부분 기간별 별도 분석")
        print(f"  • 계절성 고려한 결측치 처리")
        
        print(f"\n[4. 데이터 재처리]")
        print(f"  • 최소 특성으로 최대 기간 확보")
        print(f"  • 주간/월간 단위로 집계하여 결측 완화")
        print(f"  • 순차적 특성 추가 방식 도입")

def main():
    """메인 함수"""
    print("데이터 손실 원인 조사")
    print("="*60)
    
    investigator = DataLossInvestigation()
    
    # 1. 전체 데이터 커버리지 분석
    investigator.analyze_raw_data_coverage()
    
    # 2. 옥수수 상세 추적
    corn_stats = investigator.trace_data_processing_steps('corn')
    
    # 3. 결측 패턴 분석
    investigator.analyze_missing_data_patterns('corn')
    
    # 4. 밀 비교 분석
    print(f"\n{'='*60}")
    print(f"밀(WHEAT) 비교 분석")
    wheat_stats = investigator.trace_data_processing_steps('wheat')
    
    # 5. 복구 방안 제안
    investigator.recommend_data_recovery_solutions()
    
    # 요약
    if corn_stats:
        print(f"\n{'='*80}")
        print(f"요약")
        print(f"{'='*80}")
        print(f"옥수수:")
        print(f"  • 기상 데이터 시작: {corn_stats['weather_start']}")
        print(f"  • 가격 데이터 시작: {corn_stats['price_start']}")
        print(f"  • 최종 분석 시작: {corn_stats['final_start']}")
        print(f"  • 총 손실: {corn_stats['total_loss']}일")
        print(f"  • 시작 구간 손실: {corn_stats['start_period_loss']}일")

if __name__ == "__main__":
    main()