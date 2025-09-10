"""
인베스팅닷컴에서 다운로드한 선물 데이터 파서
일별 고빈도 선물 가격 데이터 처리
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging
import os
import glob
import re

class InvestingDataParser:
    """인베스팅닷컴 선물 데이터 파서"""
    
    def __init__(self, raw_data_path="../data/raw"):
        self.raw_data_path = raw_data_path
        
        # 파일명 매핑
        self.file_mapping = {
            'corn': 'US Corn Futures Historical Data.csv',
            'wheat': 'US Wheat Futures Historical Data.csv', 
            'soybeans': 'US Soybeans Futures Historical Data.csv',
            'rice': 'Rough Rice Futures Historical Data.csv',
            'coffee': 'London Robusta Coffee Futures Historical Data.csv'
        }
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def parse_volume(self, vol_str):
        """거래량 문자열 파싱 (예: '3.87K' -> 3870)"""
        if pd.isna(vol_str) or vol_str == '' or vol_str == '-':
            return 0
        
        vol_str = str(vol_str).strip()
        
        # K, M 단위 처리
        if vol_str.endswith('K'):
            return float(vol_str[:-1]) * 1000
        elif vol_str.endswith('M'):
            return float(vol_str[:-1]) * 1000000
        else:
            try:
                return float(vol_str)
            except:
                return 0
    
    def parse_price(self, price_str):
        """가격 문자열 파싱"""
        if pd.isna(price_str) or price_str == '' or price_str == '-':
            return np.nan
        
        try:
            return float(str(price_str).replace(',', ''))
        except:
            return np.nan
    
    def parse_investing_csv(self, filepath, commodity):
        """인베스팅닷컴 CSV 파일 파싱"""
        try:
            self.logger.info(f"{commodity} 데이터 파싱 중: {os.path.basename(filepath)}")
            
            # UTF-8 BOM 처리를 위해 encoding 지정
            df = pd.read_csv(filepath, encoding='utf-8-sig')
            
            # 컬럼명 정리
            df.columns = df.columns.str.strip().str.replace('"', '')
            
            # 날짜 파싱 (MM/DD/YYYY 형식)
            df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')
            
            # 가격 데이터 파싱
            df['Price'] = df['Price'].apply(self.parse_price)  # 종가
            df['Open'] = df['Open'].apply(self.parse_price)
            df['High'] = df['High'].apply(self.parse_price) 
            df['Low'] = df['Low'].apply(self.parse_price)
            
            # 거래량 파싱
            df['Volume'] = df['Vol.'].apply(self.parse_volume)
            
            # 표준 컬럼명으로 변경
            df_clean = pd.DataFrame({
                'date': df['Date'],
                'open': df['Open'],
                'high': df['High'],
                'low': df['Low'],
                'close': df['Price'],  # Price가 종가
                'volume': df['Volume'],
                'commodity': commodity
            })
            
            # 결측치 제거
            df_clean = df_clean.dropna(subset=['close'])
            df_clean = df_clean[df_clean['close'] > 0]
            
            # 날짜 순으로 정렬 (오래된 것부터)
            df_clean = df_clean.sort_values('date').reset_index(drop=True)
            
            self.logger.info(f"{commodity}: {len(df_clean)}개 일별 데이터 파싱 완료")
            self.logger.info(f"{commodity}: 기간 {df_clean['date'].min().date()} ~ {df_clean['date'].max().date()}")
            
            return df_clean
            
        except Exception as e:
            self.logger.error(f"{commodity} 데이터 파싱 실패: {e}")
            return pd.DataFrame()
    
    def load_commodity_data(self, commodity):
        """특정 상품의 선물 데이터 로드"""
        if commodity not in self.file_mapping:
            self.logger.error(f"지원되지 않는 상품: {commodity}")
            return pd.DataFrame()
        
        filename = self.file_mapping[commodity]
        filepath = os.path.join(self.raw_data_path, filename)
        
        if not os.path.exists(filepath):
            self.logger.error(f"파일을 찾을 수 없습니다: {filepath}")
            return pd.DataFrame()
        
        return self.parse_investing_csv(filepath, commodity)
    
    def load_all_commodities(self):
        """모든 상품의 선물 데이터 로드"""
        all_data = {}
        
        for commodity in self.file_mapping.keys():
            data = self.load_commodity_data(commodity)
            if not data.empty:
                all_data[commodity] = data
        
        return all_data
    
    def save_processed_data(self, output_dir="../../data/processed"):
        """파싱된 데이터를 processed 폴더에 저장"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        all_data = self.load_all_commodities()
        
        for commodity, data in all_data.items():
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            filename = f"futures_{commodity}_{timestamp}.csv"
            filepath = os.path.join(output_dir, filename)
            
            data.to_csv(filepath, index=False)
            self.logger.info(f"{commodity} 처리된 데이터 저장: {filepath}")
        
        return all_data
    
    def get_data_summary(self):
        """데이터 요약 정보 출력"""
        all_data = self.load_all_commodities()
        
        if not all_data:
            print("❌ 로드된 데이터가 없습니다.")
            return
        
        print("=" * 80)
        print("📊 인베스팅닷컴 선물 데이터 요약")
        print("=" * 80)
        
        for commodity, data in all_data.items():
            print(f"\n🌾 {commodity.upper()}")
            print(f"   • 데이터 수: {len(data):,}일")
            print(f"   • 기간: {data['date'].min().date()} ~ {data['date'].max().date()}")
            print(f"   • 최근 가격: ${data['close'].iloc[-1]:.2f}")
            print(f"   • 가격 범위: ${data['close'].min():.2f} - ${data['close'].max():.2f}")
            print(f"   • 평균 거래량: {data['volume'].mean():,.0f}")
        
        # 전체 통계
        total_days = sum(len(data) for data in all_data.values())
        print(f"\n📈 전체 통계:")
        print(f"   • 총 데이터 포인트: {total_days:,}개")
        print(f"   • 상품 수: {len(all_data)}개")
        
        return all_data


if __name__ == "__main__":
    # 테스트 실행
    parser = InvestingDataParser()
    
    # 데이터 요약 출력
    data = parser.get_data_summary()
    
    # 처리된 데이터 저장
    if data:
        print("\n💾 처리된 데이터 저장 중...")
        parser.save_processed_data()
        print("✅ 완료!")
    
    # 개별 테스트
    print("\n🔍 옥수수 데이터 샘플:")
    corn_data = parser.load_commodity_data('corn')
    if not corn_data.empty:
        print(corn_data.head())
        print(f"\n최근 5일 가격 변동:")
        recent = corn_data.tail(5)[['date', 'close', 'volume']]
        print(recent.to_string(index=False))