"""
Simple script to run the agricultural weather analysis
"""
import os
import sys

# Activate conda environment and run analysis
def main():
    print("=" * 60)
    print("AGRICULTURAL WEATHER & PRICE ANALYSIS")
    print("=" * 60)
    print()
    
    print("This analysis will:")
    print("1. Collect weather data from Open-Meteo API (global coverage)")
    print("2. Collect weather data from NOAA API (US locations)")
    print("3. Process and analyze data for major crop regions")
    print("4. Analyze price predictability for different crops and regions")
    print("5. Generate comprehensive reports")
    print()
    
    crops = ['soybeans', 'corn', 'wheat', 'rice', 'coffee']
    print(f"Crops to analyze: {', '.join(crops)}")
    print()
    
    print("Key regions covered:")
    print("- US Corn Belt (Iowa, Illinois, Nebraska)")
    print("- US Wheat Belt (Kansas, North Dakota)")
    print("- US Rice regions (Arkansas, California)")
    print("- Brazil Cerrado & Rio Grande do Sul")
    print("- Argentina Pampas")
    print("- Asia Pacific (China, Thailand, Vietnam, India)")
    print("- Coffee regions (Brazil, Colombia, Vietnam, Ethiopia)")
    print("- Other major agricultural regions")
    print()
    
    print("Starting analysis...")
    print("=" * 60)
    
    # Import and run the main pipeline
    from main_pipeline import main as run_pipeline
    
    try:
        results, summary = run_pipeline()
        
        print("\n" + "=" * 60)
        print("ANALYSIS COMPLETE!")
        print("=" * 60)
        print(f"Successfully processed {len(results)} datasets")
        print("\nCheck the 'data/processed/' directory for detailed results:")
        print("- Regional analysis summary")
        print("- Price predictability report")
        print("- Individual dataset files")
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        print("Please check your internet connection and try again.")
        return 1
        
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)