"""
Preprocessing module for Egyptian Real Estate Dataset - PRODUCTION VERSION
Handles data loading, cleaning, feature engineering, and preparation
"""

import pandas as pd
import numpy as np
import re
import os
from typing import Tuple

def load_and_clean_data(csv_path: str = 'data/egypt_real_estate_listings.csv') -> pd.DataFrame:
    """
    Load and clean the Egyptian real estate dataset.
    
    Operations:
    - Remove missing/invalid prices
    - Extract size in sqm from text field
    - Extract bedrooms number (handles formats like "7+", "3+ Maid")
    - Normalize bathrooms
    - Remove duplicates and outliers (IQR method)
    - Group rare locations into "Other" category
    
    Args:
        csv_path: Path to the raw CSV file
        
    Returns:
        Cleaned and processed DataFrame
    """
    print("🔄 Loading dataset...")
    df = pd.read_csv(csv_path)
    print(f"Raw data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}\n")
    
    # ====================== PRICE CLEANING ======================
    print("🔧 Cleaning price field...")
    df['price'] = df['price'].astype(str).str.replace(',', '').str.strip()
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    price_nulls_before = df['price'].isnull().sum()
    df = df.dropna(subset=['price'])
    print(f"  Removed {price_nulls_before} rows with invalid price")
    
    # ====================== SIZE EXTRACTION ======================
    print("🔧 Extracting size from text...")
    def extract_sqm(size_str):
        if pd.isna(size_str):
            return np.nan
        match = re.search(r'/ (\d+(?:\.\d+)?)\s*sqm', str(size_str))
        return float(match.group(1)) if match else np.nan
    
    df['size_sqm'] = df['size'].apply(extract_sqm)
    size_nulls = df['size_sqm'].isnull().sum()
    print(f"  Successfully extracted {len(df) - size_nulls} size values")
    
    # ====================== BEDROOMS EXTRACTION ======================
    print("🔧 Extracting bedrooms...")
    def extract_bedrooms(bed_str):
        """Extract numeric bedrooms from strings like '3', '7+', '3+ Maid', etc."""
        if pd.isna(bed_str) or str(bed_str).strip() == '':
            return np.nan
        bed_str = str(bed_str).strip().lower()
        match = re.search(r'(\d+)', bed_str)
        return float(match.group(1)) if match else np.nan
    
    df['bedrooms_num'] = df['bedrooms'].apply(extract_bedrooms)
    print(f"  Extracted {df['bedrooms_num'].notna().sum()} bedroom values")
    
    # ====================== BATHROOMS NORMALIZATION ======================
    print("🔧 Normalizing bathrooms...")
    df['bathrooms'] = pd.to_numeric(df['bathrooms'], errors='coerce')
    print(f"  Converted {df['bathrooms'].notna().sum()} bathroom values")
    
    # ====================== SELECT AND PREPARE COLUMNS ======================
    print("🔧 Selecting features...")
    cols = ['location', 'type', 'size_sqm', 'bedrooms_num', 'bathrooms', 
            'payment_method', 'price']
    df = df[cols].copy()
    
    # Drop rows with critical missing values
    df = df.dropna(subset=['price', 'size_sqm'])
    print(f"  After dropping missing critical values: {df.shape[0]} rows")
    
    # ====================== REMOVE DUPLICATES ======================
    print("🔧 Removing duplicates...")
    duplicates_before = len(df)
    df = df.drop_duplicates()
    print(f"  Removed {duplicates_before - len(df)} duplicate rows")
    
    # ====================== OUTLIER REMOVAL (IQR METHOD) ======================
    print("🔧 Removing outliers using IQR method...")
    
    def remove_outliers(df_input, col):
        Q1 = df_input[col].quantile(0.25)
        Q3 = df_input[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        mask = (df_input[col] >= lower) & (df_input[col] <= upper)
        return df_input[mask]
    
    size_before = len(df)
    df = remove_outliers(df, 'price')
    df = remove_outliers(df, 'size_sqm')
    print(f"  Removed {size_before - len(df)} outlier rows")
    
    # ====================== GROUP RARE LOCATIONS ======================
    print("🔧 Grouping rare locations...")
    location_counts = df['location'].value_counts()
    rare_threshold = 30  # Locations with < 30 samples
    rare_locations = location_counts[location_counts < rare_threshold].index
    df['location'] = df['location'].replace(rare_locations, 'Other')
    unique_locations = df['location'].nunique()
    print(f"  Grouped rare locations. Final unique locations: {unique_locations}")
    
    # ====================== FILL MISSING NUMERIC VALUES ======================
    print("🔧 Filling missing numeric values...")
    median_bedrooms = df['bedrooms_num'].median()
    median_bathrooms = df['bathrooms'].median()
    df['bedrooms_num'] = df['bedrooms_num'].fillna(median_bedrooms)
    df['bathrooms'] = df['bathrooms'].fillna(median_bathrooms)
    print(f"  Filled missing bedrooms with median: {median_bedrooms}")
    print(f"  Filled missing bathrooms with median: {median_bathrooms}")
    
    # ====================== FILL MISSING CATEGORICAL VALUES ======================
    mode_type = df['type'].mode()[0]
    mode_payment = df['payment_method'].mode()[0]
    df['type'] = df['type'].fillna(mode_type)
    df['payment_method'] = df['payment_method'].fillna(mode_payment)
    print(f"  Filled missing 'type' with mode: {mode_type}")
    print(f"  Filled missing 'payment_method' with mode: {mode_payment}")
    
    print(f"\n✅ Data cleaning completed!")
    print(f"Final dataset shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n")
    
    # ====================== SAVE CLEANED DATA ======================
    os.makedirs('data', exist_ok=True)
    df.to_pickle('data/cleaned_data.pkl')
    df.to_csv('data/cleaned_data.csv', index=False)
    print("💾 Cleaned data saved to 'data/cleaned_data.pkl' and 'data/cleaned_data.csv'")
    
    return df


def engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, list, str]:
    """
    Engineer features for modeling.
    
    New features:
    - location_group: Grouped locations for reduced cardinality
    - price_per_sqm: Price normalized by size
    - size_category: Binned size into categories
    - luxury_flag: Binary indicator for top 10% price properties
    
    Args:
        df: Cleaned DataFrame
        
    Returns:
        Tuple of (feature-engineered DF, feature names, target column name)
    """
    print("🔨 Engineering features...")
    
    # ====================== LOCATION GROUPING ======================
    def group_locations(loc):
        """Group similar locations for better representation."""
        loc_lower = str(loc).lower()
        
        if any(x in loc_lower for x in ['new cairo', '5th settlement', 'heliopolis', 'maadi']):
            return 'East Cairo'
        elif any(x in loc_lower for x in ['sheikh zayed', 'zayed', 'west cairo']):
            return 'West Cairo'
        elif any(x in loc_lower for x in ['6 october', 'october']):
            return '6 October City'
        elif any(x in loc_lower for x in ['north coast', 'ras al hekma', 'alamein', 'marina']):
            return 'North Coast'
        elif any(x in loc_lower for x in ['hurghada', 'gouna', 'red sea', 'sharm', 'aqaba']):
            return 'Red Sea'
        else:
            return 'Other'
    
    df['location_group'] = df['location'].apply(group_locations)
    print(f"  Created location_group with {df['location_group'].nunique()} unique groups")
    
    # ====================== PRICE PER SQM ======================
    df['price_per_sqm'] = (df['price'] / df['size_sqm']).round(0)
    print(f"  Created price_per_sqm (range: {df['price_per_sqm'].min():.0f} - {df['price_per_sqm'].max():.0f})")
    
    # ====================== SIZE CATEGORY ======================
    df['size_category'] = pd.qcut(df['size_sqm'], q=4, labels=['Small', 'Medium', 'Large', 'Extra Large'], duplicates='drop')
    print(f"  Created size_category bins")
    
    # ====================== LUXURY FLAG ======================
    df['luxury_flag'] = (df['price'] > df['price'].quantile(0.90)).astype(int)
    luxury_count = df['luxury_flag'].sum()
    print(f"  Created luxury_flag ({luxury_count} luxury properties)")
    
    # ====================== PRICE LOG TRANSFORM ======================
    df['price_log'] = np.log1p(df['price'])
    print(f"  Created price_log")
    
    # ====================== FEATURE SELECTION ======================
    features = [
        'location_group', 'type', 'payment_method',  # Categorical
        'size_sqm', 'bedrooms_num', 'bathrooms', 'price_per_sqm', 'luxury_flag'  # Numerical
    ]
    
    print(f"\n✅ Feature engineering completed!")
    print(f"Final feature set: {features}")
    print(f"Target variable: 'price'")
    
    return df, features, 'price'


if __name__ == "__main__":
    print("=" * 80)
    print("DATA PREPROCESSING PIPELINE")
    print("=" * 80 + "\n")
    
    # Load and clean
    df = load_and_clean_data()
    
    # Show summary statistics
    print("\n" + "=" * 80)
    print("CLEANED DATA SUMMARY")
    print("=" * 80)
    print(df.describe())
    print("\nCategorical columns:")
    for col in df.select_dtypes(include='object').columns:
        print(f"  {col}: {df[col].nunique()} unique values")
        print(f"    Top values: {df[col].value_counts().head(3).to_dict()}")
    
    # Engineer features
    df_engineered, features, target = engineer_features(df)
    print("\n" + "=" * 80)
    print("ENGINEERED DATA SAMPLE")
    print("=" * 80)
    print(df_engineered[features + [target]].head(10))