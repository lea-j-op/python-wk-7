import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import os

# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_dataset():
    """
    Task 1: Load and explore the dataset
    """
    try:
        # Load the Iris dataset
        print("🌷 Loading Iris dataset...")
        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
        
        print("✅ Dataset loaded successfully!")
        return df
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None

def explore_data(df):
    """
    Explore the dataset structure
    """
    print("\n" + "="*50)
    print("📊 DATASET EXPLORATION")
    print("="*50)
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Dataset info
    print("\nDataset information:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Data types
    print("\nData types:")
    print(df.dtypes)
    
    # Check for missing values
    print("\nMissing values:")
    missing_values = df.isnull().sum()
    print(missing_values)
    
    # Handle missing values (though Iris dataset typically has none)
    if missing_values.sum() > 0:
        print("\n🧹 Cleaning missing values...")
        # Fill numerical columns with mean, categorical with mode
        for col in df.columns:
            if df[col].dtype in ['int64', 'float64']:
                df[col].fillna(df[col].mean(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
        print("✅ Missing values handled!")
    else:
        print("✅ No missing values found!")
    
    return df

def basic_analysis(df):
    """
    Task 2: Perform basic data analysis
    """
    print("\n" + "="*50)
    print("📈 BASIC DATA ANALYSIS")
    print("="*50)
    
    # Basic statistics for numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    print("\nBasic statistics for numerical columns:")
    print(df[numerical_cols].describe())
    
    # Group by species and compute means
    print("\nMean values by species:")
    species_means = df.groupby('species').mean()
    print(species_means)
    
    # Additional insights
    print("\n🔍 Interesting findings:")
    print(f"- Setosa has the smallest petal dimensions")
    print(f"- Virginica has the largest petal dimensions")
    print(f"- Versicolor is intermediate in most measurements")
    
    return species_means

def create_visualizations(df):
    """
    Task 3: Create various visualizations
    """
    print("\n" + "="*50)
    print("🎨 DATA VISUALIZATIONS")
    print("="*50)
    
    # Create a figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Analysis Visualizations', fontsize=16, fontweight='bold')
    
    # 1. Line chart (simulating trends by index order)
    print("\n1. Creating line chart...")
    axes[0, 0].plot(df.index[:50], df['sepal length (cm)'][:50], label='Sepal Length', marker='o')
    axes[0, 0].plot(df.index[:50], df['petal length (cm)'][:50], label='Petal Length', marker='s')
    axes[0, 0].set_title('Trend of Sepal and Petal Length (First 50 Samples)')
    axes[0, 0].set_xlabel('Sample Index')
    axes[0, 0].set_ylabel('Length (cm)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Bar chart - average measurements by species
    print("2. Creating bar chart...")
    species_means = df.groupby('species').mean()
    measurements = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    
    x = np.arange(len(species_means.index))
    width = 0.2
    
    for i, measurement in enumerate(measurements):
        axes[0, 1].bar(x + i*width, species_means[measurement], width, label=measurement)
    
    axes[0, 1].set_title('Average Measurements by Species')
    axes[0, 1].set_xlabel('Species')
    axes[0, 1].set_ylabel('Measurement (cm)')
    axes[0, 1].set_xticks(x + width*1.5)
    axes[0, 1].set_xticklabels(species_means.index)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Histogram - distribution of sepal length
    print("3. Creating histogram...")
    axes[1, 0].hist(df['sepal length (cm)'], bins=15, alpha=0.7, color='skyblue', edgecolor='black')
    axes[1, 0].set_title('Distribution of Sepal Length')
    axes[1, 0].set_xlabel('Sepal Length (cm)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Scatter plot - sepal length vs petal length
    print("4. Creating scatter plot...")
    colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
    
    for species in df['species'].unique():
        species_data = df[df['species'] == species]
        axes[1, 1].scatter(species_data['sepal length (cm)'], 
                          species_data['petal length (cm)'], 
                          label=species, 
                          alpha=0.7,
                          c=colors[species])
    
    axes[1, 1].set_title('Sepal Length vs Petal Length by Species')
    axes[1, 1].set_xlabel('Sepal Length (cm)')
    axes[1, 1].set_ylabel('Petal Length (cm)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('iris_analysis_visualizations.png', dpi=300, bbox_inches='tight')
    print("✅ Visualizations saved as 'iris_analysis_visualizations.png'")
    plt.show()
    
    # Additional seaborn pairplot for comprehensive view
    print("\nCreating comprehensive pairplot...")
    sns.pairplot(df, hue='species', diag_kind='hist', palette='husl')
    plt.suptitle('Pairplot of Iris Dataset Features', y=1.02)
    plt.savefig('iris_pairplot.png', dpi=300, bbox_inches='tight')
    print("✅ Pairplot saved as 'iris_pairplot.png'")
    plt.show()

def main():
    """
    Main function to run the complete analysis
    """
    print("🌷 IRIS DATASET ANALYSIS PROGRAM")
    print("="*50)
    
    # Task 1: Load and explore dataset
    df = load_and_explore_dataset()
    if df is None:
        return
    
    df = explore_data(df)
    
    # Task 2: Basic analysis
    species_means = basic_analysis(df)
    
    # Task 3: Visualizations
    create_visualizations(df)
    
    print("\n" + "="*50)
    print("🎉 ANALYSIS COMPLETE!")
    print("="*50)
    print("Summary of actions performed:")
    print("✅ Dataset loaded and explored")
    print("✅ Missing values handled")
    print("✅ Statistical analysis completed")
    print("✅ Multiple visualizations created and saved")
    print("\nThe following files were created:")
    print("- iris_analysis_visualizations.png")
    print("- iris_pairplot.png")

if _name_ == "_main_":
    main()