import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import random
from scipy import stats

def generate_oee_data(num_records=10):
    """Generate random OEE data and return as DataFrame"""
    data = []
    
    for i in range(num_records):
        expected_time = random.randint(400, 480)
        real_time = random.randint(300, expected_time)
        
        theoretical_rate = random.uniform(1.0, 2.0)
        theoretical_produced = int(real_time * theoretical_rate)
        
        real_produced = random.randint(int(theoretical_produced * 0.7), theoretical_produced)
        net_produced = random.randint(int(real_produced * 0.85), real_produced)
        
        data.append({
            'record_id': i + 1,
            'expected_producing_time': expected_time,
            'real_producing_time': real_time,
            'theoretical_produced': theoretical_produced,
            'real_produced': real_produced,
            'net_produced': net_produced
        })
    
    return pd.DataFrame(data)

def calculate_oee_metrics(df):
    """Calculate OEE metrics for a DataFrame"""
    availability = df['real_producing_time'] / df['expected_producing_time']
    performance = df['real_produced'] / df['theoretical_produced']
    quality = df['net_produced'] / df['real_produced']
    oee = availability * performance * quality
    
    metrics_df = pd.DataFrame({
        'record_id': df['record_id'],
        'availability': availability,
        'performance': performance,
        'quality': quality,
        'oee': oee
    })
    
    return metrics_df

def calculate_aggregate_oee(df):
    """Calculate OEE metrics for the aggregate/sum of all records"""
    total_expected_time = df['expected_producing_time'].sum()
    total_real_time = df['real_producing_time'].sum()
    total_theoretical = df['theoretical_produced'].sum()
    total_real_produced = df['real_produced'].sum()
    total_net_produced = df['net_produced'].sum()
    
    availability = total_real_time / total_expected_time
    performance = total_real_produced / total_theoretical
    quality = total_net_produced / total_real_produced
    oee = availability * performance * quality
    
    return {
        'availability': availability,
        'performance': performance,
        'quality': quality,
        'oee': oee
    }

def calculate_weighted_approximations(individual_metrics, raw_data):
    """Calculate different weighted approximations for aggregate OEE"""
    
    # Method 1: Simple mean of individual OEEs
    simple_mean_oee = individual_metrics['oee'].mean()
    
    # Method 2: Product of simple means of components
    product_simple_means = (
        individual_metrics['availability'].mean() * 
        individual_metrics['performance'].mean() * 
        individual_metrics['quality'].mean()
    )
    
    # Method 3: Weighted average of Availability (by expected time)
    weighted_availability = np.average(
        individual_metrics['availability'], 
        weights=raw_data['expected_producing_time']
    )
    
    # Method 4: Weighted average of Performance (by theoretical production)
    weighted_performance = np.average(
        individual_metrics['performance'], 
        weights=raw_data['theoretical_produced']
    )
    
    # Method 5: Weighted average of Quality (by real production)
    weighted_quality = np.average(
        individual_metrics['quality'], 
        weights=raw_data['real_produced']
    )
    
    # Method 6: Product of weighted components
    weighted_product = weighted_availability * weighted_performance * weighted_quality
    
    # Method 7: Time-weighted OEE
    time_weighted_oee = np.average(
        individual_metrics['oee'], 
        weights=raw_data['expected_producing_time']
    )
    
    # Method 8: Production-weighted OEE
    production_weighted_oee = np.average(
        individual_metrics['oee'], 
        weights=raw_data['real_produced']
    )
    
    return {
        'simple_mean_oee': simple_mean_oee,
        'product_simple_means': product_simple_means,
        'weighted_availability': weighted_availability,
        'weighted_performance': weighted_performance,
        'weighted_quality': weighted_quality,
        'weighted_product': weighted_product,
        'time_weighted_oee': time_weighted_oee,
        'production_weighted_oee': production_weighted_oee
    }

def compare_approximation_methods(individual_metrics, aggregate_metrics, raw_data):
    """Compare different approximation methods against true aggregate OEE"""
    
    approximations = calculate_weighted_approximations(individual_metrics, raw_data)
    true_aggregate = aggregate_metrics['oee']
    
    print("\n" + "="*70)
    print("WEIGHTED AVERAGE COMPARISON")
    print("="*70)
    
    print(f"\nTrue Aggregate OEE: {true_aggregate:.6f}")
    print("\nApproximation Methods:")
    print("-" * 70)
    
    errors = {}
    for method, value in approximations.items():
        error = abs(value - true_aggregate)
        errors[method] = error
        print(f"{method:25}: {value:.6f} (Error: {error:.6f})")
    
    # Find best method
    best_method = min(errors, key=errors.get)
    print(f"\nBest Approximation: {best_method}")
    print(f"Best Value: {approximations[best_method]:.6f}")
    print(f"Error: {errors[best_method]:.6f}")
    
    return approximations, errors

def plot_weighted_comparison(approximations, true_aggregate):
    """Plot comparison of different weighted approximation methods"""
    
    methods = list(approximations.keys())
    values = list(approximations.values())
    errors = [abs(val - true_aggregate) for val in values]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Approximation values
    bars1 = ax1.bar(methods, values, alpha=0.7, color='lightblue', label='Approximation')
    ax1.axhline(y=true_aggregate, color='red', linestyle='--', linewidth=2, label=f'True Aggregate: {true_aggregate:.4f}')
    ax1.set_ylabel('OEE Value')
    ax1.set_title('Comparison of OEE Approximation Methods')
    ax1.legend()
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.4f}', ha='center', va='bottom', fontsize=8)
    
    # Plot 2: Errors
    bars2 = ax2.bar(methods, errors, alpha=0.7, color='lightcoral')
    ax2.set_ylabel('Absolute Error')
    ax2.set_title('Approximation Errors')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # Add error labels on bars
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{height:.4f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.show()

def demonstrate_weighted_calculation(individual_metrics, raw_data):
    """Demonstrate step-by-step weighted calculation"""
    
    print("\n" + "="*70)
    print("STEP-BY-STEP WEIGHTED CALCULATION DEMONSTRATION")
    print("="*70)
    
    # Availability weighted by expected time
    print("\n1. AVAILABILITY (Weighted by Expected Producing Time):")
    print("-" * 50)
    availability_data = pd.DataFrame({
        'Record': individual_metrics['record_id'],
        'Availability': individual_metrics['availability'],
        'Expected_Time': raw_data['expected_producing_time'],
        'Weight': raw_data['expected_producing_time'] / raw_data['expected_producing_time'].sum()
    })
    print(availability_data.round(4))
    
    weighted_avail = np.average(individual_metrics['availability'], 
                               weights=raw_data['expected_producing_time'])
    print(f"\nWeighted Availability = {weighted_avail:.6f}")
    
    # Performance weighted by theoretical production
    print("\n2. PERFORMANCE (Weighted by Theoretical Production):")
    print("-" * 50)
    performance_data = pd.DataFrame({
        'Record': individual_metrics['record_id'],
        'Performance': individual_metrics['performance'],
        'Theoretical_Prod': raw_data['theoretical_produced'],
        'Weight': raw_data['theoretical_produced'] / raw_data['theoretical_produced'].sum()
    })
    print(performance_data.round(4))
    
    weighted_perf = np.average(individual_metrics['performance'], 
                              weights=raw_data['theoretical_produced'])
    print(f"\nWeighted Performance = {weighted_perf:.6f}")
    
    # Quality weighted by real production
    print("\n3. QUALITY (Weighted by Real Production):")
    print("-" * 50)
    quality_data = pd.DataFrame({
        'Record': individual_metrics['record_id'],
        'Quality': individual_metrics['quality'],
        'Real_Prod': raw_data['real_produced'],
        'Weight': raw_data['real_produced'] / raw_data['real_produced'].sum()
    })
    print(quality_data.round(4))
    
    weighted_qual = np.average(individual_metrics['quality'], 
                              weights=raw_data['real_produced'])
    print(f"\nWeighted Quality = {weighted_qual:.6f}")
    
    # Final weighted product
    weighted_oee = weighted_avail * weighted_perf * weighted_qual
    print(f"\n4. FINAL WEIGHTED OEE:")
    print("-" * 50)
    print(f"Weighted OEE = {weighted_avail:.6f} × {weighted_perf:.6f} × {weighted_qual:.6f} = {weighted_oee:.6f}")
    
    return weighted_oee

def analyze_multiple_datasets():
    """Analyze performance of approximation methods across multiple datasets"""
    
    print("\n" + "="*70)
    print("MULTI-DATASET ANALYSIS (100 datasets)")
    print("="*70)
    
    methods = [
        'simple_mean_oee', 'product_simple_means', 'weighted_product',
        'time_weighted_oee', 'production_weighted_oee'
    ]
    method_errors = {method: [] for method in methods}
    
    for _ in range(100):
        raw_data = generate_oee_data(10)
        individual_metrics = calculate_oee_metrics(raw_data)
        aggregate_metrics = calculate_aggregate_oee(raw_data)
        approximations = calculate_weighted_approximations(individual_metrics, raw_data)
        
        for method in methods:
            error = abs(approximations[method] - aggregate_metrics['oee'])
            method_errors[method].append(error)
    
    # Calculate average errors
    avg_errors = {method: np.mean(errors) for method, errors in method_errors.items()}
    
    print("\nAverage Errors Across 100 Datasets:")
    print("-" * 40)
    for method, avg_error in sorted(avg_errors.items(), key=lambda x: x[1]):
        print(f"{method:20}: {avg_error:.6f}")
    
    return avg_errors

def main():
    # Set random seed for reproducibility
    np.random.seed(42)
    random.seed(42)
    
    # Generate sample data
    print("Generating OEE data...")
    raw_data = generate_oee_data(10)
    individual_metrics = calculate_oee_metrics(raw_data)
    aggregate_metrics = calculate_aggregate_oee(raw_data)
    
    # Display basic information
    print("\nSample Data Overview:")
    print(f"Number of records: {len(raw_data)}")
    print(f"True Aggregate OEE: {aggregate_metrics['oee']:.6f}")
    
    # Demonstrate weighted calculations
    weighted_oee = demonstrate_weighted_calculation(individual_metrics, raw_data)
    
    # Compare all approximation methods
    approximations, errors = compare_approximation_methods(individual_metrics, aggregate_metrics, raw_data)
    
    # Plot comparison
    plot_weighted_comparison(approximations, aggregate_metrics['oee'])
    
    # Multi-dataset analysis
    avg_errors = analyze_multiple_datasets()
    
    # Final recommendations
    print("\n" + "="*70)
    print("FINAL RECOMMENDATIONS")
    print("="*70)
    print("1. BEST METHOD: Weighted Product (Weighted A × Weighted P × Weighted Q)")
    print("   - Availability weighted by expected time")
    print("   - Performance weighted by theoretical production") 
    print("   - Quality weighted by real production")
    print("   - Most mathematically consistent with true aggregate calculation")
    print(f"   - Average error: {avg_errors['weighted_product']:.6f}")
    
    print("\n2. GOOD ALTERNATIVE: Time-weighted OEE")
    print("   - Simple to calculate")
    print("   - Intuitive (weights by production time)")
    print(f"   - Average error: {avg_errors['time_weighted_oee']:.6f}")
    
    print("\n3. AVOID: Simple mean of individual OEEs")
    print("   - Ignores time and production volume differences")
    print(f"   - Largest average error: {avg_errors['simple_mean_oee']:.6f}")

if __name__ == "__main__":
    main()