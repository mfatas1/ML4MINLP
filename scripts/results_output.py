"""
Results output utilities for saving benchmark results.
"""

import json
import csv
import os
from datetime import datetime
from pathlib import Path


def save_results_json(results, model_name, output_dir='results', metadata=None):
    """
    Save benchmark results to a JSON file.
    
    Parameters:
    -----------
    results : dict
        Results dictionary from benchmark_all_methods
    model_name : str
        Name of the model (e.g., 'model', 'model2', etc.)
    output_dir : str
        Directory to save results (default: 'results')
    metadata : dict, optional
        Additional metadata to include (e.g., sampling_method, tree_type, etc.)
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Prepare output data
    output_data = {
        'model_name': model_name,
        'timestamp': datetime.now().isoformat(),
        'metadata': metadata or {},
        'results': {}
    }
    
    # Convert results to JSON-serializable format
    for method_name, method_data in results.items():
        output_data['results'][method_name] = {
            'objective': method_data.get('objective'),
            'cpu_time': method_data.get('cpu_time'),
            'feasible': method_data.get('feasible'),
            'success': method_data.get('success'),
            'repair_time': method_data.get('repair_time'),
            'mip_build_time': method_data.get('mip_build_time'),
            'mip_solve_time': method_data.get('mip_solve_time'),
            'sampling_training_time': method_data.get('sampling_training_time'),
            # Don't include full solutions in JSON (too large)
            'solution_keys': list(method_data.get('solution', {}).keys()) if method_data.get('solution') else []
        }
    
    # Save to file
    filename = output_path / f"{model_name}_results.json"
    with open(filename, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    return str(filename)


def save_results_csv(results, model_name, output_dir='results', metadata=None):
    """
    Save benchmark results to a CSV file.
    
    Parameters:
    -----------
    results : dict
        Results dictionary from benchmark_all_methods
    model_name : str
        Name of the model
    output_dir : str
        Directory to save results (default: 'results')
    metadata : dict, optional
        Additional metadata
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Prepare CSV data
    filename = output_path / f"{model_name}_results.csv"
    
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Write header
        writer.writerow(['Model', 'Method', 'Objective', 'Total Time (s)', 'Repair Time (s)', 
                        'MIP Build Time (s)', 'MIP Solve Time (s)', 'Sampling+Training Time (s)',
                        'Feasible', 'Success', 'Timestamp'])
        
        # Write metadata row
        if metadata:
            metadata_str = ', '.join([f"{k}={v}" for k, v in metadata.items()])
            writer.writerow(['Metadata', metadata_str, '', '', '', '', '', '', '', '', datetime.now().isoformat()])
        
        # Write results
        for method_name, method_data in results.items():
            writer.writerow([
                model_name,
                method_name,
                method_data.get('objective'),
                method_data.get('cpu_time'),
                method_data.get('repair_time', ''),
                method_data.get('mip_build_time', ''),
                method_data.get('mip_solve_time', ''),
                method_data.get('sampling_training_time', ''),
                method_data.get('feasible'),
                method_data.get('success'),
                datetime.now().isoformat()
            ])
    
    return str(filename)


def create_summary_table(results_dir='results', output_file='results/summary.csv'):
    """
    Create a summary CSV table aggregating all model results.
    
    Parameters:
    -----------
    results_dir : str
        Directory containing individual result JSON files
    output_file : str
        Path to output summary CSV file
    """
    results_path = Path(results_dir)
    summary_path = Path(output_file)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Collect all results
    all_results = []
    
    for json_file in results_path.glob('*_results.json'):
        with open(json_file, 'r') as f:
            data = json.load(f)
            model_name = data['model_name']
            
            for method_name, method_data in data['results'].items():
                all_results.append({
                    'model': model_name,
                    'method': method_name,
                    'objective': method_data.get('objective'),
                    'total_time': method_data.get('cpu_time'),
                    'repair_time': method_data.get('repair_time', ''),
                    'mip_build_time': method_data.get('mip_build_time', ''),
                    'mip_solve_time': method_data.get('mip_solve_time', ''),
                    'sampling_training_time': method_data.get('sampling_training_time', ''),
                    'feasible': method_data.get('feasible'),
                    'success': method_data.get('success'),
                    'timestamp': data.get('timestamp', '')
                })
    
    # Write summary CSV
    if all_results:
        with open(summary_path, 'w', newline='') as f:
            fieldnames = ['model', 'method', 'objective', 'total_time', 'repair_time',
                         'mip_build_time', 'mip_solve_time', 'sampling_training_time',
                         'feasible', 'success', 'timestamp']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        
        return str(summary_path)
    else:
        return None


def print_results_summary(results_dir='results'):
    """
    Print a summary of all results in the results directory.
    
    Parameters:
    -----------
    results_dir : str
        Directory containing result files
    """
    results_path = Path(results_dir)
    
    if not results_path.exists():
        print(f"Results directory '{results_dir}' does not exist.")
        return
    
    # Find all JSON result files
    json_files = list(results_path.glob('*_results.json'))
    
    if not json_files:
        print(f"No result files found in '{results_dir}'.")
        return
    
    print("\n" + "="*100)
    print("RESULTS SUMMARY")
    print("="*100)
    
    for json_file in sorted(json_files):
        with open(json_file, 'r') as f:
            data = json.load(f)
            model_name = data['model_name']
            timestamp = data.get('timestamp', 'Unknown')
            metadata = data.get('metadata', {})
            
            print(f"\nModel: {model_name}")
            print(f"Timestamp: {timestamp}")
            if metadata:
                print(f"Metadata: {metadata}")
            print("-" * 100)
            print(f"{'Method':<20} {'Objective':<15} {'Total Time':<12} {'Feasible':<10} {'Success':<10}")
            print("-" * 100)
            
            for method_name, method_data in data['results'].items():
                obj = method_data.get('objective')
                obj_str = f"{obj:.6f}" if obj is not None else "N/A"
                time_str = f"{method_data.get('cpu_time', 0):.4f}"
                feas = "✓" if method_data.get('feasible') else "✗"
                success = "✓" if method_data.get('success') else "✗"
                
                print(f"{method_name:<20} {obj_str:<15} {time_str:<12} {feas:<10} {success:<10}")
    
    print("\n" + "="*100)

