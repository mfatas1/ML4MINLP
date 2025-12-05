#!/usr/bin/env python3

import json
import numpy as np
from .model_utils import parse_pyomo_model, identify_nonlinear_constraints, var_bounds_map
from .feasibility import label_constraint_samples
from .sampling_methods import constraint_boundary_sampling, constraint_lhs_sampling, constraint_knn_quasi_newton_sampling, constraint_ensemble_adaptive_sampling, add_binary_aware_boundary_samples

def sampling(model_file, max_samples_per_constraint=None, sampling_method="boundary"):
    pyomo_model = parse_pyomo_model(model_file)
    nonlinear_constraints = identify_nonlinear_constraints(pyomo_model)
    if not nonlinear_constraints:
        return {}
    var_bounds_map_obj = var_bounds_map(pyomo_model)
    if sampling_method == "boundary":
        constraint_samples = constraint_boundary_sampling(var_bounds_map_obj, nonlinear_constraints, max_samples_per_constraint, seed=42)
    elif sampling_method == "lhs":
        constraint_samples = constraint_lhs_sampling(var_bounds_map_obj, nonlinear_constraints, n_samples_per_constraint=max_samples_per_constraint or 100, seed=42)
    elif sampling_method == "knn":
        base_n = max_samples_per_constraint or 100
        base_samples = constraint_lhs_sampling(var_bounds_map_obj, nonlinear_constraints, n_samples_per_constraint=base_n, seed=42)
        added = constraint_knn_quasi_newton_sampling(var_bounds_map_obj, nonlinear_constraints, base_samples)
        constraint_samples = {}
        for info in nonlinear_constraints:
            name = info["name"]
            merged = list(base_samples.get(name, []))
            if name in added:
                for idx, s in enumerate(added[name]):
                    merged.append({**dict(s), 'sample_id': len(merged), 'is_knn': True})
            constraint_samples[name] = merged
    elif sampling_method == "ensemble":
        base_n = max_samples_per_constraint or 100
        base_samples = constraint_lhs_sampling(var_bounds_map_obj, nonlinear_constraints, n_samples_per_constraint=base_n, seed=42)
        added = constraint_ensemble_adaptive_sampling(var_bounds_map_obj, nonlinear_constraints, base_samples, n_iters=5, seed=42)
        constraint_samples = {}
        for info in nonlinear_constraints:
            name = info["name"]
            merged = list(base_samples.get(name, []))
            if name in added:
                for idx, s in enumerate(added[name]):
                    merged.append({**dict(s), 'sample_id': len(merged)})
            constraint_samples[name] = merged
    else:
        raise ValueError(f"Unknown sampling method: {sampling_method}")
    
    constraint_samples = add_binary_aware_boundary_samples(
        constraint_samples, var_bounds_map_obj, nonlinear_constraints,
        n_boundary_samples=50, seed=42
    )
    
    all_datasets = {}
    for info in nonlinear_constraints:
        samples = constraint_samples.get(info["name"], [])
        if samples:
            all_datasets[info["name"]] = label_constraint_samples(info, samples)
    return all_datasets

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Constraint sampling for MINLPLib NLP problems')
    parser.add_argument('model_file', nargs='?', default='alkyl.py', help='Path to Pyomo model file')
    parser.add_argument('--max-samples', type=int, default=None, help='Maximum number of samples per constraint')
    parser.add_argument('--limited', action='store_true', help='Run with limited samples (50)')
    parser.add_argument('--method', choices=['boundary', 'lhs', 'knn', 'ensemble'], default='boundary', help='Sampling method')
    parser.add_argument('--output', type=str, default=None, help='Output file to save sampling results (JSON format)')
    args = parser.parse_args()
    datasets = sampling(args.model_file, max_samples_per_constraint=50 if args.limited else args.max_samples, sampling_method=args.method)
    print(f"\nGenerated datasets:")
    for constraint_name, dataset in datasets.items():
        print(f"  {constraint_name}: {len(dataset)} samples")
    if args.output:
        def convert_to_serializable(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj
        serializable_datasets = convert_to_serializable(datasets)
        with open(args.output, 'w') as f:
            json.dump(serializable_datasets, f, indent=2)
        print(f"\nSaved results to {args.output}")
