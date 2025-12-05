#!/usr/bin/env python3
"""
Main script for CART-based MIP approximation and solving.
"""

import argparse
import numpy as np
from pyomo.core import Var, Constraint, Objective
from .model_utils import parse_pyomo_model, identify_nonlinear_constraints, identify_all_constraints, var_bounds_map
from .sampling import sampling
from .tree_training import train_trees_for_all_constraints
from .mip_builder import build_approximating_mip, solve_approximating_mip
from .pgd_repair import pgd_repair_step, check_feasibility
from .nlp_repair import repair_with_nlp


def solve_with_cart_mip(model_file, max_samples_per_constraint=200, sampling_method="boundary",
                        max_depth_range=(3, 4, 5, 6), min_samples_leaf_range=(10, 20, 50),
                        class_weight={0: 1.5, 1: 1.0}, use_calibration=True,
                        relaxation_lambda=1e3, feasibility_threshold=0.5,
                        robust_buffer_rho=0.0, M_factor=1.1, epsilon=1e-6,
                        solver_name='gurobi', solver_time_limit=300,
                        use_pgd_repair=False, pgd_max_iter=100, pgd_step_size=0.1, pgd_mu=100.0,
                        use_nlp_repair=True, nlp_solver='ipopt', nlp_repair_mode='auto',
                        verbose=True,
                        tree_type="cart", oblique_max_depth=3, oblique_n_estimators=50,
                        precomputed_datasets=None, precomputed_trees=None):
    """
    Complete pipeline: sample -> train CART -> build MIP -> solve -> repair.
    
    Parameters:
    -----------
    model_file : str
        Path to Pyomo model file
    max_samples_per_constraint : int
        Maximum number of samples per constraint
    sampling_method : str
        Sampling method ('boundary', 'lhs', 'knn', 'ensemble')
    max_depth_range : tuple
        Range of max_depth values for grid search
    min_samples_leaf_range : tuple
        Range of min_samples_leaf values for grid search
    class_weight : dict
        Class weights for cost-sensitive learning
    use_calibration : bool
        Whether to use calibrated probabilities
    relaxation_lambda : float
        Penalty weight for slack variables
    feasibility_threshold : float
        Threshold for feasibility
    robust_buffer_rho : float
        Robust threshold buffering (0 = none)
    M_factor : float
        Factor for big-M
    epsilon : float
        Small constant for strict inequalities
    solver_name : str
        MIP solver name
    solver_time_limit : float
        Time limit for MIP solver
    use_pgd_repair : bool
        Whether to perform PGD repair
    pgd_max_iter : int
        Maximum PGD iterations
    pgd_step_size : float
        PGD step size
    pgd_mu : float
        Penalty parameter for constraint violations (larger = more aggressive feasibility repair)
    verbose : bool
        Whether to print progress
        
    Returns:
    --------
    result : dict
        Dictionary with results including solution, feasibility info, etc.
    """
    # Step 1: Parse model
    if verbose:
        print("Parsing model...")
    pyomo_model = parse_pyomo_model(model_file)
    nonlinear_constraints = identify_nonlinear_constraints(pyomo_model)
    var_bounds_map_obj = var_bounds_map(pyomo_model)
    
    if not nonlinear_constraints:
        print("No nonlinear constraints found. Exiting.")
        return None
    
    constraint_info_map = {info["name"]: info for info in nonlinear_constraints}
    
    if verbose:
        print(f"Found {len(nonlinear_constraints)} nonlinear constraints")
    
    # Step 2: Sample constraints (or use precomputed)
    if precomputed_datasets is not None:
        datasets = precomputed_datasets
        if verbose:
            total_samples = sum(len(dataset) for dataset in datasets.values())
            print(f"Using precomputed datasets: {total_samples} samples")
    else:
        if verbose:
            print(f"\nSampling constraints ({sampling_method})...")
        datasets = sampling(
            model_file,
            max_samples_per_constraint=max_samples_per_constraint,
            sampling_method=sampling_method
        )
        if verbose:
            total_samples = sum(len(dataset) for dataset in datasets.values())
            print(f"  {total_samples} samples generated")
    
    # Step 3: Train trees (or use precomputed)
    if precomputed_trees is not None:
        trees = precomputed_trees
        if verbose:
            tree_type_str = "oblique" if tree_type == "oblique" else "CART"
            print(f"Using precomputed {tree_type_str} trees")
            for name, (clf, _) in trees.items():
                if tree_type == "cart":
                    print(f"  {name}: depth={clf.tree_.max_depth}, leaves={clf.tree_.n_leaves}")
                else:
                    from .tree_training import _count_oblique_leaves
                    n_leaves = _count_oblique_leaves(clf.estimators_[0])
                    print(f"  {name}: n_estimators={len(clf.estimators_)}, leaves={n_leaves}")
    else:
        tree_type_str = "CART" if tree_type == "cart" else "oblique"
        if verbose:
            print(f"\nTraining {tree_type_str} trees...")
        
        # Prepare training kwargs based on tree type
        if tree_type == "cart":
            train_kwargs = {
                "max_depth_range": max_depth_range,
                "min_samples_leaf_range": min_samples_leaf_range,
                "class_weight": class_weight,
                "use_calibration": use_calibration
            }
        else:  # oblique
            train_kwargs = {
                "max_depth": oblique_max_depth,
                "n_estimators": oblique_n_estimators,
                "use_calibration": use_calibration
            }
        
        trees, tree_metrics = train_trees_for_all_constraints(
            datasets,
            tree_type=tree_type,
            **train_kwargs
        )
        if verbose:
            for name, (clf, _) in trees.items():
                if tree_type == "cart":
                    print(f"  {name}: depth={clf.tree_.max_depth}, leaves={clf.tree_.n_leaves}")
                else:
                    # For oblique trees, count leaves (handle both single trees and bagging)
                    from .tree_training import _count_oblique_leaves
                    if hasattr(clf, 'estimators_'):
                        n_leaves = _count_oblique_leaves(clf.estimators_[0])
                        n_estimators = len(clf.estimators_)
                    elif hasattr(clf, 'hhcart_tree'):
                        n_leaves = _count_oblique_leaves(clf.hhcart_tree)
                        n_estimators = 1
                    else:
                        n_leaves = _count_oblique_leaves(clf)
                        n_estimators = 1
                    print(f"  {name}: n_estimators={n_estimators}, leaves={n_leaves}")
    
    if not trees:
        print("No trees available. Exiting.")
        return None
    
    # Step 4: Build approximating MIP
    # Note: Robust buffering is now applied in MIP encoding, not by modifying the tree
    if verbose:
        print("\nBuilding MIP model...")
    mip_model, u_vars_dict = build_approximating_mip(
        pyomo_model,
        trees,
        datasets,
        var_bounds_map_obj,
        constraint_info_map,
        relaxation_lambda=relaxation_lambda,
        feasibility_threshold=feasibility_threshold,
        M_factor=M_factor,
        epsilon=epsilon,
        include_original_linear=True,
        use_probability=use_calibration,
        robust_buffer_rho=robust_buffer_rho
    )
    
    if verbose:
        n_vars = len(list(mip_model.component_data_objects(Var)))
        n_constraints = len(list(mip_model.component_data_objects(Constraint)))
        n_linear = getattr(mip_model, '_n_linear_constraints', 0)
        print(f"  MIP model: {n_vars} variables, {n_constraints} constraints")
        if n_linear > 0:
            print(f"    Linear constraints: {n_linear} included")
    
    # Step 5: Solve MIP
    if verbose:
        print(f"\nSolving MIP ({solver_name})...")
    result, solution = solve_approximating_mip(
        mip_model,
        solver_name=solver_name,
        solver_options=None,
        time_limit=solver_time_limit,
        verbose=False  # Suppress solver verbose output
    )
    
    if verbose:
        if hasattr(result.solver, 'termination_condition'):
            print(f"  {result.solver.termination_condition}")
    
    # Extract original variable values from solution
    original_vars = {}
    for var in pyomo_model.component_data_objects(Var, descend_into=True):
        if var.name in solution:
            original_vars[var.name] = solution[var.name]
    
    # Step 6: Repair (optional - PGD or NLP)
    repaired_solution = original_vars.copy()
    feasibility_info = None
    
    if (use_pgd_repair or use_nlp_repair) and original_vars:
        var_list = list(pyomo_model.component_data_objects(Var, descend_into=True))
        all_constraints = identify_all_constraints(pyomo_model)
        
        if use_nlp_repair:
            # NLP-based repair (more robust)
            if verbose:
                print("\nNLP repair (IPOPT)...")
            
            nlp_result = repair_with_nlp(
                pyomo_model,
                original_vars,
                constraint_info_list=all_constraints,
                nlp_solver=nlp_solver,
                repair_mode=nlp_repair_mode,
                verbose=verbose,
                track_history=False
            )
            
            if nlp_result['success']:
                repaired_solution = nlp_result['repaired_solution']
                feasibility_info = nlp_result['feasibility_info']
                if verbose:
                    print(f"  NLP repair successful: objective = {nlp_result.get('objective_value', 'N/A')}")
                    print(f"  Feasibility: {feasibility_info['is_feasible']} "
                          f"({feasibility_info['num_violated']} violations)")
            else:
                if verbose:
                    print(f"  NLP repair failed: {nlp_result.get('solver_status', 'unknown error')}")
                    if 'error' in nlp_result:
                        print(f"  Error: {nlp_result['error']}")
                # Fall back to original solution
                repaired_solution = original_vars.copy()
                feasibility_info = check_feasibility(original_vars, all_constraints, var_list)
        
        if use_pgd_repair:
            # PGD repair (can be used alone or as fallback/refinement after NLP)
            if verbose:
                print("\nPGD repair...")
            
            repaired_solution, feasibility_info = pgd_repair_step(
                repaired_solution,  # Start from NLP result if available
                all_constraints,
                var_list,
                var_bounds_map_obj,
                pyomo_model,
                max_iter=pgd_max_iter,
                step_size=pgd_step_size,
                mu=pgd_mu,
                use_momentum=True,
                momentum_beta=0.8,
                use_second_order=False,
                verbose=verbose,
                track_history=False
            )
    else:
        # Just check feasibility without repair
        if original_vars:
            var_list = list(pyomo_model.component_data_objects(Var, descend_into=True))
            # Check feasibility against ALL constraints
            all_constraints = identify_all_constraints(pyomo_model)
            feasibility_info = check_feasibility(
                original_vars, all_constraints, var_list
            )
            if verbose and not feasibility_info['is_feasible']:
                print(f"\n[Warning] Solution violates {feasibility_info['num_violated']} constraints")
    
    # Compile results
    tree_summary = {}
    for name, (clf, _) in trees.items():
        if tree_type == "cart":
            tree_summary[name] = (clf.tree_.max_depth, clf.tree_.n_leaves)
        else:
            from .tree_training import _count_oblique_leaves
            n_leaves = _count_oblique_leaves(clf.estimators_[0])
            tree_summary[name] = (oblique_max_depth, n_leaves, len(clf.estimators_))
    
    results = {
        "solution": repaired_solution,
        "mip_solution": original_vars,
        "feasibility_info": feasibility_info,
        "solver_result": result,
        "trees": tree_summary,
        "tree_type": tree_type,
        "datasets": {name: len(dataset) for name, dataset in datasets.items()},
        "pyomo_model": pyomo_model
    }
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='CART-based MIP approximation solver for MINLP',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('model_file', nargs='?', default='alkyl.py',
                       help='Path to Pyomo model file')
    parser.add_argument('--max-samples', type=int, default=200,
                       help='Maximum number of samples per constraint')
    parser.add_argument('--sampling-method', choices=['boundary', 'lhs', 'knn', 'ensemble'],
                       default='boundary', help='Sampling method')
    parser.add_argument('--max-depth', type=int, nargs='+', default=[3, 4, 5, 6],
                       help='Max depth range for trees')
    parser.add_argument('--min-samples-leaf', type=int, nargs='+', default=[10, 20, 50],
                       help='Min samples per leaf range')
    parser.add_argument('--class-weight-0', type=float, default=1.0,
                       help='Class weight for infeasible class')
    parser.add_argument('--class-weight-1', type=float, default=1.0,
                       help='Class weight for feasible class')
    parser.add_argument('--relaxation-lambda', type=float, default=1e3,
                       help='Penalty weight for slack variables')
    parser.add_argument('--feasibility-threshold', type=float, default=0.5,
                       help='Feasibility threshold')
    parser.add_argument('--robust-buffer', type=float, default=0.0,
                       help='Robust threshold buffering (0 = none)')
    parser.add_argument('--solver', default='gurobi',
                       help='MIP solver name')
    parser.add_argument('--time-limit', type=float, default=300,
                       help='Time limit for MIP solver (seconds)')
    parser.add_argument('--no-pgd-repair', action='store_true',
                       help='Skip PGD repair step')
    parser.add_argument('--pgd-max-iter', type=int, default=500,
                       help='Maximum PGD iterations')
    parser.add_argument('--pgd-step-size', type=float, default=0.1,
                       help='PGD step size')
    parser.add_argument('--pgd-mu', type=float, default=100.0,
                       help='PGD penalty parameter (larger = more aggressive feasibility repair)')
    parser.add_argument('--use-nlp-repair', action='store_true',
                       help='Use NLP-based repair (IPOPT) instead of or in addition to PGD')
    parser.add_argument('--nlp-solver', type=str, default='ipopt',
                       help='NLP solver for repair (default: ipopt)')
    parser.add_argument('--nlp-repair-mode', choices=['auto', 'optimize', 'restore'], 
                       default='auto',
                       help='NLP repair mode: auto (choose based on feasibility), '
                            'optimize (minimize original objective), restore (minimize violations)')
    parser.add_argument('--no-calibration', action='store_true',
                       help='Disable probability calibration')
    parser.add_argument('--tree-type', choices=['cart', 'oblique'], default='cart',
                       help='Type of tree to train: cart (axis-aligned) or oblique (HHCART)')
    parser.add_argument('--oblique-max-depth', type=int, default=3,
                       help='Maximum depth for oblique trees (only used with --tree-type oblique)')
    parser.add_argument('--oblique-n-estimators', type=int, default=50,
                       help='Number of trees in bagging ensemble for oblique trees (only used with --tree-type oblique)')
    
    args = parser.parse_args()
    
    # Print header
    print("=" * 80)
    print("CART-based MIP Approximation Solver")
    print("=" * 80)
    
    results = solve_with_cart_mip(
        args.model_file,
        max_samples_per_constraint=args.max_samples,
        sampling_method=args.sampling_method,
        max_depth_range=tuple(args.max_depth),
        min_samples_leaf_range=tuple(args.min_samples_leaf),
        class_weight={0: args.class_weight_0, 1: args.class_weight_1},
        use_calibration=not args.no_calibration,
        relaxation_lambda=args.relaxation_lambda,
        feasibility_threshold=args.feasibility_threshold,
        robust_buffer_rho=args.robust_buffer,
        solver_name=args.solver,
        solver_time_limit=args.time_limit,
        use_pgd_repair=not args.no_pgd_repair,
        pgd_max_iter=args.pgd_max_iter,
        pgd_step_size=args.pgd_step_size,
        pgd_mu=args.pgd_mu,
        use_nlp_repair=args.use_nlp_repair,
        nlp_solver=args.nlp_solver,
        nlp_repair_mode=args.nlp_repair_mode,
        verbose=True,
        tree_type=args.tree_type,
        oblique_max_depth=args.oblique_max_depth,
        oblique_n_estimators=args.oblique_n_estimators
    )
    
    if results:
        print("\n" + "=" * 80)
        print("Results:")
        print("=" * 80)
        
        # Print solution values
        if results['solution']:
            print("\nSolution:")
            for var_name, var_value in sorted(results['solution'].items()):
                if not var_name.startswith('z_') and not var_name.startswith('y_'):
                    print(f"  {var_name} = {var_value:.6f}")
            
            # Print objective value
            if 'pyomo_model' in results:
                try:
                    pyomo_model = results['pyomo_model']
                    for obj in pyomo_model.component_objects(Objective, active=True, descend_into=True):
                        for idx in obj:
                            for var in pyomo_model.component_data_objects(Var, descend_into=True):
                                if var.name in results['solution']:
                                    var.set_value(results['solution'][var.name])
                            from pyomo.core import value
                            obj_value = value(obj[idx].expr)
                            print(f"  Objective = {obj_value:.6f}")
                            break
                        break
                except:
                    pass
        
        if results['feasibility_info']:
            status = "✓ Feasible" if results['feasibility_info']['is_feasible'] else "✗ Infeasible"
            print(f"\n{status}")
            if results['feasibility_info']['num_violated'] > 0:
                print(f"  {results['feasibility_info']['num_violated']} constraints violated")

