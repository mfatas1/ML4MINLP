#!/usr/bin/env python3
"""
Benchmark comparison script to compare different solution methods:
1. MILP (tree approximation only)
2. MILP + PGD repair
3. MILP + IPOPT repair (NLP repair)
4. IPOPT on original problem (direct solve)

Also supports comparing different approximation methods (trees vs neural networks).
"""

import time
import warnings
import numpy as np
from pyomo.environ import SolverFactory, value, Var, Objective, TerminationCondition, Constraint

try:
    from .model_utils import parse_pyomo_model, identify_all_constraints, var_bounds_map, infer_variable_bounds
    from .pgd_repair import check_feasibility
    from .nlp_repair import repair_with_nlp
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from ml4minlp.model_utils import parse_pyomo_model, identify_all_constraints, var_bounds_map, infer_variable_bounds
    from ml4minlp.pgd_repair import check_feasibility
    from ml4minlp.nlp_repair import repair_with_nlp

import logging
pyomo_logger = logging.getLogger('pyomo.core')
pyomo_logger.setLevel(logging.ERROR)
warnings.filterwarnings('ignore', message='.*Setting Var.*to a value.*not in domain.*')
warnings.filterwarnings('ignore', message='.*W1001.*')


def solve_original_with_ipopt(pyomo_model, verbose=True):
    """
    Solve the original MINLP/NLP problem directly with IPOPT.
    
    Parameters
    ----------
    pyomo_model : ConcreteModel
        Original Pyomo model
    verbose : bool
        Print solver output
    
    Returns
    -------
    result : dict
        Contains:
        - 'success': bool
        - 'solution': dict (var_name -> value)
        - 'objective_value': float
        - 'cpu_time': float
        - 'solver_status': str
        - 'feasibility_info': dict
    """
    start_time = time.time()
    
    has_integers = False
    for v in pyomo_model.component_data_objects(Var, descend_into=True):
        if v.is_binary() or v.is_integer():
            has_integers = True
            break
    
    if has_integers:
        if verbose:
            print("Warning: Model has integer variables. IPOPT cannot handle integers directly.")
            print("  Attempting to solve as continuous relaxation (integers treated as continuous)...")
    
    solver = SolverFactory('ipopt')
    if solver is None or not solver.available():
        return {
            'success': False,
            'solution': {},
            'objective_value': None,
            'cpu_time': time.time() - start_time,
            'solver_status': 'ipopt_not_available',
            'feasibility_info': {'is_feasible': False, 'num_violated': -1},
            'error': 'IPOPT not available'
        }
    
    if verbose:
        print("Solving original problem directly with IPOPT...")
    
    try:
        result = solver.solve(pyomo_model, tee=verbose)
        solve_time = time.time() - start_time
        
        solver_status = str(result.solver.status)
        termination_condition = str(result.solver.termination_condition)
        
        solution = {}
        for v in pyomo_model.component_data_objects(Var, descend_into=True):
            if v.value is not None:
                solution[v.name] = value(v)
        
        obj_value = None
        for obj in pyomo_model.component_objects(Objective, active=True):
            for idx in obj:
                obj_value = value(obj[idx].expr)
                break
            if obj_value is not None:
                break
        
        var_list = list(pyomo_model.component_data_objects(Var, descend_into=True))
        all_constraints = identify_all_constraints(pyomo_model)
        feas_info = check_feasibility(solution, all_constraints, var_list)
        
        success = (solver_status == 'ok' and 
                  termination_condition in ['optimal', 'locallyOptimal', 'feasible'])
        
        if verbose:
            print(f"  Solver status: {solver_status}")
            print(f"  Termination: {termination_condition}")
            print(f"  Objective: {obj_value}")
            print(f"  Feasible: {feas_info['is_feasible']}")
            print(f"  CPU time: {solve_time:.4f}s")
        
        return {
            'success': success,
            'solution': solution,
            'objective_value': obj_value,
            'cpu_time': solve_time,
            'solver_status': solver_status,
            'termination_condition': termination_condition,
            'feasibility_info': feas_info
        }
        
    except Exception as e:
        solve_time = time.time() - start_time
        if verbose:
            print(f"  Error: {e}")
        return {
            'success': False,
            'solution': {},
            'objective_value': None,
            'cpu_time': solve_time,
            'solver_status': 'error',
            'feasibility_info': {'is_feasible': False, 'num_violated': -1},
            'error': str(e)
        }


def benchmark_all_methods(model_file, 
                         max_samples_per_constraint=1000,
                         sampling_method="ensemble",
                         tree_type="oblique",
                         verbose=True,
                         save_results=False,
                         output_dir='results'):
    """
    Run all solution methods and collect comparison data.
    
    Parameters
    ----------
    model_file : str
        Path to Pyomo model file
    max_samples_per_constraint : int
        Maximum samples per constraint for tree training
    sampling_method : str
        Sampling method
    tree_type : str
        Tree type ('cart' or 'oblique')
    verbose : bool
        Print progress
    
    Returns
    -------
    results : dict
        Dictionary with results for each method
    """
    results = {}
    
    pyomo_model = parse_pyomo_model(model_file)
    var_list = list(pyomo_model.component_data_objects(Var, descend_into=True))
    all_constraints = identify_all_constraints(pyomo_model)
    
    if verbose:
        print("="*80)
        print("BOUND TIGHTENING: Inferring bounds for unbounded variables")
        print("="*80)
    infer_variable_bounds(pyomo_model, use_obbt=True, use_linear=False, use_nonlinear=False, 
                         solver_name='gurobi', padding=0.05, verbose=verbose)
    if verbose:
        print()
    
    def get_objective_value(solution_dict, model=None):
        """Compute objective value for a solution."""
        if not solution_dict:
            return None
        model_to_use = model if model is not None else pyomo_model
        var_list_to_use = list(model_to_use.component_data_objects(Var, descend_into=True))
        for v in var_list_to_use:
            if v.name in solution_dict:
                v.set_value(solution_dict[v.name])
        for obj in model_to_use.component_objects(Objective, active=True):
            for idx in obj:
                return value(obj[idx].expr)
        return None
    if verbose:
        print("\n" + "="*80)
        print("METHOD 1: Direct IPOPT solve (original problem)")
        print("="*80)
    ipopt_direct = solve_original_with_ipopt(pyomo_model, verbose=verbose)
    results['IPOPT_direct'] = {
        'objective': ipopt_direct.get('objective_value'),
        'cpu_time': ipopt_direct.get('cpu_time', 0),
        'feasible': ipopt_direct.get('feasibility_info', {}).get('is_feasible', False),
        'solution': ipopt_direct.get('solution', {}),
        'success': ipopt_direct.get('success', False)
    }
    
    if verbose:
        print("\n" + "="*80)
        print("Generating samples and training trees (shared across all methods)...")
        print("="*80)
    
    try:
        from .sampling import sampling
        from .tree_training import train_trees_for_all_constraints
        from .mlp_training import train_mlps_for_all_constraints
    except ImportError:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from ml4minlp.sampling import sampling
        from ml4minlp.tree_training import train_trees_for_all_constraints
        from ml4minlp.mlp_training import train_mlps_for_all_constraints
    
    sampling_training_start = time.time()
    
    if verbose:
        print(f"Sampling constraints ({sampling_method})...")
    datasets = sampling(
        model_file,
        max_samples_per_constraint=max_samples_per_constraint,
        sampling_method=sampling_method
    )
    if verbose:
        total_samples = sum(len(dataset) for dataset in datasets.values())
        print(f"  {total_samples} samples generated")
    
    trees = None
    mlps = None
    tree_metrics = None
    mlp_metrics = None
    
    if tree_type in ['cart', 'oblique']:
        tree_type_str = "oblique" if tree_type == "oblique" else "CART"
        if verbose:
            print(f"\nTraining {tree_type_str} trees...")
        
        if tree_type == "oblique":
            train_kwargs = {
                "max_depth": 3,
                "n_estimators": 1,
                "use_single_tree": True,
                "use_calibration": False
            }
        else:
            train_kwargs = {
                "max_depth_range": (3, 4, 5, 6),
                "min_samples_leaf_range": (10, 20, 50),
                "class_weight": {0: 1.5, 1: 1.0},
                "use_calibration": True
            }
        
        train_kwargs['n_jobs'] = -1
        train_kwargs['verbose'] = verbose
        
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
                    try:
                        from .tree_training import _count_oblique_leaves
                    except ImportError:
                        import sys
                        from pathlib import Path
                        sys.path.insert(0, str(Path(__file__).parent.parent))
                        from ml4minlp.tree_training import _count_oblique_leaves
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
    
    elif tree_type in ['mlp_relu', 'mlp_sigmoid']:
        activation = 'relu' if tree_type == 'mlp_relu' else 'logistic'
        activation_name = 'ReLU' if activation == 'relu' else 'Sigmoid'
        if verbose:
            print(f"\nTraining MLPs with {activation_name} activation...")
        
        mlps, mlp_metrics = train_mlps_for_all_constraints(
            datasets,
            activation=activation,
            hidden_layer_sizes=(20, 10),
            max_iter=500,
            alpha=0.0001,
            learning_rate='adaptive',
            use_calibration=True,
            random_state=0,
            min_val_f1=0.65,
            min_val_accuracy=0.75,
            max_iterations_without_improvement=3,
            verbose=verbose
        )
    
    sampling_training_time = time.time() - sampling_training_start
    
    if verbose:
        print("\n" + "="*80)
        print("Building and solving MIP (shared across all methods)...")
        print("="*80)
    
    try:
        from .model_utils import identify_nonlinear_constraints
        from .mip_builder import build_approximating_mip, solve_approximating_mip
    except ImportError:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from ml4minlp.model_utils import identify_nonlinear_constraints
        from ml4minlp.mip_builder import build_approximating_mip, solve_approximating_mip
    
    pyomo_model_mip = parse_pyomo_model(model_file)
    var_bounds_map_original = var_bounds_map(pyomo_model)
    for var_name, (var_orig, lb, ub) in var_bounds_map_original.items():
        var_mip = pyomo_model_mip.find_component(var_name)
        if var_mip is not None:
            if lb is not None:
                var_mip.setlb(lb)
            if ub is not None:
                var_mip.setub(ub)
    nonlinear_constraints_mip = identify_nonlinear_constraints(pyomo_model_mip)
    var_bounds_map_obj_mip = var_bounds_map(pyomo_model_mip)
    constraint_info_map = {info["name"]: info for info in nonlinear_constraints_mip}
    
    mip_build_start = time.time()
    approximation_type = 'mlp' if tree_type in ['mlp_relu', 'mlp_sigmoid'] else 'tree'
    mip_model, u_vars_dict = build_approximating_mip(
        pyomo_model_mip,
        trees_dict=trees,
        mlps_dict=mlps,
        datasets_dict=datasets,
        var_bounds_map_obj=var_bounds_map_obj_mip,
        constraint_info_map=constraint_info_map,
        relaxation_lambda=1e3,
        feasibility_threshold=0.5,
        M_factor=1.1,
        epsilon=1e-6,
        include_original_linear=True,
        use_probability=True,
        robust_buffer_rho=0.0,
        approximation_type=approximation_type,
        verbose=verbose
    )
    mip_build_time = time.time() - mip_build_start
    
    mip_solve_start = time.time()
    result, mip_solution = solve_approximating_mip(
        mip_model,
        solver_name='gurobi',
        solver_options=None,
        time_limit=300,
        verbose=False
    )
    mip_solve_time = time.time() - mip_solve_start
    
    mip_success = (str(result.solver.termination_condition) == 'optimal' and 
                   str(result.solver.status) == 'ok')
    
    if verbose and not mip_success:
        print(f"  Warning: MIP solver status: {result.solver.status}, "
              f"termination: {result.solver.termination_condition}")
    
    original_vars = {}
    if mip_success and mip_solution:
        for var in pyomo_model.component_data_objects(Var, descend_into=True):
            if var.name in mip_solution:
                val = mip_solution[var.name]
                if var.is_integer() or var.is_binary():
                    val = int(round(val))
                original_vars[var.name] = val
    
    mip_total_time = mip_build_time + mip_solve_time
    if verbose:
        print(f"MIP build time: {mip_build_time:.4f}s")
        print(f"MIP solve time: {mip_solve_time:.4f}s")
        print(f"MIP total time: {mip_total_time:.4f}s")
        
        n_vars = len(list(mip_model.component_data_objects(Var)))
        n_constraints = len(list(mip_model.component_data_objects(Constraint)))
        n_binary = sum(1 for v in mip_model.component_data_objects(Var) if v.is_binary())
        n_continuous = sum(1 for v in mip_model.component_data_objects(Var) if not v.is_binary())
        print(f"MIP model: {n_vars} variables ({n_binary} binary, {n_continuous} continuous), {n_constraints} constraints")
        
        constraint_types = {}
        for c in mip_model.component_data_objects(Constraint):
            name = c.name
            if 'leaf_selection' in name or 'feasible_leaf' in name:
                constraint_types['leaf_selection'] = constraint_types.get('leaf_selection', 0) + 1
            elif 'path' in name or 'branch' in name:
                constraint_types['path_constraints'] = constraint_types.get('path_constraints', 0) + 1
            elif 'majority' in name:
                constraint_types['majority_vote'] = constraint_types.get('majority_vote', 0) + 1
            elif 'linear' in name:
                constraint_types['linear'] = constraint_types.get('linear', 0) + 1
            else:
                constraint_types['other'] = constraint_types.get('other', 0) + 1
        print(f"  Constraint breakdown: {constraint_types}")
        
        ipopt_solution = results.get('IPOPT_direct', {}).get('solution', {})
        if ipopt_solution:
            models_to_check = trees if trees is not None else mlps
            model_type = "tree" if trees is not None else "MLP"
            if models_to_check:
                print(f"\nChecking if optimal solution is feasible according to {model_type} approximations...")
                tree_feasible = {}
                for constraint_name, (clf, cal) in models_to_check.items():
                    if constraint_name in constraint_info_map:
                        constr_info = constraint_info_map[constraint_name]
                        var_order = [v.name for v in constr_info['variables']]
                        point = np.array([[ipopt_solution.get(v, 0.0) for v in var_order]])
                        pred = clf.predict(point)[0]
                        tree_feasible[constraint_name] = (pred == 1, pred)
                
                all_tree_feasible = all(feas for feas, _ in tree_feasible.values())
                print(f"  Optimal solution {model_type}-feasible: {all_tree_feasible}")
            for constr_name, (feas, pred) in tree_feasible.items():
                status = "✓" if feas else "✗"
                print(f"    {status} {constr_name}: predicted={pred} ({'feasible' if feas else 'infeasible'})")
            
                if not all_tree_feasible:
                    print(f"\n  ⚠ WARNING: Optimal solution is NOT in {model_type}-approximated feasible region!")
                    print(f"    This means the MIP cannot find the optimal solution.")
                    print(f"    The {model_type} approximations are too restrictive and exclude the optimal region.")
                    if model_type == "tree":
                        print(f"    Consider: increasing samples, using better sampling methods, or deeper trees.")
                    else:
                        print(f"    Consider: increasing samples, using better sampling methods, or larger MLPs.")
    
    var_list = list(pyomo_model.component_data_objects(Var, descend_into=True))
    all_constraints = identify_all_constraints(pyomo_model)
    if verbose:
        print("\n" + "="*80)
        print("METHOD 2: MILP (tree approximation only)")
        print("="*80)
    
    if not mip_success or not original_vars:
        if verbose:
            print("  Warning: MIP solver did not find a solution")
        milp_obj = None
        feas_info = {'is_feasible': False, 'num_violated': -1}
        mip_success_flag = False
    else:
        milp_obj = get_objective_value(original_vars, model=pyomo_model)
        feas_info = check_feasibility(original_vars, all_constraints, var_list)
        mip_success_flag = True
        if verbose:
            ipopt_obj = results.get('IPOPT_direct', {}).get('objective')
            if ipopt_obj is not None:
                gap = abs(milp_obj - ipopt_obj) / max(abs(ipopt_obj), 1e-10) * 100
                print(f"  MIP solution: {original_vars}")
                print(f"  MIP objective: {milp_obj:.6f} (optimal: {ipopt_obj:.6f}, gap: {gap:.2f}%)")
            else:
                print(f"  MIP solution: {original_vars}")
                print(f"  MIP objective: {milp_obj:.6f}")
            print(f"  Feasible: {feas_info.get('is_feasible', False)}")
            if not feas_info.get('is_feasible', True):
                print(f"  Violated constraints: {feas_info.get('num_violated', 0)}")
            
            if original_vars:
                models_to_check = trees if trees is not None else mlps
                model_type = "tree" if trees is not None else "MLP"
                if models_to_check:
                    print(f"\n  Checking if MIP solution is feasible according to {model_type} approximations...")
                    mip_tree_feasible = {}
                    for constraint_name, (clf, cal) in models_to_check.items():
                        if constraint_name in constraint_info_map:
                            constr_info = constraint_info_map[constraint_name]
                            var_order = [v.name for v in constr_info['variables']]
                            point = np.array([[original_vars.get(v, 0.0) for v in var_order]])
                            pred = clf.predict(point)[0]
                            mip_tree_feasible[constraint_name] = (pred == 1, pred)
                    
                    all_mip_tree_feasible = all(feas for feas, _ in mip_tree_feasible.values())
                    print(f"    MIP solution {model_type}-feasible: {all_mip_tree_feasible}")
                    for constr_name, (feas, pred) in mip_tree_feasible.items():
                        status = "✓" if feas else "✗"
                        print(f"      {status} {constr_name}: predicted={pred} ({'feasible' if feas else 'infeasible'})")
    
    results['MILP_only'] = {
        'objective': milp_obj,
        'cpu_time': sampling_training_time + mip_total_time,  # Sampling + training + MIP time
        'feasible': feas_info.get('is_feasible', False),
        'solution': original_vars.copy() if original_vars else {},  # Make a copy
        'success': mip_success_flag,
        'mip_build_time': mip_build_time,
        'mip_solve_time': mip_solve_time,
        'sampling_training_time': sampling_training_time
    }
    
    if verbose:
        print("\n" + "="*80)
        print("METHOD 3: MILP + PGD repair")
        print("="*80)
    
    if not mip_success or not original_vars:
        if verbose:
            print("  Skipping PGD repair: No MIP solution available")
        pgd_solution = {}
        pgd_feas_info = {'is_feasible': False, 'num_violated': -1}
        pgd_time = 0.0
        pgd_obj = None
    else:
        try:
            from .pgd_repair import pgd_repair_step
        except ImportError:
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).parent.parent))
            from ml4minlp.pgd_repair import pgd_repair_step
        pgd_start = time.time()
        mip_solution_for_pgd = original_vars.copy()
        var_bounds_map_original = var_bounds_map(pyomo_model)
        pgd_solution, pgd_feas_info = pgd_repair_step(
            mip_solution_for_pgd,
            all_constraints,
            var_list,
            var_bounds_map_original,
            pyomo_model,
            max_iter=500,
            verbose=verbose
        )
        pgd_time = time.time() - pgd_start
        
        for var in pyomo_model.component_data_objects(Var, descend_into=True):
            if (var.is_integer() or var.is_binary()) and var.name in pgd_solution:
                pgd_solution[var.name] = int(round(pgd_solution[var.name]))
        
        pgd_obj = get_objective_value(pgd_solution, model=pyomo_model)
    results['MILP_PGD'] = {
        'objective': pgd_obj,
        'cpu_time': sampling_training_time + mip_total_time + pgd_time,
        'feasible': pgd_feas_info.get('is_feasible', False),
        'solution': pgd_solution.copy(),
        'success': True,
        'repair_time': pgd_time,
        'mip_build_time': mip_build_time,
        'mip_solve_time': mip_solve_time,
        'sampling_training_time': sampling_training_time
    }
    if verbose:
        print("\n" + "="*80)
        print("METHOD 4: MILP + IPOPT repair (NLP repair)")
        print("="*80)
    
    if not mip_success or not original_vars:
        if verbose:
            print("  Skipping NLP repair: No MIP solution available")
        nlp_result = {'success': False, 'repaired_solution': {}, 'feasibility_info': {'is_feasible': False}}
        nlp_time = 0.0
        nlp_obj = None
    else:
        nlp_start = time.time()
        mip_solution_for_nlp = original_vars.copy()
        nlp_result = repair_with_nlp(
            pyomo_model,
            mip_solution_for_nlp,
            constraint_info_list=all_constraints,
            nlp_solver='ipopt',
            repair_mode='auto',
            verbose=verbose,
            track_history=False
        )
        nlp_time = time.time() - nlp_start
        
        if nlp_result['success']:
            nlp_solution = nlp_result['repaired_solution']
            for var in pyomo_model.component_data_objects(Var, descend_into=True):
                if (var.is_integer() or var.is_binary()) and var.name in nlp_solution:
                    nlp_solution[var.name] = int(round(nlp_solution[var.name]))
            
            nlp_obj = get_objective_value(nlp_solution, model=pyomo_model)
            results['MILP_IPOPT'] = {
                'objective': nlp_obj,
                'cpu_time': sampling_training_time + mip_total_time + nlp_time,
                'feasible': nlp_result['feasibility_info'].get('is_feasible', False),
                'solution': nlp_solution.copy(),
                'success': True,
                'repair_time': nlp_time,
                'mip_build_time': mip_build_time,
                'mip_solve_time': mip_solve_time,
                'sampling_training_time': sampling_training_time
            }
        else:
            results['MILP_IPOPT'] = {
                'objective': None,
                'cpu_time': sampling_training_time + mip_total_time + nlp_time,
                'feasible': False,
                'solution': {},
                'success': False,
                'repair_time': nlp_time,
                'mip_build_time': mip_build_time,
                'mip_solve_time': mip_solve_time,
                'sampling_training_time': sampling_training_time
            }
    
    if save_results:
        from pathlib import Path
        try:
            from .results_output import save_results_json, save_results_csv
        except ImportError:
            import sys
            from pathlib import Path as PathLib
            sys.path.insert(0, str(PathLib(__file__).parent.parent))
            from ml4minlp.results_output import save_results_json, save_results_csv
        
        model_path = Path(model_file)
        model_name = model_path.stem
        
        metadata = {
            'model_file': str(model_file),
            'max_samples_per_constraint': max_samples_per_constraint,
            'sampling_method': sampling_method,
            'tree_type': tree_type
        }
        
        save_results_json(results, model_name, output_dir, metadata)
        save_results_csv(results, model_name, output_dir, metadata)
    
    return results


def print_comparison_table(results):
    """Print a formatted comparison table."""
    print("\n" + "="*80)
    print("COMPARISON TABLE")
    print("="*80)
    print(f"{'Method':<20} {'Objective':<15} {'Total Time (s)':<15} {'Repair Time (s)':<15} {'Feasible':<10} {'Status':<10}")
    print("-"*95)
    
    for method_name, data in results.items():
        obj_str = f"{data['objective']:.6f}" if data['objective'] is not None else "N/A"
        time_str = f"{data['cpu_time']:.4f}"
        repair_time_str = f"{data.get('repair_time', 0.0):.4f}" if 'repair_time' in data else "N/A"
        feas_str = "✓" if data['feasible'] else "✗"
        status_str = "Success" if data['success'] else "Failed"
        
        print(f"{method_name:<20} {obj_str:<15} {time_str:<15} {repair_time_str:<15} {feas_str:<10} {status_str:<10}")
    
    print("="*95)
    print("\nNote: 'Total Time' includes sampling+training + MIP build+solve time + repair time (if applicable)")
    print("      'Repair Time' shows only the repair step time")


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    try:
        from .results_output import save_results_json, save_results_csv
    except ImportError:
        # Handle case when run directly (not as module)
        import sys
        from pathlib import Path as PathLib
        sys.path.insert(0, str(PathLib(__file__).parent.parent))
        from ml4minlp.results_output import save_results_json, save_results_csv
    
    parser = argparse.ArgumentParser(
        description='Benchmark comparison of different solution methods'
    )
    parser.add_argument('model_file', nargs='?', default='docs/models/model.py',
                       help='Path to Pyomo model file')
    parser.add_argument('--max-samples', type=int, default=500,
                       help='Maximum samples per constraint')
    parser.add_argument('--sampling-method', choices=['boundary', 'lhs', 'knn', 'ensemble'],
                       default='knn', help='Sampling method')
    parser.add_argument('--tree-type', choices=['cart', 'oblique', 'mlp_relu', 'mlp_sigmoid'], default='oblique',
                       help='Approximation type: cart, oblique, mlp_relu, or mlp_sigmoid (default: oblique)')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Directory to save results (default: results)')
    parser.add_argument('--save-json', action='store_true',
                       help='Save results to JSON file')
    parser.add_argument('--save-csv', action='store_true',
                       help='Save results to CSV file')
    parser.add_argument('--verbose', action='store_true',
                       help='Print detailed logs (sampling, training, solver output)')
    
    args = parser.parse_args()
    
    results = benchmark_all_methods(
        args.model_file,
        max_samples_per_constraint=args.max_samples,
        sampling_method=args.sampling_method,
        tree_type=args.tree_type,
        verbose=args.verbose
    )
    
    print_comparison_table(results)
    
    if args.save_json or args.save_csv:
        model_path = Path(args.model_file)
        model_name = model_path.stem
        
        metadata = {
            'model_file': str(args.model_file),
            'max_samples_per_constraint': args.max_samples,
            'sampling_method': args.sampling_method,
            'tree_type': args.tree_type
        }
        
        if args.save_json:
            json_file = save_results_json(results, model_name, args.output_dir, metadata)
            print(f"\nResults saved to: {json_file}")
        
        if args.save_csv:
            csv_file = save_results_csv(results, model_name, args.output_dir, metadata)
            print(f"Results saved to: {csv_file}")

