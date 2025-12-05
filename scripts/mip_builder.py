#!/usr/bin/env python3
"""
Build and solve the approximating MIP model with tree constraints.
"""

import numpy as np
from pyomo.environ import *
from pyomo.core import Var, Constraint, Objective, value, Reals, Binary, Integers
from pyomo.core.expr.visitor import identify_variables
from pyomo.core.expr.numeric_expr import LinearExpression
from .tree_to_mip import export_cart_to_mip, export_tree_to_mip
from sklearn.ensemble import BaggingClassifier


def _map_constraint_expr(expr, var_name_to_component, verbose=False):
    """
    Map a constraint expression from the original model to the new MIP model.
    
    Supports linear expressions including simple variables, negations, and linear combinations.
    
    Parameters:
    -----------
    expr : Pyomo expression
        Expression to map
    var_name_to_component : dict
        Dictionary mapping variable names to new MIP model variables
    verbose : bool
        Whether to print debug information
        
    Returns:
    --------
    mapped_expr : Pyomo expression or None
        Mapped expression, or None if mapping failed
    """
    try:
        if isinstance(expr, LinearExpression):
            linear_vars = expr.linear_vars
            linear_coefs = expr.linear_coefs
            constant = expr.constant
            new_vars = []
            for var in linear_vars:
                if var.name not in var_name_to_component:
                    if verbose:
                        print(f"Warning: Variable {var.name} not found in var_name_to_component")
                    return None
                new_vars.append(var_name_to_component[var.name])
            new_expr = constant
            for coef, new_var in zip(linear_coefs, new_vars):
                new_expr = new_expr + coef * new_var
            return new_expr
        
        from pyomo.core.base.var import _GeneralVarData, ScalarVar
        from pyomo.core.base.component import Component
        
        if isinstance(expr, (Var, _GeneralVarData, ScalarVar, Component)) and hasattr(expr, 'name'):
            var_name = expr.name
            if var_name in var_name_to_component:
                return var_name_to_component[var_name]
            if verbose:
                print(f"Warning: Variable {var_name} not found in var_name_to_component")
            return None
        
        if isinstance(expr, (int, float)):
            return expr
        
        vars_in_expr = list(identify_variables(expr))
        if len(vars_in_expr) == 0:
            try:
                return float(value(expr))
            except:
                return expr
        
        from pyomo.core.expr.visitor import ExpressionValueVisitor
        from pyomo.core.expr.numvalue import NumericValue
        
        try:
            from pyomo.repn.standard_repn import generate_standard_repn
            repn = generate_standard_repn(expr, compute_values=True)
            
            if repn.nonlinear_expr is None or (hasattr(repn.nonlinear_expr, 'is_constant') and repn.nonlinear_expr.is_constant()):
                new_expr = repn.constant if repn.constant is not None else 0.0
                
                for coef, var in zip(repn.linear_coefs or [], repn.linear_vars or []):
                    var_name = var.name
                    if var_name not in var_name_to_component:
                        if verbose:
                            print(f"Warning: Variable {var_name} not found in var_name_to_component")
                        return None
                    new_expr = new_expr + coef * var_name_to_component[var_name]
                
                return new_expr
        except Exception as e:
            if verbose:
                print(f"Could not extract linear representation: {e}")
        
        try:
            try:
                from pyomo.core.expr import replace_expressions
            except ImportError:
                from pyomo.core.expr.current import replace_expressions
            substitution_map = {}
            for var in vars_in_expr:
                var_name = var.name
                if var_name in var_name_to_component:
                    substitution_map[id(var)] = var_name_to_component[var_name]
                else:
                    if verbose:
                        print(f"Warning: Variable {var_name} not found for substitution")
                    return None
            
            if substitution_map:
                new_expr = replace_expressions(expr, substitution_map)
                new_vars = list(identify_variables(new_expr))
                all_mapped = all(v.name in var_name_to_component for v in new_vars)
                if all_mapped:
                    return new_expr
        except Exception as e:
            if verbose:
                print(f"Could not use expression replacement: {e}")
        
        if verbose:
            print(f"Warning: Expression cannot be mapped: {expr}")
        return None
    except Exception as e:
        if verbose:
            print(f"Error in _map_constraint_expr: {e}")
        return None


def build_approximating_mip(pyomo_model, trees_dict=None, mlps_dict=None, datasets_dict=None, var_bounds_map_obj=None,
                            constraint_info_map=None, relaxation_lambda=1e3,
                            feasibility_threshold=0.5, M_factor=1.1, epsilon=1e-6,
                            include_original_linear=True, use_probability=False,
                            robust_buffer_rho=0.0, verbose=False, approximation_type='tree'):
    """
    Build the approximating MIP model with tree or MLP constraints.
    
    Parameters:
    -----------
    pyomo_model : Pyomo model
        Original MINLP model
    trees_dict : dict, optional
        Dictionary mapping constraint names to (clf, cal) tuples (for tree-based approximation)
    mlps_dict : dict, optional
        Dictionary mapping constraint names to (clf, cal) tuples (for MLP-based approximation)
    datasets_dict : dict
        Dictionary mapping constraint names to datasets
    var_bounds_map_obj : dict
        Variable bounds map
    constraint_info_map : dict
        Dictionary mapping constraint names to constraint info dicts
    relaxation_lambda : float
        Penalty weight for slack variables (not used in strict enforcement)
    feasibility_threshold : float
        Threshold for feasibility (y_i >= threshold)
    M_factor : float
        Factor for big-M values
    epsilon : float
        Small constant for strict inequalities
    include_original_linear : bool
        Whether to include original linear constraints
    use_probability : bool
        Whether to use calibrated probabilities
    robust_buffer_rho : float
        Robust buffering parameter. When > 0, creates an inner approximation:
        L branch: x_j <= threshold - rho
        R branch: x_j >= threshold + rho + epsilon
    approximation_type : str
        Type of approximation: 'tree' or 'mlp'
        
    Returns:
    --------
    mip_model : Pyomo model
        Approximating MIP model
    u_vars_dict : dict
        Dictionary mapping constraint names to slack variables (None for strict enforcement)
    """
    mip_model = ConcreteModel()
    
    DEFAULT_LB, DEFAULT_UB = -100.0, 100.0
    
    var_name_to_component = {}
    for var_name, (var_obj, lb, ub) in var_bounds_map_obj.items():
        if var_obj.is_binary():
            new_var = Var(within=Binary)
        elif var_obj.is_integer():
            if lb is None and ub is None:
                new_var = Var(within=Integers, bounds=(DEFAULT_LB, DEFAULT_UB))
            elif lb is None:
                new_var = Var(within=Integers, bounds=(DEFAULT_LB, ub))
            elif ub is None:
                new_var = Var(within=Integers, bounds=(lb, DEFAULT_UB))
            else:
                new_var = Var(within=Integers, bounds=(lb, ub))
        else:
            if lb is None and ub is None:
                if verbose:
                    print(f"  Warning: Variable {var_name} is unbounded, using default bounds [{DEFAULT_LB}, {DEFAULT_UB}]")
                new_var = Var(within=Reals, bounds=(DEFAULT_LB, DEFAULT_UB))
            elif lb is None:
                if verbose:
                    print(f"  Warning: Variable {var_name} has no lower bound, using default [{DEFAULT_LB}, {ub}]")
                new_var = Var(within=Reals, bounds=(DEFAULT_LB, ub))
            elif ub is None:
                if verbose:
                    print(f"  Warning: Variable {var_name} has no upper bound, using default [{lb}, {DEFAULT_UB}]")
                new_var = Var(within=Reals, bounds=(lb, DEFAULT_UB))
            else:
                new_var = Var(within=Reals, bounds=(lb, ub))
        mip_model.add_component(var_name, new_var)
        var_name_to_component[var_name] = new_var
    
    for obj in pyomo_model.component_objects(Objective, active=True, descend_into=True):
        for idx in obj:
            original_obj = obj[idx]
            if original_obj is not None:
                try:
                    deg = original_obj.expr.polynomial_degree()
                    is_linear = deg is not None and deg <= 1
                    is_quadratic = deg is not None and deg <= 2
                except:
                    deg = None
                    is_linear = False
                    is_quadratic = False
                
                if not is_linear and not is_quadratic:
                    if verbose:
                        print(f"  Objective is nonlinear (degree={deg}): {original_obj.expr}")
                        print(f"  Creating linear surrogate objective using gradient...")
                    
                    var_list_orig = list(pyomo_model.component_data_objects(Var, descend_into=True))
                    reference_point = {}
                    for var in var_list_orig:
                        if var.name in var_bounds_map_obj:
                            _, lb, ub = var_bounds_map_obj[var.name]
                            if var.value is not None:
                                ref_val = value(var.value)
                                if abs(ref_val) < 1e-6:
                                    if lb is not None and ub is not None:
                                        ref_val = (lb + ub) / 2.0
                                    elif lb is not None:
                                        ref_val = max(lb + 1.0, 1.0)
                                    elif ub is not None:
                                        ref_val = min(ub - 1.0, -1.0) if ub < 0 else max(ub - 1.0, 1.0)
                                    else:
                                        ref_val = 1.0
                                reference_point[var.name] = ref_val
                            elif lb is not None and ub is not None:
                                ref_val = (lb + ub) / 2.0
                                if abs(ref_val) < 1e-6:
                                    ref_val = (lb + ub) / 2.0 + 1.0 if ub > 0 else (lb + ub) / 2.0 - 1.0
                                reference_point[var.name] = ref_val
                            elif lb is not None:
                                ref_val = max(lb + 1.0, 1.0) if lb >= 0 else lb + 1.0
                                reference_point[var.name] = ref_val
                            elif ub is not None:
                                ref_val = min(ub - 1.0, -1.0) if ub < 0 else max(ub - 1.0, 1.0)
                                reference_point[var.name] = ref_val
                            else:
                                reference_point[var.name] = 1.0
                        else:
                            reference_point[var.name] = 1.0
                    
                    from pyomo.core import value as pyomo_value
                    from .feasibility import set_sample_values
                    sample_values = [(var, reference_point[var.name]) for var in var_list_orig]
                    set_sample_values(sample_values, round_integers=True)
                    
                    try:
                        from pyomo.core.expr.calculus.derivatives import differentiate
                        from pyomo.core.expr.visitor import identify_variables
                        
                        obj_expr = original_obj.expr
                        obj_sense = original_obj.sense
                        sense_sign = 1.0 if obj_sense == minimize else -1.0
                        
                        grad_coeffs = {}
                        vars_in_obj = list(identify_variables(obj_expr))
                        for var in vars_in_obj:
                            try:
                                grad_expr = differentiate(obj_expr, wrt=var)
                                grad_val = pyomo_value(grad_expr)
                                grad_coeffs[var.name] = sense_sign * grad_val
                            except:
                                grad_coeffs[var.name] = 0.0
                        
                        linear_surrogate = 0.0
                        for var_name, coeff in grad_coeffs.items():
                            if var_name in var_name_to_component:
                                linear_surrogate += coeff * var_name_to_component[var_name]
                        
                        mip_model.obj = Objective(expr=linear_surrogate, sense=minimize)
                        mip_model._original_obj_expr = str(original_obj.expr)
                        mip_model._is_surrogate = True
                        
                        if verbose:
                            print(f"  Linear surrogate: {linear_surrogate}")
                            print(f"  (Original: {original_obj.expr})")
                    except Exception as e:
                        import warnings
                        warnings.warn(
                            f"✗ WARNING: Could not compute gradient for nonlinear objective: {original_obj.expr}\n"
                            f"  Error: {e}\n"
                            f"  Using dummy objective (0.0) - MIP will NOT optimize correctly!\n"
                            f"  Consider using NLP repair.",
                            UserWarning
                        )
                        mip_model.obj = Objective(expr=0.0, sense=minimize)
                        mip_model._original_obj_expr = str(original_obj.expr)
                        mip_model._obj_mapping_failed = True
                    break
                
                try:
                    try:
                        from pyomo.core.expr import replace_expressions
                    except ImportError:
                        from pyomo.core.expr.current import replace_expressions
                    from pyomo.core.expr.visitor import identify_variables
                    
                    vars_in_expr = list(identify_variables(original_obj.expr))
                    substitution_map = {}
                    for var in vars_in_expr:
                        var_name = var.name
                        if var_name in var_name_to_component:
                            substitution_map[id(var)] = var_name_to_component[var_name]
                        else:
                            if verbose:
                                print(f"Warning: Variable {var_name} not found for objective mapping")
                    
                    if substitution_map:
                        obj_expr = replace_expressions(original_obj.expr, substitution_map)
                        new_vars = list(identify_variables(obj_expr))
                        all_mapped = all(v.name in var_name_to_component for v in new_vars)
                        if all_mapped:
                            mip_model.obj = Objective(expr=obj_expr, sense=original_obj.sense)
                            mip_model._original_obj_expr = str(original_obj.expr)
                            if verbose:
                                print(f"  Mapped objective: {original_obj.expr} -> {obj_expr}")
                        else:
                            raise ValueError("Not all variables mapped in objective")
                    else:
                        raise ValueError("No variables found in objective")
                except Exception as e:
                    if verbose:
                        print(f"  Objective mapping exception: {e}, trying fallback...")
                    obj_expr = _map_constraint_expr(original_obj.expr, var_name_to_component, verbose=verbose)
                    if obj_expr is not None:
                        mip_model.obj = Objective(expr=obj_expr, sense=original_obj.sense)
                        mip_model._original_obj_expr = str(original_obj.expr)
                        if verbose:
                            print(f"  Mapped objective (fallback): {original_obj.expr} -> {obj_expr}")
                    else:
                        import warnings
                        warnings.warn(
                            f"✗ WARNING: Failed to map objective expression: {original_obj.expr}\n"
                            f"  Using dummy objective (0.0) - MIP will NOT optimize correctly!\n"
                            f"  This will cause poor solution quality!",
                            UserWarning
                        )
                        mip_model.obj = Objective(expr=0.0, sense=minimize)
                        mip_model._original_obj_expr = str(original_obj.expr)
                        mip_model._obj_mapping_failed = True
                break
    
    if not hasattr(mip_model, 'obj'):
        mip_model.obj = Objective(expr=0.0, sense=minimize)
    
    y_vars_dict = {}
    u_vars_dict = {}
    constraint_counter = 0
    
    mip_model._n_linear_constraints = 0
    mip_model._n_linear_failed = 0
    mip_model._failed_constraints = []
    if approximation_type == 'mlp' and mlps_dict is not None:
        from .mlp_to_mip import export_mlp_to_mip, add_mlp_constraints_to_mip
        
        for constraint_name, (clf, cal) in mlps_dict.items():
            if constraint_name not in datasets_dict:
                continue
            
            dataset = datasets_dict[constraint_name]
            if not dataset or len(dataset) == 0:
                continue
            
            var_order = dataset[0].get('var_order', None)
            if not var_order:
                continue
            
            if verbose:
                print(f"  Adding MLP constraints for {constraint_name}...")
            
            mlp_structure = export_mlp_to_mip(
                clf, var_order, var_bounds_map_obj,
                M_factor=M_factor, verbose=verbose
            )
            
            output_var = add_mlp_constraints_to_mip(
                mip_model, mlp_structure, var_name_to_component,
                constraint_name, var_bounds_map_obj,
                M_factor=M_factor, feasibility_threshold=feasibility_threshold,
                verbose=verbose
            )
            
            u_vars_dict[constraint_name] = None
    
    if trees_dict is not None:
        for constraint_name, (clf, cal) in trees_dict.items():
            if constraint_name not in datasets_dict:
                continue
            
            dataset = datasets_dict[constraint_name]
            if not dataset or len(dataset) == 0:
                continue
            
            var_order = dataset[0].get('var_order', None)
            if not var_order:
                continue
            
            is_bagging = isinstance(clf, BaggingClassifier)
            
            if is_bagging:
                n_estimators = len(clf.estimators_)
                majority_threshold = n_estimators // 2 + 1
                
                all_trees_leaves = []
                for tree_idx, tree_estimator in enumerate(clf.estimators_):
                    tree_leaves = export_tree_to_mip(
                        tree_estimator, 
                        feature_names=var_order, 
                        tree_type="auto"
                    )
                    all_trees_leaves.append((tree_idx, tree_leaves))
                
                all_z_vars = []
                for tree_idx, tree_leaves in all_trees_leaves:
                    tree_z_vars = []
                    for leaf_idx, leaf in enumerate(tree_leaves):
                        z_var_name = f"z_{constraint_name}_tree{tree_idx}_leaf_{leaf_idx}"
                        z_var = Var(within=Binary)
                        mip_model.add_component(z_var_name, z_var)
                        tree_z_vars.append((leaf_idx, z_var))
                        all_z_vars.append((tree_idx, leaf_idx, z_var))
                
                    mip_model.add_component(
                        f"tree_{tree_idx}_leaf_selection_{constraint_name}",
                        Constraint(expr=sum(z_var for _, z_var in tree_z_vars) == 1)
                    )
                
                    var_bounds = []
                    for var_name in var_order:
                        if var_name in var_bounds_map_obj:
                            _, lb, ub = var_bounds_map_obj[var_name]
                            lb = lb if lb is not None else -100.0
                            ub = ub if ub is not None else 100.0
                            var_bounds.append((lb, ub))
                        else:
                            var_bounds.append((-1e6, 1e6))
                    
                    for leaf_idx, leaf in enumerate(tree_leaves):
                        path = leaf["path"]
                        # Find the z_var for this tree and leaf
                        z_var = None
                        for tidx, lidx, z in all_z_vars:
                            if tidx == tree_idx and lidx == leaf_idx:
                                z_var = z
                                break
                        if z_var is None:
                            continue
                        
                        # Add path constraints (same as single tree case)
                        for path_item_idx, path_item in enumerate(path):
                            if isinstance(path_item[0], (list, np.ndarray)):
                                # Oblique split
                                coeffs, threshold, direction = path_item
                                coeffs = np.array(coeffs)
                                linear_expr = 0.0
                                max_bound = 0.0
                                for feat_idx, coeff in enumerate(coeffs):
                                    if abs(coeff) < 1e-10:
                                        continue
                                    var_name = var_order[feat_idx]
                                    if var_name not in var_name_to_component:
                                        continue
                                    x_var = var_name_to_component[var_name]
                                    linear_expr += coeff * x_var
                                    lb, ub = var_bounds[feat_idx]
                                    # Handle None bounds for big-M calculation
                                    if lb is None and ub is None:
                                        max_bound += abs(coeff) * 100.0  # Default for unbounded
                                    elif lb is None:
                                        max_bound += abs(coeff) * max(abs(ub), 1e6)
                                    elif ub is None:
                                        max_bound += abs(coeff) * max(abs(lb), 1e6)
                                    else:
                                        max_bound += abs(coeff) * max(abs(lb), abs(ub))
                                
                                M = M_factor * max_bound
                                threshold_adj = threshold - robust_buffer_rho if direction == "L" else threshold + robust_buffer_rho
                                
                                if direction == "L":
                                    # sum(coeffs * x) <= threshold_adj + M(1 - z)
                                    mip_model.add_component(
                                        f"path_tree{tree_idx}_leaf{leaf_idx}_item{path_item_idx}_L_{constraint_name}",
                                        Constraint(expr=linear_expr <= threshold_adj + M * (1 - z_var))
                                    )
                                else:  # R
                                    # sum(coeffs * x) >= threshold_adj - M(1 - z)
                                    mip_model.add_component(
                                        f"path_tree{tree_idx}_leaf{leaf_idx}_item{path_item_idx}_R_{constraint_name}",
                                        Constraint(expr=linear_expr >= threshold_adj - M * (1 - z_var))
                                    )
                            else:
                                # CART split
                                feat_idx, threshold, direction = path_item
                                var_name = var_order[feat_idx]
                                if var_name not in var_name_to_component:
                                    continue
                                x_var = var_name_to_component[var_name]
                                lb, ub = var_bounds[feat_idx]
                                # Handle None bounds for big-M calculation
                                if lb is None and ub is None:
                                    M = M_factor * 100.0  # Default for unbounded
                                elif lb is None:
                                    M = M_factor * max(abs(ub), 1e6)
                                elif ub is None:
                                    M = M_factor * max(abs(lb), 1e6)
                                else:
                                    M = M_factor * max(abs(lb), abs(ub))
                                threshold_adj = threshold - robust_buffer_rho if direction == "L" else threshold + robust_buffer_rho
                                
                                if direction == "L":
                                    mip_model.add_component(
                                        f"path_tree{tree_idx}_leaf{leaf_idx}_item{path_item_idx}_L_{constraint_name}",
                                        Constraint(expr=x_var <= threshold_adj + M * (1 - z_var))
                                    )
                                else:  # R
                                    mip_model.add_component(
                                        f"path_tree{tree_idx}_leaf{leaf_idx}_item{path_item_idx}_R_{constraint_name}",
                                        Constraint(expr=x_var >= threshold_adj - M * (1 - z_var))
                                    )
                
                    # Majority voting: at least majority_threshold trees must predict feasible
                    # Create binary variables for each tree's prediction: y_tree_i = 1 if tree i predicts feasible
                    tree_feasible_vars = []
                for tree_idx, tree_leaves in all_trees_leaves:
                    y_tree_name = f"y_{constraint_name}_tree{tree_idx}"
                    y_tree = Var(within=Binary)
                    mip_model.add_component(y_tree_name, y_tree)
                    tree_feasible_vars.append((tree_idx, y_tree))
                    
                    # y_tree = 1 if and only if a feasible leaf is active
                    feasible_leaf_indices = [i for i, leaf in enumerate(tree_leaves) if leaf["p"] == 1]
                    if len(feasible_leaf_indices) == 0:
                        # Tree has no feasible leaves
                        mip_model.add_component(
                            f"tree{tree_idx}_always_infeasible_{constraint_name}",
                            Constraint(expr=y_tree == 0)
                        )
                    else:
                        # y_tree = sum of feasible leaf variables for this tree
                        feasible_z_vars = [z for tidx, lidx, z in all_z_vars 
                                          if tidx == tree_idx and lidx in feasible_leaf_indices]
                        mip_model.add_component(
                            f"tree{tree_idx}_feasible_{constraint_name}",
                            Constraint(expr=y_tree == sum(feasible_z_vars))
                        )
                
                # Majority vote: sum of y_tree >= majority_threshold
                mip_model.add_component(
                    f"majority_vote_{constraint_name}",
                    Constraint(expr=sum(y_tree for _, y_tree in tree_feasible_vars) >= majority_threshold)
                )
                
                u_vars_dict[constraint_name] = None
                continue  # Skip single tree encoding for bagging
            
            # Single tree encoding (original code)
            # Export tree to MIP format (auto-detect type)
            leaves = export_tree_to_mip(clf, feature_names=var_order, tree_type="auto")
            
            # Create binary variables for each leaf: z_ℓ
            z_vars = []
            for leaf_idx, leaf in enumerate(leaves):
                z_var_name = f"z_{constraint_name}_leaf_{leaf_idx}"
                z_var = Var(within=Binary)
                mip_model.add_component(z_var_name, z_var)
                z_vars.append((leaf_idx, z_var))
            
            # Identify feasible leaves (p = 1) - these are the ones that satisfy c_i(x) = 1
            feasible_leaf_indices = [i for i, leaf in enumerate(leaves) if leaf["p"] == 1]
            
            if len(feasible_leaf_indices) == 0:
                # No feasible leaves - this constraint cannot be satisfied
                # Add a constraint that forces infeasibility
                mip_model.add_component(
                    f"infeasible_{constraint_name}",
                    Constraint(expr=sum(z_var for _, z_var in z_vars) == 0)
                )
                u_vars_dict[constraint_name] = None
                continue
        
            # Constraint: sum_{ℓ: p_ℓ=1} z_ℓ = 1 (exactly one FEASIBLE leaf must be active)
            # This enforces c_i(x) = 1 as per the paper description
            feasible_z_vars = [z_var for i, (_, z_var) in enumerate(z_vars) if i in feasible_leaf_indices]
            mip_model.add_component(
                f"feasible_leaf_selection_{constraint_name}",
                Constraint(expr=sum(feasible_z_vars) == 1)
            )
        
            # Also enforce that infeasible leaves cannot be active (redundant but explicit)
            infeasible_z_vars = [z_var for i, (_, z_var) in enumerate(z_vars) if i not in feasible_leaf_indices]
            if len(infeasible_z_vars) > 0:
                mip_model.add_component(
                    f"infeasible_leaf_exclusion_{constraint_name}",
                    Constraint(expr=sum(infeasible_z_vars) == 0)
                )
        
            # For each leaf, add path constraints using big-M
            # Get variable bounds for big-M calculation
            var_bounds = []
            for var_name in var_order:
                if var_name in var_bounds_map_obj:
                    _, lb, ub = var_bounds_map_obj[var_name]
                    lb = lb if lb is not None else -1e6
                    ub = ub if ub is not None else 1e6
                    var_bounds.append((lb, ub))
                else:
                    var_bounds.append((-1e6, 1e6))
        
            # Add path constraints for each leaf
            for leaf_idx, leaf in enumerate(leaves):
                path = leaf["path"]
                _, z_var = z_vars[leaf_idx]
            
                for path_item_idx, path_item in enumerate(path):
                    # Path items can be either:
                    # 1. CART format: (feature_idx, threshold, direction) - scalar feature index
                    # 2. Oblique format: (coeff_vector, threshold, direction) - array of coefficients
                
                    if isinstance(path_item[0], (list, np.ndarray)):
                        # Oblique/Hyperplane split: (coeff_vector, threshold, direction)
                        coeffs, threshold, direction = path_item
                        coeffs = np.array(coeffs)
                    
                        # Build linear expression: sum(coeffs * x_vars)
                        linear_expr = 0.0
                        max_bound = 0.0
                        for feat_idx, coeff in enumerate(coeffs):
                            if abs(coeff) < 1e-10:
                                continue
                            var_name = var_order[feat_idx]
                            if var_name not in var_name_to_component:
                                continue
                            x_var = var_name_to_component[var_name]
                            linear_expr += coeff * x_var
                        
                            # Calculate big-M for this term
                            lb, ub = var_bounds[feat_idx]
                            # Handle None bounds for big-M calculation
                            if lb is None and ub is None:
                                max_bound += abs(coeff) * 1e6  # Default for unbounded
                            elif lb is None:
                                max_bound += abs(coeff) * max(abs(ub), 1e6)
                            elif ub is None:
                                max_bound += abs(coeff) * max(abs(lb), 1e6)
                            else:
                                max_bound += abs(coeff) * max(abs(lb), abs(ub))
                    
                        M = M_factor * max_bound
                    
                        if direction == "L":  # sum(coeffs * x) < threshold
                            # Robust inner approximation: sum(coeffs * x) <= threshold - rho
                            t_eff = threshold - robust_buffer_rho
                            constraint_counter += 1
                            mip_model.add_component(
                                f"branch_{constraint_name}_leaf_{leaf_idx}_node_{constraint_counter}",
                                Constraint(expr=linear_expr <= t_eff + M * (1 - z_var))
                            )
                        else:  # direction == "R": sum(coeffs * x) >= threshold
                            # Robust inner approximation: sum(coeffs * x) >= threshold + rho + epsilon
                            t_eff = threshold + robust_buffer_rho
                            constraint_counter += 1
                            mip_model.add_component(
                                f"branch_{constraint_name}_leaf_{leaf_idx}_node_{constraint_counter}",
                                Constraint(expr=linear_expr >= t_eff + epsilon - M * (1 - z_var))
                            )
                    else:
                        # CART axis-aligned split: (feature_idx, threshold, direction)
                        feat_idx, threshold, direction = path_item
                        var_name = var_order[feat_idx]
                        if var_name not in var_name_to_component:
                            continue
                    
                        x_var = var_name_to_component[var_name]
                        lb, ub = var_bounds[feat_idx]
                        # Handle None bounds for big-M calculation
                        if lb is None and ub is None:
                            M = M_factor * 1e6  # Default for unbounded
                        elif lb is None:
                            M = M_factor * max(abs(ub), 1e6)
                        elif ub is None:
                            M = M_factor * max(abs(lb), 1e6)
                        else:
                            M = M_factor * max(abs(lb), abs(ub))
                    
                        if direction == "L":  # original split: x_j <= threshold
                            # Robust inner approximation: x_j <= threshold - rho
                            t_eff = threshold - robust_buffer_rho
                            constraint_counter += 1
                            mip_model.add_component(
                                f"branch_{constraint_name}_leaf_{leaf_idx}_node_{constraint_counter}",
                                Constraint(expr=x_var <= t_eff + M * (1 - z_var))
                            )
                        else:  # direction == "R": original split: x_j > threshold
                            # Robust inner approximation: x_j >= threshold + rho + epsilon
                            t_eff = threshold + robust_buffer_rho
                            constraint_counter += 1
                            mip_model.add_component(
                                f"branch_{constraint_name}_leaf_{leaf_idx}_node_{constraint_counter}",
                                Constraint(expr=x_var >= t_eff + epsilon - M * (1 - z_var))
                            )
        
            # Create continuous variable for feasibility prediction: y_i (for tracking/optional use)
            y_var_name = f"y_{constraint_name}"
            y_var = Var(within=Reals, bounds=(0, 1))
            mip_model.add_component(y_var_name, y_var)
            y_vars_dict[constraint_name] = (y_var_name, y_var)
        
            # Constraint: y_i = sum_ℓ p_ℓ * z_ℓ (for tracking/optional use)
            if use_probability and cal is not None:
                p_values = [leaf.get("prob_class1", leaf["p"]) for leaf in leaves]
            else:
                p_values = [leaf["p"] for leaf in leaves]
        
            y_expr = sum(p_values[i] * z_var for i, (_, z_var) in enumerate(z_vars))
            mip_model.add_component(
                f"y_def_{constraint_name}",
                Constraint(expr=y_var == y_expr)
            )
        
            # With strict enforcement above, y_i should automatically be 1.0
            # But we keep this for verification/compatibility
            # Note: The strict enforcement above is the primary constraint c_i(x) = 1
        
            # No slack variable - strict enforcement
            u_vars_dict[constraint_name] = None
    
    # Copy original linear constraints
    if include_original_linear:
        for constraint in pyomo_model.component_objects(Constraint, active=True, descend_into=True):
            for idx in constraint:
                cd = constraint[idx]
                constraint_name = f"{constraint.name}[{idx}]"
                
                try:
                    deg = cd.body.polynomial_degree()
                    if deg not in (0, 1):
                        continue
                except:
                    continue
                
                mapped_body = _map_constraint_expr(cd.body, var_name_to_component, verbose=False)
                if mapped_body is None:
                    mip_model._n_linear_failed += 1
                    mip_model._failed_constraints.append(constraint_name)
                    continue
                
                has_lb = cd.has_lb()
                has_ub = cd.has_ub()
                
                if has_lb and has_ub:
                    lb_val = value(cd.lower())
                    ub_val = value(cd.upper())
                    if abs(lb_val - ub_val) < 1e-9:
                        mip_model.add_component(
                            f"linear_{constraint.name}_{idx}",
                            Constraint(expr=mapped_body == lb_val)
                        )
                    else:
                        mip_model.add_component(
                            f"linear_{constraint.name}_{idx}",
                            Constraint(expr=inequality(lb_val, mapped_body, ub_val))
                        )
                elif has_lb:
                    mip_model.add_component(
                        f"linear_{constraint.name}_{idx}",
                        Constraint(expr=mapped_body >= value(cd.lower()))
                    )
                elif has_ub:
                    mip_model.add_component(
                        f"linear_{constraint.name}_{idx}",
                        Constraint(expr=mapped_body <= value(cd.upper()))
                    )
                
                mip_model._n_linear_constraints += 1
    
    return mip_model, u_vars_dict


def solve_approximating_mip(mip_model, solver_name='gurobi', solver_options=None,
                            time_limit=300, verbose=True):
    """
    Solve the approximating MIP model.
    
    Parameters:
    -----------
    mip_model : Pyomo model
        MIP model to solve
    solver_name : str
        Solver name ('gurobi', 'cbc', etc.)
    solver_options : dict, optional
        Solver options
    time_limit : float
        Time limit in seconds
    verbose : bool
        Whether to print solver output
        
    Returns:
    --------
    result : SolverResults
        Solver results
    solution : dict
        Dictionary mapping variable names to values
    """
    solver = SolverFactory(solver_name)
    
    if solver_options:
        for key, val in solver_options.items():
            solver.options[key] = val
    
    if time_limit:
        if solver_name == 'gurobi':
            solver.options['TimeLimit'] = time_limit
        elif solver_name == 'cbc':
            solver.options['seconds'] = time_limit
    
    if verbose:
        print(f"  Solving with {solver_name}...")
    
    result = solver.solve(mip_model, tee=verbose)
    
    solution = {}
    if result.solver.termination_condition == TerminationCondition.optimal:
        for var in mip_model.component_data_objects(Var, descend_into=True):
            if var.value is not None:
                solution[var.name] = value(var.value)
    
    return result, solution

