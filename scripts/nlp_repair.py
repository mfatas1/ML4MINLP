#!/usr/bin/env python3
"""
NLP-based repair using IPOPT or other NLP solvers.

This provides a more robust alternative to PGD repair by:
1. Fixing integer/binary variables to MIP solution values
2. Solving the resulting NLP with a proper solver (IPOPT)
3. Supporting two modes: feasibility restoration and objective optimization
"""

import numpy as np
from pyomo.environ import (
    ConcreteModel, Var, Objective, Constraint, SolverFactory, 
    value, NonNegativeReals, minimize
)
from pyomo.core.expr.visitor import identify_variables
from .pgd_repair import check_feasibility, _get_active_objective


def repair_with_nlp(pyomo_model, mip_solution, constraint_info_list=None,
                    nlp_solver='ipopt', nlp_options=None, 
                    repair_mode='auto', verbose=True, track_history=False,
                    try_all_integer_values=False):
    """
    Repair MIP solution by solving NLP with fixed integer variables.
    
    Parameters
    ----------
    pyomo_model : ConcreteModel
        Original Pyomo model
    mip_solution : dict
        MIP solution (var_name -> value)
    constraint_info_list : list, optional
        List of constraint info dicts. If None, will identify from model.
    nlp_solver : str
        NLP solver name (default: 'ipopt')
    nlp_options : dict, optional
        Solver options (e.g., {'max_iter': 1000, 'tol': 1e-6})
    repair_mode : str
        'auto': Choose based on feasibility (Mode A if feasible, Mode B if not)
        'optimize': Mode A - optimize original objective (assumes feasible)
        'restore': Mode B - minimize constraint violations
    verbose : bool
        Print solver output
    track_history : bool
        If True, track trajectory (initial and final points, and intermediate if available)
    
    Returns
    -------
    result : dict
        Contains:
        - 'success': bool
        - 'repaired_solution': dict (var_name -> value)
        - 'feasibility_info': dict
        - 'solver_status': str
        - 'objective_value': float
        - 'nlp_history': list (optional, if track_history=True)
    """
    # Track history for visualization
    nlp_history = []
    if track_history:
        # Record initial point (MIP solution)
        initial_point = mip_solution.copy()
        nlp_history.append(initial_point)
    
    # Clone the model to avoid modifying the original
    try:
        model = pyomo_model.clone()
    except Exception as e:
        if verbose:
            print(f"Warning: Could not clone model, working on original: {e}")
        model = pyomo_model
    
    # Fix integer/binary variables to MIP values
    integer_vars_fixed = []
    for v in model.component_data_objects(Var, descend_into=True):
        if v.is_binary() or v.is_integer():
            var_name = v.name
            if var_name in mip_solution:
                val = mip_solution[var_name]
                # Round to integer for integer variables
                if v.is_integer() or v.is_binary():
                    val = int(round(val))
                v.fix(val)
                integer_vars_fixed.append(var_name)
    
    # Initialize continuous variables from MIP solution
    continuous_vars_init = []
    for v in model.component_data_objects(Var, descend_into=True):
        if not (v.is_binary() or v.is_integer()) and not v.is_fixed():
            var_name = v.name
            if var_name in mip_solution:
                v.set_value(mip_solution[var_name])
                continuous_vars_init.append(var_name)
    
    if verbose:
        print(f"NLP repair: Fixed {len(integer_vars_fixed)} integer/binary variables")
        print(f"  Initialized {len(continuous_vars_init)} continuous variables")
    
    # Check initial feasibility if we have constraint info
    # Note: We need to check on the ORIGINAL model, not the cloned one,
    # because constraint_info_list references original model constraints
    initial_feasible = None
    if constraint_info_list is not None:
        # Get var_list from original model for feasibility check
        var_list_orig = list(pyomo_model.component_data_objects(Var, descend_into=True))
        initial_feas = check_feasibility(mip_solution, constraint_info_list, var_list_orig)
        initial_feasible = initial_feas['is_feasible']
        if verbose:
            print(f"  Initial feasibility: {initial_feasible} "
                  f"({initial_feas['num_violated']} violations)")
    
    # Determine repair mode
    if repair_mode == 'auto':
        if initial_feasible is None:
            # Can't determine, default to optimize mode
            repair_mode = 'optimize'
        elif initial_feasible:
            repair_mode = 'optimize'
        else:
            repair_mode = 'restore'
    
    if verbose:
        print(f"  Repair mode: {repair_mode}")
    
    # Build repair model based on mode
    if repair_mode == 'restore':
        model = build_feasibility_restoration_model(model, constraint_info_list, verbose=verbose)
        # After restoration, we'll run optimize mode if successful
        run_optimize_after = True
    else:
        run_optimize_after = False
    
    # Solve NLP
    solver = SolverFactory(nlp_solver)
    if solver is None or not solver.available():
        install_msg = ""
        if nlp_solver == 'ipopt':
            install_msg = (
                "\n  To install IPOPT on macOS:\n"
                "    brew install ipopt\n"
                "  Or with conda:\n"
                "    conda install -c conda-forge ipopt\n"
                "  Or with pip (if available):\n"
                "    pip install ipopt\n"
            )
        else:
            install_msg = f"\n  Install {nlp_solver} solver to use NLP repair."
        
        return {
            'success': False,
            'repaired_solution': mip_solution.copy(),
            'feasibility_info': {'is_feasible': False, 'num_violated': -1},
            'solver_status': f'Solver {nlp_solver} not available',
            'objective_value': None,
            'error': f'Solver {nlp_solver} not found.{install_msg}'
        }
    
    # Set solver options
    if nlp_options:
        for k, val in nlp_options.items():
            solver.options[k] = val
    
    if verbose:
        print(f"Solving repair NLP with {nlp_solver}...")
    
    try:
        result = solver.solve(model, tee=verbose)
        solver_status = str(result.solver.status)
        termination_condition = str(result.solver.termination_condition)
        
        if verbose:
            print(f"  Solver status: {solver_status}")
            print(f"  Termination: {termination_condition}")
        
        # Extract repaired solution (clip to bounds and round integers)
        repaired = {}
        for v in model.component_data_objects(Var, descend_into=True):
            if v.value is not None:
                val = value(v)
                # Clip to bounds to handle numerical precision issues from IPOPT
                if v.has_lb() and val < value(v.lb):
                    val = value(v.lb)
                if v.has_ub() and val > value(v.ub):
                    val = value(v.ub)
                # Round integer/binary variables (IPOPT treats them as continuous)
                if v.is_integer() or v.is_binary():
                    val = int(round(val))
                repaired[v.name] = val
        
        # Track final point
        if track_history:
            nlp_history.append(repaired.copy())
        
        # Get objective value
        obj_expr, sense_sign = _get_active_objective(model)
        if obj_expr is not None:
            obj_val = sense_sign * value(obj_expr)
        else:
            obj_val = None
        
        # Check feasibility of repaired solution
        # Use original model's var_list since constraint_info_list references original model
        if constraint_info_list is not None:
            var_list_orig = list(pyomo_model.component_data_objects(Var, descend_into=True))
            feas_info = check_feasibility(repaired, constraint_info_list, var_list_orig)
        else:
            feas_info = {'is_feasible': True, 'num_violated': 0}
        
        success = (solver_status == 'ok' and 
                  termination_condition in ['optimal', 'locallyOptimal', 'feasible'])
        
        # If we did restoration and it succeeded, optionally run optimization
        if run_optimize_after and success and feas_info['is_feasible']:
            if verbose:
                print("  Restoration successful, now optimizing original objective...")
            # Re-clone original model and fix integers again, then optimize
            try:
                model_opt = pyomo_model.clone()
            except:
                model_opt = pyomo_model
            
            # CRITICAL: Ensure all constraints are active (they should be, but make sure)
            for c in model_opt.component_objects(Constraint, descend_into=True):
                for idx in c:
                    c[idx].activate()
            
            # Ensure original objective is active
            for obj in model_opt.component_objects(Objective, descend_into=True):
                obj.activate()
            
            # Fix integers to repaired solution values
            for v in model_opt.component_data_objects(Var, descend_into=True):
                if v.is_binary() or v.is_integer():
                    var_name = v.name
                    if var_name in repaired:
                        val = repaired[var_name]
                        if v.is_integer() or v.is_binary():
                            val = int(round(val))
                        v.fix(val)
            
            # Initialize continuous vars from repaired solution
            for v in model_opt.component_data_objects(Var, descend_into=True):
                if not (v.is_binary() or v.is_integer()) and not v.is_fixed():
                    var_name = v.name
                    if var_name in repaired:
                        v.set_value(repaired[var_name])
            
            # Re-solve with original objective
            result2 = solver.solve(model_opt, tee=verbose)
            if str(result2.solver.status) == 'ok':
                # Update repaired solution (clip to bounds and round integers)
                repaired = {}
                for v in model_opt.component_data_objects(Var, descend_into=True):
                    if v.value is not None:
                        val = value(v)
                        # Clip to bounds to handle numerical precision issues
                        if v.has_lb() and val < value(v.lb):
                            val = value(v.lb)
                        if v.has_ub() and val > value(v.ub):
                            val = value(v.ub)
                        # Round integer/binary variables (IPOPT treats them as continuous)
                        if v.is_integer() or v.is_binary():
                            val = int(round(val))
                        repaired[v.name] = val
                
                # Track optimized point
                if track_history:
                    nlp_history.append(repaired.copy())
                
                obj_expr, sense_sign = _get_active_objective(model_opt)
                if obj_expr is not None:
                    obj_val = sense_sign * value(obj_expr)
                # Re-check feasibility (use original model's var_list)
                if constraint_info_list is not None:
                    var_list_orig = list(pyomo_model.component_data_objects(Var, descend_into=True))
                    feas_info = check_feasibility(repaired, constraint_info_list, var_list_orig)
        
        result = {
            'success': success,
            'repaired_solution': repaired,
            'feasibility_info': feas_info,
            'solver_status': solver_status,
            'termination_condition': termination_condition,
            'objective_value': obj_val
        }
        
        if track_history:
            result['nlp_history'] = nlp_history
        
        return result
        
    except Exception as e:
        if verbose:
            print(f"  Error during NLP solve: {e}")
        return {
            'success': False,
            'repaired_solution': mip_solution.copy(),
            'feasibility_info': {'is_feasible': False, 'num_violated': -1},
            'solver_status': 'error',
            'objective_value': None,
            'error': str(e)
        }


def build_feasibility_restoration_model(pyomo_model, constraint_info_list, verbose=True):
    """
    Build a model that minimizes constraint violations using slack variables.
    
    For each constraint g_i(x) >= 0, we add slack s_i >= 0 and replace with
    g_i(x) + s_i >= 0, then minimize sum(s_i^2).
    """
    model = pyomo_model
    slacks = {}
    
    if constraint_info_list is None:
        if verbose:
            print("  Warning: No constraint info provided, cannot build restoration model")
        return model
    
    # Deactivate original objective
    for obj in model.component_objects(Objective, active=True):
        obj.deactivate()
    
    # Add slack variables and modify constraints
    for info in constraint_info_list:
        cd = info["constraint_obj"]
        cname = info["name"]
        
        # Skip if constraint is already satisfied (check if it's an equality)
        # For now, we'll add slacks to all constraints
        
        # Create slack variable
        slack_name = f"slack_{cname.replace('[', '_').replace(']', '_')}"
        s = Var(domain=NonNegativeReals, name=slack_name)
        model.add_component(slack_name, s)
        slacks[cname] = s
        
        # Modify constraint: g_i(x) + s_i >= 0
        # We need to handle different constraint forms
        body = cd.body
        lower = cd.lower() if cd.has_lb() else None
        upper = cd.upper() if cd.has_ub() else None
        
        # Deactivate original constraint
        cd.deactivate()
        
        # Create new constraint with slack
        if lower is not None and upper is not None:
            # Equality or range: lower <= body <= upper
            # Replace with: lower <= body + s1, body - s2 <= upper
            s1 = Var(domain=NonNegativeReals, name=f"{slack_name}_lower")
            s2 = Var(domain=NonNegativeReals, name=f"{slack_name}_upper")
            model.add_component(f"{slack_name}_lower", s1)
            model.add_component(f"{slack_name}_upper", s2)
            model.add_component(
                f"restored_{cname}_lower",
                Constraint(expr=body + s1 >= lower)
            )
            model.add_component(
                f"restored_{cname}_upper",
                Constraint(expr=body - s2 <= upper)
            )
            slacks[cname] = (s1, s2)  # Store both slacks
        elif lower is not None:
            # Lower bound: body >= lower
            model.add_component(
                f"restored_{cname}",
                Constraint(expr=body + s >= lower)
            )
        elif upper is not None:
            # Upper bound: body <= upper
            model.add_component(
                f"restored_{cname}",
                Constraint(expr=body - s <= upper)
            )
        else:
            # No bounds, skip
            continue
    
    # Objective: minimize sum of squared slacks
    slack_sum = 0.0
    for cname, slack in slacks.items():
        if isinstance(slack, tuple):
            # Range constraint with two slacks
            slack_sum += slack[0]**2 + slack[1]**2
        else:
            slack_sum += slack**2
    
    model.feasibility_obj = Objective(expr=slack_sum, sense=minimize)
    
    if verbose:
        print(f"  Added {len(slacks)} slack variables for feasibility restoration")
    
    return model



