import importlib.util
from pyomo.core import Constraint, Var, value
from pyomo.core.expr.visitor import identify_variables

def parse_pyomo_model(model_file):
    try:
        spec = importlib.util.spec_from_file_location("model", model_file)
        model_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model_module)
        return model_module.m
    except Exception as e:
        raise ValueError(f"Error parsing Pyomo model: {e}")

def identify_nonlinear_constraints(model):
    out = []
    for c in model.component_objects(Constraint, active=True):
        for idx in c:
            cd = c[idx]
            body = cd.body
            lower = cd.lower() if cd.has_lb() else None
            upper = cd.upper() if cd.has_ub() else None
            
            if cd.has_lb() and cd.has_ub():
                try:
                    lower_val = value(cd.lower())
                    upper_val = value(cd.upper())
                    if abs(lower_val - upper_val) < 1e-9:
                        continue
                except:
                    if lower is not None and upper is not None:
                        if str(lower) == str(upper):
                            continue
            
            def is_nl_expr(e):
                try:
                    d = e.polynomial_degree()
                    return (d is None) or (d > 1)
                except Exception:
                    return True
            if not (is_nl_expr(body) or (lower and is_nl_expr(lower)) or (upper and is_nl_expr(upper))):
                continue
            vars_i = list(identify_variables(body))
            if lower:
                vars_i += list(identify_variables(lower))
            if upper:
                vars_i += list(identify_variables(upper))
            seen, unique = set(), []
            for v in vars_i:
                if id(v) not in seen:
                    seen.add(id(v))
                    unique.append(v)
            out.append({"name": f"{c.name}[{idx}]", "constraint_obj": cd, "variables": unique})
    return out

def identify_all_constraints(model):
    """
    Identify all constraints (both linear and nonlinear) in the model.
    
    Returns:
    --------
    all_constraints : list
        List of constraint info dicts with keys: "name", "constraint_obj", "variables"
    """
    out = []
    for c in model.component_objects(Constraint, active=True, descend_into=True):
        for idx in c:
            cd = c[idx]
            body = cd.body
            lower = cd.lower() if cd.has_lb() else None
            upper = cd.upper() if cd.has_ub() else None
            
            vars_i = list(identify_variables(body))
            if lower:
                vars_i += list(identify_variables(lower))
            if upper:
                vars_i += list(identify_variables(upper))
            
            seen, unique = set(), []
            for v in vars_i:
                if id(v) not in seen:
                    seen.add(id(v))
                    unique.append(v)
            
            out.append({
                "name": f"{c.name}[{idx}]",
                "constraint_obj": cd,
                "variables": unique
            })
    return out

def var_bounds_map(model):
    return {v.name: (v, v.lb, v.ub) for v in model.component_data_objects(Var, descend_into=True)}

def infer_variable_bounds(pyomo_model, use_obbt=False, use_linear=False, use_nonlinear=False,
                          solver_name='gurobi', padding=0.05, verbose=False,
                          default_box_size=10.0, n_samples_per_constraint=500):
    """
    Infer bounds for unbounded variables using data-driven sampling.
    
    Step 1: Identify variables appearing in nonlinear constraints
    Step 2: Perform random sampling on a default box (e.g., [-10, 10]^n)
    Step 3: Shrink bounding box to the "feasible-support region" by looking at feasible samples
    
    Parameters:
    -----------
    pyomo_model : Pyomo model
        The model to tighten bounds for
    use_obbt : bool
        Ignored (kept for compatibility)
    use_linear : bool
        Ignored (kept for compatibility)
    use_nonlinear : bool
        Ignored (kept for compatibility)
    solver_name : str
        Ignored (kept for compatibility)
    padding : float
        Padding to add to tightened bounds (as fraction of range)
    verbose : bool
        Whether to print verbose output
    default_box_size : float
        Default box size for unbounded variables (e.g., 10.0 means [-10, 10])
    n_samples_per_constraint : int
        Number of samples to draw per constraint
    """
    import numpy as np
    from .feasibility import set_sample_values, feasibility_label
    from .sampling_methods import olhs_pyDOE2
    
    nonlinear_constraints = identify_nonlinear_constraints(pyomo_model)
    
    if not nonlinear_constraints:
        if verbose:
            print("No nonlinear constraints found. No bound tightening needed.")
        return
    
    vars_in_nl_constraints_names = set()
    var_name_to_obj = {}
    for constr_info in nonlinear_constraints:
        for var in constr_info['variables']:
            vars_in_nl_constraints_names.add(var.name)
            var_name_to_obj[var.name] = var
    
    unbounded_var_names = {name for name in vars_in_nl_constraints_names 
                           if var_name_to_obj[name].lb is None or var_name_to_obj[name].ub is None}
    unbounded_vars = [var_name_to_obj[name] for name in unbounded_var_names]
    
    if not unbounded_vars:
        if verbose:
            print("No unbounded variables in nonlinear constraints found.")
        return
    
    if verbose:
        print(f"Found {len(unbounded_vars)} unbounded variables in nonlinear constraints:")
        for v in unbounded_vars:
            print(f"  {v.name}: lb={v.lb}, ub={v.ub}")
        print(f"  Inferring bounds using data-driven sampling (default box: [-{default_box_size}, {default_box_size}])...")
    
    all_feasible_samples = {}
    
    for constr_info in nonlinear_constraints:
        constraint_vars = constr_info['variables']
        constraint_name = constr_info['name']
        
        var_names = [v.name for v in constraint_vars]
        bounds = []
        for var in constraint_vars:
            if var.lb is None and var.ub is None:
                bounds.append((-default_box_size, default_box_size))
            elif var.lb is None:
                bounds.append((var.ub - 2*default_box_size, var.ub))
            elif var.ub is None:
                bounds.append((var.lb, var.lb + 2*default_box_size))
            else:
                bounds.append((var.lb, var.ub))
        
        try:
            X = olhs_pyDOE2(bounds, n_samples_per_constraint, criterion="maximin", iterations=100, seed=42)
        except:
            rng = np.random.RandomState(42)
            X = np.zeros((n_samples_per_constraint, len(bounds)))
            for i, (lb, ub) in enumerate(bounds):
                X[:, i] = rng.uniform(lb, ub, n_samples_per_constraint)
        
        cd = constr_info['constraint_obj']
        feasible_count = 0
        
        for i in range(n_samples_per_constraint):
            sample_values = []
            for j, var in enumerate(constraint_vars):
                val = X[i, j]
                if var.is_binary():
                    val = int(round(np.clip(val, 0, 1)))
                elif var.is_integer():
                    val = int(round(val))
                sample_values.append((var, val))
            
            set_sample_values(sample_values, round_integers=True)
            
            is_feasible = feasibility_label(cd)
            
            if is_feasible:
                feasible_count += 1
                for j, var in enumerate(constraint_vars):
                    if var.name in unbounded_var_names:
                        var_name = var.name
                        if var_name not in all_feasible_samples:
                            all_feasible_samples[var_name] = []
                        all_feasible_samples[var_name].append(X[i, j])
        
        if verbose:
            print(f"    {constraint_name}: {feasible_count}/{n_samples_per_constraint} feasible samples")
    
    tightened_count = 0
    for var in unbounded_vars:
        var_name = var.name
        
        if var_name in all_feasible_samples and len(all_feasible_samples[var_name]) > 0:
            feasible_vals = np.array(all_feasible_samples[var_name])
            lb_new = float(np.min(feasible_vals))
            ub_new = float(np.max(feasible_vals))
            
            range_size = ub_new - lb_new
            padding_amount = padding * max(range_size, abs(lb_new), abs(ub_new)) if range_size > 0 else abs(lb_new) * padding
            
            if var.lb is None:
                var.setlb(lb_new - padding_amount)
                tightened_count += 1
                if verbose:
                    print(f"  {var_name}: lb={var.lb:.4f} (from {len(all_feasible_samples[var_name])} feasible samples)")
            
            if var.ub is None:
                var.setub(ub_new + padding_amount)
                tightened_count += 1
                if verbose:
                    print(f"  {var_name}: ub={var.ub:.4f} (from {len(all_feasible_samples[var_name])} feasible samples)")
        else:
            if verbose:
                print(f"  {var_name}: No feasible samples found, using default bounds [-{default_box_size}, {default_box_size}]")
            if var.lb is None:
                var.setlb(-default_box_size)
                tightened_count += 1
            if var.ub is None:
                var.setub(default_box_size)
                tightened_count += 1
    
    if verbose:
        print(f"  Tightened bounds for {tightened_count} variable(s)")

