import numpy as np
import itertools
import hashlib
from pyDOE2 import lhs
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from pyomo.core import value
from .feasibility import set_sample_values, constraint_signed_residual, _normalize_rows, feasibility_label

def olhs_pyDOE2(bounds, n, criterion="maximin", iterations=1000, seed=42):
    d = len(bounds)
    rng_state = np.random.get_state()
    np.random.seed(seed)
    U = lhs(d, samples=n, criterion=criterion, iterations=iterations)
    np.random.set_state(rng_state)
    X = U.copy()
    for j, (lb, ub) in enumerate(bounds):
        # Handle None bounds (unbounded variables)
        # Default to reasonable range if unbounded
        if lb is None and ub is None:
            lb, ub = -10.0, 10.0  # Default range for unbounded variables
        elif lb is None:
            lb = ub - 20.0  # Default range if only upper bound
        elif ub is None:
            ub = lb + 20.0  # Default range if only lower bound
        X[:, j] = lb + X[:, j] * (ub - lb)
    return X

def _seed_for(name, base=42):
    return (base + int(hashlib.sha1(name.encode()).hexdigest(), 16)) % (1<<31)

def constraint_boundary_sampling(var_bounds_map, nonlinear_constraints, max_samples_per_constraint=None, seed=0):
    constraint_samples = {}
    for constraint_info in nonlinear_constraints:
        constraint_vars = constraint_info['variables']
        constraint_bounds = {var.name: var_bounds_map[var.name] for var in constraint_vars if var.name in var_bounds_map}
        if not constraint_bounds:
            continue
        var_names = list(constraint_bounds.keys())
        bounds = [constraint_bounds[var_name][1:] for var_name in var_names]
        total_corners = 2 ** len(var_names)
        if max_samples_per_constraint and total_corners > max_samples_per_constraint:
            rng = np.random.default_rng(seed)
            samples = []
            for i in range(max_samples_per_constraint):
                values = []
                for j, var_name in enumerate(var_names):
                    var_obj, lb, ub = constraint_bounds[var_name]
                    # Sample value
                    if var_obj.is_fixed():
                        val = value(var_obj.value)
                    elif var_obj.is_binary():
                        # For binary, randomly choose 0 or 1
                        val = int(rng.choice([0, 1]))
                    elif var_obj.is_integer():
                        # For integer, randomly choose an integer in [lb, ub]
                        int_lb = int(np.ceil(lb)) if lb is not None else 0
                        int_ub = int(np.floor(ub)) if ub is not None else 1
                        val = int(rng.integers(int_lb, int_ub + 1))
                    else:
                        # Continuous: choose from bounds
                        # Handle None bounds (unbounded variables)
                        if lb is None and ub is None:
                            # Unbounded: use default range
                            val = rng.uniform(-10.0, 10.0)
                        elif lb is None:
                            # Only upper bound: sample below upper bound
                            val = rng.uniform(ub - 20.0, ub)
                        elif ub is None:
                            # Only lower bound: sample above lower bound
                            val = rng.uniform(lb, lb + 20.0)
                        else:
                            # Both bounds: sample uniformly
                            val = rng.choice([lb, ub]) if isinstance(bounds[j], tuple) else rng.uniform(lb, ub)
                    values.append((var_obj, val))
                samples.append({'sample_id': i, 'values': values})
        else:
            samples = []
            for i, combo in enumerate(itertools.product(*bounds)):
                values = []
                for j, var_name in enumerate(var_names):
                    var_obj, lb, ub = constraint_bounds[var_name]
                    val = combo[j]
                    # Round integer/binary variables to nearest integer
                    if var_obj.is_fixed():
                        val = value(var_obj.value)
                    elif var_obj.is_binary():
                        val = int(round(np.clip(val, 0, 1)))
                    elif var_obj.is_integer():
                        # Handle None bounds for integer variables
                        if lb is not None and ub is not None:
                            val = int(round(np.clip(val, lb, ub)))
                        elif lb is not None:
                            val = int(round(max(val, lb)))
                        elif ub is not None:
                            val = int(round(min(val, ub)))
                        else:
                            val = int(round(val))  # No bounds, just round
                    values.append((var_obj, val))
                samples.append({'sample_id': i, 'values': values})
        constraint_samples[constraint_info['name']] = samples
    return constraint_samples

def constraint_lhs_sampling(var_bounds_map, nonlinear_constraints, n_samples_per_constraint=100, seed=0):
    constraint_samples = {}
    for constraint_info in nonlinear_constraints:
        constraint_vars = constraint_info['variables']
        constraint_bounds = {var.name: var_bounds_map[var.name] for var in constraint_vars if var.name in var_bounds_map}
        if not constraint_bounds:
            continue
        var_names = list(constraint_bounds.keys())
        bounds = [constraint_bounds[var_name][1:] for var_name in var_names]
        X = olhs_pyDOE2(bounds, n_samples_per_constraint, criterion="maximin", iterations=1000, 
                        seed=_seed_for(constraint_info['name'], base=seed))
        samples = []
        for i in range(n_samples_per_constraint):
            values = []
            for j, var_name in enumerate(var_names):
                var_obj, lb, ub = constraint_bounds[var_name]
                val = X[i, j]
                if var_obj.is_fixed():
                    val = value(var_obj.value)
                elif var_obj.is_binary():
                    val = int(round(np.clip(val, 0, 1)))
                elif var_obj.is_integer():
                    val = int(round(val))
                values.append((var_obj, val))
            samples.append({'sample_id': i, 'values': values})
        constraint_samples[constraint_info['name']] = samples
    return constraint_samples

def _evaluate_samples_for_constraint(info, samples, var_bounds_map_obj):
    cd = info["constraint_obj"]
    vars_i = sorted(info["variables"], key=lambda v: v.name)
    B = [(var_bounds_map_obj[v.name][1], var_bounds_map_obj[v.name][2]) for v in vars_i]
    X, r = [], []
    for s in samples:
        set_sample_values(s["values"])
        X.append([value(v) for v in vars_i])
        r.append(constraint_signed_residual(cd))
    X = np.array(X, dtype=float)
    return X, _normalize_rows(X, B), np.array(r, dtype=float), np.array(r) >= 0.0, vars_i, B

def _cast_var_types(vars_i, vals):
    out = []
    for v, val in zip(vars_i, vals):
        if v.is_fixed():
            out.append(value(v.value))
        elif v.is_binary():
            out.append(int(round(np.clip(val, 0, 1))))
        elif v.is_integer():
            out.append(int(round(val)))
        else:
            out.append(float(val))
    return out

def _make_sample_from_vector(vars_i, xvec):
    return {'sample_id': -1, 'values': [(v, val) for v, val in zip(vars_i, xvec)]}

def knn_quasi_newton_for_constraint(info, base_samples, var_bounds_map_obj, k=None, eps=1e-12):
    if not base_samples:
        return []
    X, Xn, r, feas, vars_i, B = _evaluate_samples_for_constraint(info, base_samples, var_bounds_map_obj)
    n, p = X.shape
    if k is None:
        k = min(p + 1, max(2, n))
    cd = info["constraint_obj"]
    if cd.has_lb() and cd.has_ub():
        if abs(value(cd.lower()) - value(cd.upper())) <= 1e-14:
            return []
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(Xn)
    distances, indices = nbrs.kneighbors(Xn)
    new_points = []
    seen_pairs = set()
    for i in range(n):
        if feas[i]:
            continue
        idxs = indices[i]
        if not (np.any(feas[idxs]) and np.any(~feas[idxs])):
            continue
        xi, ri = X[i], r[i]
        for j in idxs:
            if j == i or not feas[j]:
                continue
            xj, rj = X[j], r[j]
            if abs(rj - ri) < eps:
                continue
            key = tuple(sorted((i, j)))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            x_left, r_left = xi.copy(), ri
            x_right, r_right = xj.copy(), rj
            for it in range(15):
                if abs(r_right - r_left) < eps:
                    break
                t = float(np.clip(r_right / (r_right - r_left), 0.0, 1.0))
                x_mid = x_right - t * (x_right - x_left)
                set_sample_values(_make_sample_from_vector(vars_i, x_mid)["values"])
                r_mid = constraint_signed_residual(cd)
                if abs(r_mid) <= 1e-6:
                    break
                if r_mid >= 0:
                    x_right, r_right = x_mid, r_mid
                else:
                    x_left, r_left = x_mid, r_mid
            if abs(r_mid) < max(abs(ri), abs(rj)) and abs(r_mid) <= 1e-6:
                new_points.append(_make_sample_from_vector(vars_i, np.array(_cast_var_types(vars_i, x_mid), dtype=float)))
    for idx, s in enumerate(new_points):
        s['sample_id'] = idx
    return new_points

def constraint_knn_quasi_newton_sampling(var_bounds_map_obj, nonlinear_constraints, base_samples_dict, eps=1e-12, k_override=None):
    added = {}
    for info in nonlinear_constraints:
        base = base_samples_dict.get(info["name"], [])
        if base:
            new_samps = knn_quasi_newton_for_constraint(info, base, var_bounds_map_obj, k=k_override, eps=eps)
            if new_samps:
                added[info["name"]] = new_samps
    return added

def _train_tree_ensemble(X, y, n_trees=5, max_depth=4, seed=None):
    trees = []
    rng = np.random.default_rng(seed)
    for _ in range(n_trees):
        idx = rng.choice(len(X), len(X), replace=True)
        tree = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
        tree.fit(X[idx], y[idx])
        trees.append(tree)
    return trees

def _disagreement_on_points(trees, X):
    preds = np.array([t.predict(X) for t in trees])
    disagreement = preds.var(axis=0)
    return disagreement

def _hit_and_run_around_points(
    X_base,
    bounds,
    n_new,
    seed=None,
    local_radius=0.2,
):
    rng = np.random.default_rng(seed)
    m, d = X_base.shape
    out = []
    per_center = max(1, n_new // m)
    for center in X_base:
        local_lbs = []
        local_ubs = []
        for j, (glb, gub) in enumerate(bounds):
            # Start with local window around center
            lb_j = center[j] - local_radius
            ub_j = center[j] + local_radius
            # Clip to global bounds if they exist
            if glb is not None:
                lb_j = max(lb_j, glb)
            if gub is not None:
                ub_j = min(ub_j, gub)
            # If bounds are invalid, use center point
            if lb_j > ub_j:
                lb_j = ub_j = center[j]
            # If both global bounds are None, keep local window (already finite)
            local_lbs.append(lb_j)
            local_ubs.append(ub_j)
        local_lbs = np.array(local_lbs, dtype=float)
        local_ubs = np.array(local_ubs, dtype=float)
        for _ in range(per_center):
            x0 = center.copy()
            dir_vec = rng.normal(0.0, 1.0, size=d)
            norm = np.linalg.norm(dir_vec)
            if norm == 0:
                out.append(x0)
                continue
            u = dir_vec / norm
            t_min = -np.inf
            t_max = np.inf
            for j in range(d):
                if abs(u[j]) < 1e-12:
                    # Check bounds only if both are defined
                    if local_lbs[j] is not None and local_ubs[j] is not None:
                        if not (local_lbs[j] - 1e-12 <= x0[j] <= local_ubs[j] + 1e-12):
                            t_min, t_max = 1.0, 0.0
                            break
                    continue
                # Handle None bounds
                if local_lbs[j] is None and local_ubs[j] is None:
                    # Unbounded: no constraint
                    continue
                elif local_lbs[j] is None:
                    # Only upper bound
                    t2 = (local_ubs[j] - x0[j]) / u[j]
                    t_min = max(t_min, t2) if u[j] > 0 else t_min
                    t_max = min(t_max, t2) if u[j] < 0 else t_max
                elif local_ubs[j] is None:
                    # Only lower bound
                    t1 = (local_lbs[j] - x0[j]) / u[j]
                    t_min = max(t_min, t1) if u[j] < 0 else t_min
                    t_max = min(t_max, t1) if u[j] > 0 else t_max
                else:
                    # Both bounds
                    t1 = (local_lbs[j] - x0[j]) / u[j]
                    t2 = (local_ubs[j] - x0[j]) / u[j]
                    t_lo_j = min(t1, t2)
                    t_hi_j = max(t1, t2)
                    t_min = max(t_min, t_lo_j)
                    t_max = min(t_max, t_hi_j)
            if t_min > t_max:
                # No valid range for this direction - use center point
                out.append(center.copy())
                continue
            
            # Ensure t_min <= t_max (safety check)
            if t_min >= t_max:
                out.append(center.copy())
                continue
            
            # Sample t from valid range
            try:
                t = rng.uniform(t_min, t_max)
            except ValueError:
                # If uniform fails (shouldn't happen after checks, but be safe)
                out.append(center.copy())
                continue
            
            x_new = x0 + t * u
            out.append(x_new)
    out = np.array(out, dtype=float)
    return out[:n_new]

def ensemble_adaptive_sampling_for_constraint(info, base_samples, var_bounds_map_obj, n_iters=5, n_trees=5, n_new_per_iter=150, max_depth=4, scale_factor=0.05, seed=None):
    if not base_samples:
        return []
    X, Xn, r, feas, vars_i, B = _evaluate_samples_for_constraint(info, base_samples, var_bounds_map_obj)
    y = feas.astype(int)
    cd = info["constraint_obj"]
    
    for it in range(n_iters):
        if len(X) < 2:
            break
        trees = _train_tree_ensemble(X, y, n_trees=n_trees, max_depth=max_depth, seed=seed)
        disc = _disagreement_on_points(trees, X)
        k = min(40, len(X))
        top_idx = np.argsort(disc)[-k:]
        uncertain_points = X[top_idx]
        X_new = _hit_and_run_around_points(uncertain_points, B, n_new_per_iter, seed=seed, local_radius=0.05)
        y_new = []
        for x_new in X_new:
            set_sample_values(_make_sample_from_vector(vars_i, x_new)["values"])
            y_new.append(feasibility_label(cd))
        X = np.vstack([X, X_new])
        y = np.hstack([y, np.array(y_new)])
    
    new_samples = []
    start_idx = len(base_samples)
    for i, x_new in enumerate(X[start_idx:], start=start_idx):
        x_snapped = np.array(_cast_var_types(vars_i, x_new), dtype=float)
        new_samples.append(_make_sample_from_vector(vars_i, x_snapped))
        new_samples[-1]['sample_id'] = i
        new_samples[-1]['is_ensemble'] = True
    return new_samples

def add_binary_aware_boundary_samples(constraint_samples, var_bounds_map_obj, nonlinear_constraints, n_boundary_samples=50, seed=0):
    """
    Add boundary-aware samples for constraints with binary variables.
    
    When a constraint has binary variables that conditionally activate it,
    we need to sample points near the constraint boundary when it's active
    to ensure trees see both feasible and infeasible examples.
    
    Parameters:
    -----------
    constraint_samples : dict
        Existing constraint samples (will be augmented)
    var_bounds_map_obj : dict
        Variable bounds map
    nonlinear_constraints : list
        List of constraint info dicts
    n_boundary_samples : int
        Number of boundary samples to add per binary value
    seed : int
        Random seed
    """
    import numpy as np
    from .feasibility import set_sample_values, feasibility_label, constraint_signed_residual
    from pyomo.core import value
    
    rng = np.random.default_rng(seed)
    
    for constraint_info in nonlinear_constraints:
        constraint_name = constraint_info['name']
        constraint_vars = constraint_info['variables']
        constraint_obj = constraint_info['constraint_obj']
        
        # Find binary variables in this constraint
        binary_vars = [v for v in constraint_vars if v.is_binary()]
        if not binary_vars:
            continue  # No binary variables, skip
        
        # Find continuous variables
        continuous_vars = [v for v in constraint_vars if not v.is_binary() and not v.is_integer() and not v.is_fixed()]
        if not continuous_vars:
            continue  # Need continuous variables to sample boundary
        
        # Get existing samples for this constraint
        existing_samples = constraint_samples.get(constraint_name, [])
        
        # For each binary value combination, sample near the boundary
        for binary_combo in range(2 ** len(binary_vars)):
            # Decode binary combination
            binary_values = {}
            for i, bvar in enumerate(binary_vars):
                binary_values[bvar.name] = (binary_combo >> i) & 1
            
            # Sample points near the constraint boundary
            # Strategy: explicitly sample on both sides of the boundary
            # to ensure trees see both feasible and infeasible examples
            boundary_samples = []
            
            # Sample half feasible, half infeasible near boundary
            n_feasible = n_boundary_samples // 2
            n_infeasible = n_boundary_samples - n_feasible
            
            attempts = 0
            max_attempts = n_boundary_samples * 20
            
            feasible_count = 0
            infeasible_count = 0
            
            while (feasible_count < n_feasible or infeasible_count < n_infeasible) and attempts < max_attempts:
                attempts += 1
                
                # Set binary variables
                sample_values = []
                for bvar in binary_vars:
                    sample_values.append((bvar, binary_values[bvar.name]))
                
                # Sample continuous variables
                for cvar in continuous_vars:
                    if cvar.name in var_bounds_map_obj:
                        _, lb, ub = var_bounds_map_obj[cvar.name]
                        lb = lb if lb is not None else -10.0
                        ub = ub if ub is not None else 10.0
                        val = rng.uniform(lb, ub)
                        sample_values.append((cvar, val))
                
                # Set all values and check constraint
                set_sample_values(sample_values, round_integers=True)
                residual = constraint_signed_residual(constraint_obj)
                is_feasible = feasibility_label(constraint_obj)
                
                # Keep samples near boundary (residual close to 0, within tolerance)
                boundary_tolerance = 0.5  # Keep samples within 0.5 of boundary
                if abs(residual) < boundary_tolerance:
                    # Check if we need more of this type
                    if is_feasible and feasible_count < n_feasible:
                        feasible_count += 1
                        add_sample = True
                    elif not is_feasible and infeasible_count < n_infeasible:
                        infeasible_count += 1
                        add_sample = True
                    else:
                        add_sample = False
                    
                    if add_sample:
                        # Create sample dict
                        var_order = [v.name for v in constraint_vars]
                        x_values = []
                        for v in constraint_vars:
                            if v.name in binary_values:
                                x_values.append(binary_values[v.name])
                            else:
                                x_values.append(value(v))
                        
                        boundary_samples.append({
                            'sample_id': len(existing_samples) + len(boundary_samples),
                            'values': sample_values,
                            'var_order': var_order,
                            'x': x_values,
                            'is_boundary': True
                        })
            
            # Add boundary samples to existing samples
            if boundary_samples:
                if constraint_name not in constraint_samples:
                    constraint_samples[constraint_name] = []
                constraint_samples[constraint_name].extend(boundary_samples)
    
    return constraint_samples


def constraint_ensemble_adaptive_sampling(var_bounds_map_obj, nonlinear_constraints, base_samples_dict, n_iters=5, n_trees=5, n_new_per_iter=150, max_depth=4, scale_factor=0.05, seed=None):
    added = {}
    for info in nonlinear_constraints:
        base = base_samples_dict.get(info["name"], [])
        if base:
            new_samps = ensemble_adaptive_sampling_for_constraint(
                info, base, var_bounds_map_obj, 
                n_iters=n_iters, n_trees=n_trees, n_new_per_iter=n_new_per_iter,
                max_depth=max_depth, scale_factor=scale_factor, seed=seed
            )
            if new_samps:
                added[info["name"]] = new_samps
    return added

