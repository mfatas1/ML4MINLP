import numpy as np
from pyomo.core import value

def set_sample_values(sample_values, round_integers=False):
    """
    Set variable values in Pyomo model.
    
    Parameters:
    -----------
    sample_values : list of (var, value) tuples
        Variables and their values to set
    round_integers : bool
        If True, round integer/binary variables to nearest integer before setting.
        This prevents Pyomo warnings when setting integer variables to float values
        (e.g., during continuous optimization like PGD).
    """
    for v, val in sample_values:
        if round_integers and (v.is_integer() or v.is_binary()):
            val = int(round(val))
        v.set_value(val)

def feasibility_label(cdata, eps=1e-6):
    b = value(cdata.body)
    has_lb, has_ub = cdata.has_lb(), cdata.has_ub()
    if has_lb and not has_ub:
        return 1 if b >= value(cdata.lower()) - eps else 0
    if has_ub and not has_lb:
        return 1 if b <= value(cdata.upper()) + eps else 0
    if has_lb and has_ub:
        return 1 if (b >= value(cdata.lower()) - eps) and (b <= value(cdata.upper()) + eps) else 0
    return 1

def constraint_signed_residual(cdata, eps=1e-12):
    b = value(cdata.body)
    has_lb, has_ub = cdata.has_lb(), cdata.has_ub()
    if has_lb and not has_ub:
        return b - value(cdata.lower())
    if has_ub and not has_lb:
        return value(cdata.upper()) - b
    if has_lb and has_ub:
        lb, ub = value(cdata.lower()), value(cdata.upper())
        return min(b - lb, ub - b)
    return max(0.0, 1.0 - eps)

def _normalize_rows(X, bounds):
    Xn = np.empty_like(X, dtype=float)
    for j, (lb, ub) in enumerate(bounds):
        lb = -1.0 if lb is None else lb
        ub = 1.0 if ub is None else ub
        if ub == lb:
            Xn[:, j] = 0.5
        else:
            Xn[:, j] = np.clip((X[:, j] - lb) / (ub - lb), 0.0, 1.0)
    return Xn

def label_constraint_samples(constraint_info, samples_for_constraint):
    cd = constraint_info["constraint_obj"]
    vars_i = sorted(constraint_info["variables"], key=lambda v: v.name)
    dataset = []
    for s in samples_for_constraint:
        set_sample_values(s["values"])
        x = []
        for v in vars_i:
            for var_obj, val in s["values"]:
                if var_obj is v:
                    x.append(val)
                    break
        dataset.append({"x": x, "y": feasibility_label(cd), "var_order": [v.name for v in vars_i], "is_knn": s.get('is_knn', False), "is_ensemble": s.get('is_ensemble', False), "is_boundary": s.get('is_boundary', False)})
    return dataset

