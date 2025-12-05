#!/usr/bin/env python3
"""
Projected Gradient Descent (PGD) repair step for improving feasibility
and objective, following the penalty formulation used in the paper:

    min_x  f(x) + mu * sum_i max(0, -g_i(x))^2

where g_i(x) >= 0 encodes feasibility of constraint i.
"""

import numpy as np
from pyomo.core import value, Objective, minimize, maximize
from .feasibility import (
    set_sample_values,
    constraint_signed_residual,
    feasibility_label,
)


def _get_active_objective(pyomo_model):
    """Return (expr, sense_sign) for the first active objective.

    sense_sign = +1 if the Pyomo objective is Minimize
                 -1 if it is Maximize
    so that we always treat the problem as minimization.
    """
    obj_comp = None
    for obj in pyomo_model.component_objects(Objective, active=True, descend_into=True):
        obj_comp = obj
        break

    if obj_comp is None:
        return None, None

    obj_expr = None
    obj_sense = None
    for idx in obj_comp:
        obj_expr = obj_comp[idx].expr
        obj_sense = obj_comp[idx].sense
        break

    if obj_expr is None:
        return None, None

    sense_sign = 1.0 if obj_sense == minimize else -1.0
    return obj_expr, sense_sign


def evaluate_penalty(pyomo_model, constraint_info_list, var_list, x_vec,
                     mu=100.0):
    """
    Evaluate the penalized objective:

        phi(x) = sense_sign * f(x) + mu * sum_i max(0, -g_i(x))^2

    where g_i(x) is the signed residual (>=0 feasible, <0 violated).
    """
    sample_values = [(var_list[i], x_vec[i]) for i in range(len(var_list))]
    set_sample_values(sample_values, round_integers=True)

    obj_expr, sense_sign = _get_active_objective(pyomo_model)
    if obj_expr is None:
        f_val = 0.0
    else:
        f_val = sense_sign * value(obj_expr)

    penalty = 0.0
    for info in constraint_info_list:
        cd = info["constraint_obj"]
        res = constraint_signed_residual(cd)        # >= 0 feasible, < 0 violated
        viol = max(0.0, -res)
        penalty += viol * viol

    phi = f_val + mu * penalty
    return phi


def compute_penalty_gradient(pyomo_model, constraint_info_list, var_list,
                             x_vec, mu=100.0, eps=1e-6, use_autodiff=True):
    """
    Compute gradient of the penalized objective phi(x).
    Tries automatic differentiation first, falls back to finite differences.

    Returns:
        phi_base, grad  (phi at x_vec, gradient as np.ndarray)
    """
    n = len(var_list)
    grad = np.zeros(n)

    phi_base = evaluate_penalty(pyomo_model, constraint_info_list,
                                var_list, x_vec, mu=mu)

    if use_autodiff:
        try:
            from pyomo.core.expr.calculus.derivatives import differentiate
            
            sample_values = [(var_list[i], x_vec[i]) for i in range(len(var_list))]
            set_sample_values(sample_values, round_integers=True)
            
            obj_expr, sense_sign = _get_active_objective(pyomo_model)
            
            if obj_expr is not None:
                for i, var in enumerate(var_list):
                    try:
                        grad_obj = differentiate(obj_expr, wrt=var)
                        grad[i] = sense_sign * value(grad_obj)
                    except:
                        grad[i] = 0.0
            else:
                grad.fill(0.0)
            
            for info in constraint_info_list:
                cd = info["constraint_obj"]
                res = constraint_signed_residual(cd)
                viol = max(0.0, -res)
                
                if viol > 1e-10:
                    try:
                        if hasattr(cd, 'body'):
                            body = cd.body
                        else:
                            continue
                        
                        has_lb = cd.has_lb()
                        has_ub = cd.has_ub()
                        
                        for i, var in enumerate(var_list):
                            try:
                                grad_body = differentiate(body, wrt=var)
                                grad_body_val = value(grad_body)
                                
                                if has_lb and not has_ub:
                                    grad_res = grad_body_val
                                elif has_ub and not has_lb:
                                    grad_res = -grad_body_val
                                elif has_lb and has_ub:
                                    lb_val = value(cd.lower())
                                    ub_val = value(cd.upper())
                                    body_val = value(body)
                                    if body_val - lb_val < ub_val - body_val:
                                        grad_res = grad_body_val
                                    else:
                                        grad_res = -grad_body_val
                                else:
                                    grad_res = 0.0
                                
                                grad[i] += mu * (-2.0 * viol * grad_res)
                            except:
                                pass
                    except:
                        pass
            
            if np.any(np.abs(grad) > 1e-10):
                return phi_base, grad
        except ImportError:
            pass
        except Exception as e:
            pass
    
    for j in range(n):
        x_minus = np.array(x_vec, copy=True)
        x_minus[j] -= eps
        phi_minus = evaluate_penalty(pyomo_model, constraint_info_list,
                                     var_list, x_minus, mu=mu)
        
        x_plus = np.array(x_vec, copy=True)
        x_plus[j] += eps
        phi_plus = evaluate_penalty(pyomo_model, constraint_info_list,
                                    var_list, x_plus, mu=mu)
        
        grad[j] = (phi_plus - phi_minus) / (2.0 * eps)

    return phi_base, grad


def pgd_repair_step(solution_dict,
                    constraint_info_list,
                    var_list,
                    var_bounds_map_obj,
                    pyomo_model,
                    max_iter=500,
                    step_size=None,  # Auto-initialize if None
                    mu=100.0,
                    tol=1e-10,
                    backtracking=True,
                    bt_factor=0.85,  # Less aggressive backtracking (was 0.7)
                    bt_min_step=1e-10,
                    armijo_c1=1e-5,  # Armijo condition parameter (more lenient)
                    use_momentum=True,  # Use momentum for faster convergence
                    momentum_beta=0.9,  # Momentum parameter (0.9 is standard)
                    use_second_order=False,  # Use diagonal Hessian approximation
                    verbose=False,
                    track_history=False):
    """
    Perform projected gradient descent on the penalized objective
    phi(x) = f(x) + mu * sum_i max(0, -g_i(x))^2.

    Parameters
    ----------
    solution_dict : dict
        Initial point from the MIP (var_name -> value).
    constraint_info_list : list
        Each element is a dict with at least key "constraint_obj".
    var_list : list
        List of Pyomo Var objects that define the ordering of coordinates.
    var_bounds_map_obj : dict
        Mapping: var_name -> (var_obj, lb, ub).
    pyomo_model : ConcreteModel
        Original Pyomo model, used to evaluate f and g_i.
    max_iter : int
        Maximum number of PGD iterations.
    step_size : float
        Initial step size for PGD.
    mu : float
        Penalty parameter multiplying sum of squared violations.
    tol : float
        Gradient-norm tolerance for stopping.
    backtracking : bool
        If True, use simple backtracking to ensure decrease of phi.
    bt_factor : float
        Factor in (0,1) by which we shrink step_size during backtracking.
    bt_min_step : float
        Minimal admissible step size during backtracking.
    armijo_c1 : float
        Armijo condition parameter
    use_momentum : bool
        If True, use momentum (Polyak momentum) for faster convergence. Default True.
    momentum_beta : float
        Momentum parameter in [0,1). Higher values (e.g., 0.9) give more momentum.
    use_second_order : bool
        If True, use diagonal Hessian approximation for adaptive per-dimension step sizes.
        This provides second-order information for faster convergence.
    verbose : bool
        If True, print progress every few iterations.
    track_history : bool
        If True, return a list of (var_name -> value) dicts per iteration.

    Returns
    -------
    repaired_solution : dict
        Final point after PGD (var_name -> value).
    feasibility_info : dict
        Summary of constraint satisfaction.
    history : list (optional)
        Only if track_history=True: list of dicts with the trajectory.
    """
    # Initial vector
    var_names = [v.name for v in var_list]
    x_vec = np.array([solution_dict.get(name, 0.0) for name in var_names],
                     dtype=float)

    # Bounds
    bounds = []
    for var in var_list:
        name = var.name
        if name in var_bounds_map_obj:
            _, lb, ub = var_bounds_map_obj[name]
            lb = -np.inf if lb is None else lb
            ub = np.inf if ub is None else ub
            bounds.append((lb, ub))
        else:
            bounds.append((-np.inf, np.inf))

    history = []
    if track_history:
        history.append({var_names[i]: x_vec[i] for i in range(len(var_names))})

    # Initial feasibility check
    initial_feas = check_feasibility(solution_dict, constraint_info_list, var_list)
    initial_violations = initial_feas['num_violated']
    
    if verbose:
        print(f"PGD repair: Starting with {initial_violations} violated constraints")
        if initial_violations > 0:
            print(f"  Violated constraints: {[v.get('name', 'unknown') for v in initial_feas.get('violated_constraints', [])]}")
        else:
            print(f"  Starting feasible (note: PGD may step out of feasibility; "
                  f"we will track best feasible point).")
    
    # Keep track of best feasible iterate w.r.t. original objective
    best_feasible_x = x_vec.copy()
    best_feasible_val = np.inf
    obj_expr, sense_sign = _get_active_objective(pyomo_model)
    
    # Track objective improvement for early stopping in optimization phase
    best_obj_improvement_iter = -1  # Iteration when we last improved objective (-1 means not yet improved)
    obj_improvement_tol = 1e-6  # Minimum objective improvement to continue
    max_iterations_without_improvement = 30  # Stop if no improvement for this many iterations in optimization phase
    
    def _update_best_feasible(x, iteration=0):
        """Update best feasible point if current point is feasible and better."""
        nonlocal best_feasible_x, best_feasible_val, best_obj_improvement_iter
        # Set variable values (round integers to avoid warnings)
        sample_values = [(var_list[i], x[i]) for i in range(len(var_list))]
        set_sample_values(sample_values, round_integers=True)
        
        # Check feasibility
        feas = check_feasibility(
            {var_list[i].name: x[i] for i in range(len(var_list))},
            constraint_info_list,
            var_list,
        )
        if not feas["is_feasible"]:
            return
        
        # Compute true objective f(x)
        if obj_expr is None:
            f_val = 0.0
        else:
            f_val = sense_sign * value(obj_expr)  # sense_sign already flips to minimization
        
        if f_val < best_feasible_val - obj_improvement_tol:  # Only update if significant improvement
            best_feasible_val = f_val
            best_feasible_x = x.copy()
            best_obj_improvement_iter = iteration  # Track when we last improved
    
    # Initialize incumbent
    _update_best_feasible(x_vec, iteration=0)

    # Adaptive penalty: start high to get feasibility, then reduce to optimize objective
    mu_current = mu  # Current penalty parameter
    mu_min = 0.1  # Minimum penalty (keep small to maintain feasibility, reduced from 1.0)
    mu_reduction_factor = 0.8  # Reduce penalty by 20% when feasible (more aggressive)
    feasible_for_iterations = 0  # Track consecutive feasible iterations
    min_feasible_iterations = 3  # Require 3 consecutive feasible iterations before reducing penalty (reduced from 5)
    phase = "feasibility"  # "feasibility" or "optimization"
    # Also switch to optimization if violations are very small (near-feasible)
    near_feasible_tol = 1e-4  # Consider "near feasible" if max violation is below this

    # Auto-initialize step size if not provided
    # Use simpler, more conservative initialization for better stability with momentum
    if step_size is None:
        # Use inverse Lipschitz estimate: step_size ~ 1 / ||grad||
        phi_init, grad_init = compute_penalty_gradient(
            pyomo_model, constraint_info_list, var_list, x_vec, mu=mu_current
        )
        grad_norm_init = np.linalg.norm(grad_init)
        if grad_norm_init > 1e-10:
            step_size = 0.5 / grad_norm_init  # More conservative: use 0.5 instead of 1.0
        else:
            step_size = 0.01  # Smaller constant default
        step_size = min(step_size, 0.5)  # Cap at reasonable value (reduced from 1.0)
        if verbose:
            print(f"Auto-initialized step_size = {step_size:.4f}")

    # Adaptive step size
    alpha = step_size
    prev_phi = None
    
    # Momentum: velocity vector for accelerated convergence
    velocity = np.zeros(len(var_list))
    prev_grad = None  # Track previous gradient for smooth momentum updates
    
    # Second-order: diagonal Hessian approximation (for adaptive step sizes per dimension)
    if use_second_order:
        hessian_diag = np.ones(len(var_list))  # Initialize to identity
        hessian_epsilon = 1e-8  # Small constant for numerical stability
    if verbose:
        print(f"  Using adaptive penalty: initial mu={mu:.1f}, min mu={mu_min:.1f}")

    # PGD loop
    for it in range(max_iter):
        phi_val, grad = compute_penalty_gradient(
            pyomo_model, constraint_info_list, var_list, x_vec, mu=mu_current
        )

        grad_norm = np.linalg.norm(grad)
        
        # Just for diagnostics
        current_feas = check_feasibility(
            {var_names[i]: x_vec[i] for i in range(len(var_names))},
            constraint_info_list, var_list
        )
        current_violations = current_feas['num_violated']
        
        # Check for near-feasibility (small violations)
        max_violation = 0.0
        if current_violations > 0:
            # Compute maximum violation magnitude
            sample_values = [(var_list[i], x_vec[i]) for i in range(len(var_list))]
            set_sample_values(sample_values, round_integers=True)
            for info in constraint_info_list:
                cd = info["constraint_obj"]
                res = constraint_signed_residual(cd)
                if res < 0:  # Violated
                    max_violation = max(max_violation, abs(res))
        
        # Adaptive penalty: reduce if feasible or near-feasible for several iterations
        is_near_feasible = (current_violations == 0) or (max_violation < near_feasible_tol)
        
        if is_near_feasible:
            feasible_for_iterations += 1
            if phase == "feasibility" and feasible_for_iterations >= min_feasible_iterations:
                # Switch to optimization phase: reduce penalty to allow better objective optimization
                phase = "optimization"
                mu_current = max(mu_current * mu_reduction_factor, mu_min)
                if verbose:
                    print(f"  Phase switch to optimization at iter {it}: reducing mu to {mu_current:.2f} "
                          f"(violations={current_violations}, max_viol={max_violation:.2e})")
                feasible_for_iterations = 0  # Reset counter
        else:
            feasible_for_iterations = 0
            # If we become significantly infeasible again, increase penalty slightly
            if phase == "optimization" and max_violation > near_feasible_tol * 10 and mu_current < mu:
                mu_current = min(mu_current * 1.5, mu)  # Increase penalty but cap at original
                if verbose:
                    print(f"  Significant infeasibility detected at iter {it}: increasing mu to {mu_current:.2f}")
        
        # Check convergence
        converged = False
        if phase == "optimization" and current_violations == 0:
            # In optimization phase, check if we're still improving the objective
            if best_obj_improvement_iter >= 0:  # Only check if we've improved at least once
                if it - best_obj_improvement_iter > max_iterations_without_improvement:
                    if verbose:
                        print(f"PGD converged at iter {it}: no objective improvement for "
                              f"{max_iterations_without_improvement} iterations "
                              f"(best obj = {best_feasible_val:.6f})")
                    converged = True
            # Also check gradient norm (with relaxed tolerance in optimization phase)
            if not converged and grad_norm < tol * 10:  # More relaxed tolerance in optimization
                if verbose:
                    print(f"PGD converged at iter {it}: ||grad|| = {grad_norm:.2e} "
                          f"(optimization phase, best obj = {best_feasible_val:.6f})")
                converged = True
        elif grad_norm < tol:
            if verbose:
                print(f"PGD converged at iter {it}: ||grad|| = {grad_norm:.2e}, "
                      f"violations = {current_violations}, phase={phase}, mu={mu_current:.2f}")
            converged = True
        
        if converged:
            break

        # Update momentum (Polyak momentum) with smooth damping
        if use_momentum:
            # Check if gradient direction has changed significantly (indicates oscillation)
            if prev_grad is not None:
                grad_dot_prev = np.dot(grad, prev_grad)
                grad_norm_prev = np.linalg.norm(prev_grad)
                if grad_norm_prev > 1e-10:
                    cos_angle = grad_dot_prev / (grad_norm * grad_norm_prev)
                    # If gradient direction changed significantly (cos < 0.5), damp momentum
                    if cos_angle < 0.5:
                        # Damp momentum more aggressively when direction changes
                        velocity = velocity * 0.5  # Reduce momentum by half
            
            # Standard momentum update
            velocity = momentum_beta * velocity + grad
            
            # Clip velocity to prevent excessive momentum buildup
            velocity_norm = np.linalg.norm(velocity)
            max_velocity_norm = 10.0 * grad_norm  # Cap at 10x current gradient norm
            if velocity_norm > max_velocity_norm:
                velocity = velocity * (max_velocity_norm / velocity_norm)
            
            direction = -velocity
            grad_dot_dir = np.dot(grad, direction)
            
            # Safeguard: if momentum direction is not a descent direction, gradually reduce momentum
            if grad_dot_dir >= 0:
                # Instead of hard reset, gradually reduce momentum
                velocity = velocity * 0.3  # Strong damping instead of reset
                direction = -velocity
                grad_dot_dir = np.dot(grad, direction)
                
                # If still not a descent direction, use pure gradient
                if grad_dot_dir >= 0:
                    velocity[:] = 0.0
                    direction = -grad
                    grad_dot_dir = -np.dot(grad, grad)  # = -||grad||^2 < 0
            
            prev_grad = grad.copy()
        else:
            direction = -grad
            grad_dot_dir = -np.dot(grad, grad)  # = -||grad||^2 < 0
            prev_grad = None
        
        # Apply second-order scaling if enabled (diagonal preconditioning)
        # Note: This can make dynamics erratic, so use with caution
        if use_second_order:
            # Update diagonal Hessian approximation using gradient differences
            # Simple approach: accumulate squared gradients (AdaGrad-style)
            hessian_diag = hessian_diag + grad**2
            # Scale direction by inverse of diagonal Hessian
            direction = direction / (np.sqrt(hessian_diag) + hessian_epsilon)
            # Recompute grad_dot_dir after scaling (should still be negative)
            grad_dot_dir = np.dot(grad, direction)
        
        alpha_current = alpha

        if backtracking:
            # Line search along direction (penalty method: allow infeasible steps)
            max_backtrack = 30  # Increased from 20 to allow more backtracking
            backtrack_count = 0
            accepted = False
            
            while backtrack_count < max_backtrack and alpha_current > bt_min_step:
                # Candidate step (project only onto simple bounds)
                # NOTE: Allow binary variables to be continuous during optimization
                # We'll round them only when checking feasibility
                x_candidate = x_vec + alpha_current * direction
                for i, (lb, ub) in enumerate(bounds):
                    x_candidate[i] = np.clip(x_candidate[i], lb, ub)
                    # Keep binary variables in [0,1] during optimization (don't project to {0,1})
                    # They'll be rounded when checking feasibility
                
                # Evaluate penalized objective (use current adaptive mu)
                phi_candidate = evaluate_penalty(
                    pyomo_model, constraint_info_list, var_list,
                    x_candidate, mu=mu_current
                )
                
                # Armijo condition: sufficient decrease in phi
                armijo_bound = phi_val + armijo_c1 * alpha_current * grad_dot_dir
                if phi_candidate <= armijo_bound:
                    accepted = True
                    break
                
                # Otherwise shrink step and try again
                alpha_current *= bt_factor
                backtrack_count += 1

            if not accepted or alpha_current <= bt_min_step:
                if verbose:
                    reason = "no acceptable step" if not accepted else "step too small"
                    print(f"PGD stopped at iter {it}: {reason} (alpha={alpha_current:.2e})")
                break
            
            # Smooth step size adaptation (prevent large jumps)
            if backtrack_count == 0 and prev_phi is not None:
                # Step was accepted easily, slightly increase (smooth growth)
                alpha = min(alpha_current * 1.1, 1.0)  # Small 10% increase, cap at 1.0
            elif backtrack_count > 3:
                # Needed significant backtracking, slightly decrease
                alpha = max(alpha_current * 0.9, 1e-4)  # Small 10% decrease
            else:
                alpha = alpha_current
        else:
            # No backtracking: simple step
            x_candidate = x_vec + alpha_current * direction
            for i, (lb, ub) in enumerate(bounds):
                x_candidate[i] = np.clip(x_candidate[i], lb, ub)
                # Keep binary variables in [0,1] during optimization (don't project to {0,1})
                # They'll be rounded when checking feasibility

        # Accept step
        prev_phi = phi_val
        x_vec = x_candidate
        
        # Track best feasible incumbent in real objective
        _update_best_feasible(x_vec, iteration=it)
        
        if track_history:
            history.append({var_names[i]: x_vec[i] for i in range(len(var_names))})

        if verbose and (it % 20 == 0 or it == max_iter - 1):
            # Compute current objective value for display
            sample_values = [(var_list[i], x_vec[i]) for i in range(len(var_list))]
            set_sample_values(sample_values, round_integers=True)
            if obj_expr is not None:
                obj_val = sense_sign * value(obj_expr)
            else:
                obj_val = 0.0
            print(f"PGD iter {it}: obj = {obj_val:.6f}, violations = {current_violations}, mu = {mu_current:.2f}")

    # Build final "repaired" solution as the *best feasible* iterate we saw
    repaired_solution = {var_names[i]: best_feasible_x[i] for i in range(len(var_names))}

    # Feasibility report (same style as your previous code)
    feasibility_info = check_feasibility(repaired_solution,
                                         constraint_info_list,
                                         var_list)
    
    if verbose:
        final_violations = feasibility_info['num_violated']
        if final_violations > 0:
            print(f"\nPGD repair finished: {final_violations} constraints still violated in best feasible point")
            violated_names = [v.get('name', 'unknown') for v in feasibility_info.get('violated_constraints', [])]
            print(f"  Violated: {violated_names[:10]}{'...' if len(violated_names) > 10 else ''}")
        else:
            print(f"\nPGD repair: Best feasible point found (objective = {best_feasible_val:.6f})")

    if track_history:
        return repaired_solution, feasibility_info, history
    else:
        return repaired_solution, feasibility_info


def check_feasibility(solution_dict, constraint_info_list, var_list, tol=1e-6):
    """
    Check feasibility of a solution (same convention as before).
    """
    sample_values = [(v, solution_dict.get(v.name, 0.0)) for v in var_list]
    set_sample_values(sample_values, round_integers=False)  # Don't round here - values should already be correct

    violated = []
    satisfied = []

    for info in constraint_info_list:
        cd = info["constraint_obj"]
        res = constraint_signed_residual(cd)
        feas = feasibility_label(cd, eps=tol)
        if feas:
            satisfied.append(info["name"])
        else:
            violated.append({"name": info["name"], "residual": res})

    return {
        "is_feasible": len(violated) == 0,
        "num_violated": len(violated),
        "num_satisfied": len(satisfied),
        "violated_constraints": violated,
        "satisfied_constraints": satisfied,
    }
