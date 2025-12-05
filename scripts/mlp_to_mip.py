#!/usr/bin/env python3
"""
Export trained MLPs (with ReLU or Sigmoid activations) to MIP format.

For ReLU: Exact encoding using big-M formulation with binary variables.
For Sigmoid: Piecewise linear approximation using SOS2 or breakpoints.
"""

import numpy as np
from pyomo.environ import Var, Binary, Reals, Constraint, Expression
from sklearn.neural_network import MLPClassifier


def export_mlp_to_mip(mlp, var_order, var_bounds_map, M_factor=1.1, 
                       sigmoid_breakpoints=20, sigmoid_range=(-5, 5), verbose=False):
    """
    Export a trained MLP to MIP formulation.
    
    Parameters:
    -----------
    mlp : MLPClassifier
        Trained MLP classifier
    var_order : list
        List of variable names in the order they appear in the feature matrix
    var_bounds_map : dict
        Dictionary mapping variable names to (var_obj, lb, ub) tuples
    M_factor : float
        Factor for big-M values (M = M_factor * max(|lb|, |ub|))
    sigmoid_breakpoints : int
        Number of breakpoints for piecewise linear approximation of sigmoid
    sigmoid_range : tuple
        Range (min, max) for sigmoid approximation
    verbose : bool
        Print detailed information
        
    Returns:
    --------
    mlp_structure : dict
        Dictionary containing:
        - 'layers': list of layer information
        - 'activation': 'relu' or 'logistic'
        - 'var_order': variable order
        - 'output_threshold': threshold for binary classification (typically 0.5)
    """
    if not isinstance(mlp, MLPClassifier):
        raise TypeError(f"Expected MLPClassifier, got {type(mlp)}")
    
    activation = mlp.activation
    if activation not in ['relu', 'logistic']:
        raise ValueError(f"Unsupported activation: {activation}. Only 'relu' and 'logistic' are supported.")
    
    coefs = mlp.coefs_
    intercepts = mlp.intercepts_
    
    layers = []
    n_inputs = len(var_order)
    
    layers.append({
        'type': 'input',
        'size': n_inputs,
        'var_names': var_order
    })
    
    for i, (coef, intercept) in enumerate(zip(coefs[:-1], intercepts[:-1])):
        n_neurons = coef.shape[1]
        layers.append({
            'type': 'hidden',
            'layer_idx': i,
            'size': n_neurons,
            'weights': coef,
            'biases': intercept,
            'activation': activation
        })
    
    output_coef = coefs[-1]
    output_intercept = intercepts[-1]
    n_outputs = output_coef.shape[1]
    
    output_activation = getattr(mlp, 'out_activation_', 'identity')
    if output_activation == 'logistic':
        output_activation_type = 'logistic'
        output_threshold = 0.0
    else:
        output_activation_type = 'identity'
        output_threshold = 0.5
    
    layers.append({
        'type': 'output',
        'size': n_outputs,
        'weights': output_coef,
        'biases': output_intercept,
        'activation': output_activation_type
    })
    
    mlp_structure = {
        'layers': layers,
        'activation': activation,
        'var_order': var_order,
        'output_threshold': output_threshold,
        'sigmoid_breakpoints': sigmoid_breakpoints if activation == 'logistic' else None,
        'sigmoid_range': sigmoid_range if activation == 'logistic' else None
    }
    
    if verbose:
        print(f"  MLP structure: {n_inputs} inputs -> ", end="")
        for layer in layers[1:-1]:
            print(f"{layer['size']} ({activation}) -> ", end="")
        print(f"{layers[-1]['size']} outputs")
        print(f"  Activation: {activation}")
        if activation == 'logistic':
            print(f"  Sigmoid approximation: {sigmoid_breakpoints} breakpoints in range {sigmoid_range}")
    
    return mlp_structure


def add_mlp_constraints_to_mip(mip_model, mlp_structure, var_name_to_component, 
                                constraint_name, var_bounds_map, M_factor=1.1,
                                feasibility_threshold=0.5, verbose=False):
    """
    Add MLP constraints to a MIP model.
    
    Parameters:
    -----------
    mip_model : ConcreteModel
        Pyomo MIP model to add constraints to
    mlp_structure : dict
        MLP structure from export_mlp_to_mip
    var_name_to_component : dict
        Dictionary mapping variable names to Pyomo Var components
    constraint_name : str
        Name of the constraint (for naming MIP variables)
    var_bounds_map : dict
        Dictionary mapping variable names to (var_obj, lb, ub) tuples
    M_factor : float
        Factor for big-M values
    feasibility_threshold : float
        Threshold for feasibility (output >= threshold means feasible)
    verbose : bool
        Print detailed information
        
    Returns:
    --------
    output_var : Var
        Output variable of the MLP (for use in feasibility constraint)
    """
    activation = mlp_structure['activation']
    layers = mlp_structure['layers']
    var_order = mlp_structure['var_order']
    
    M_input = {}
    for var_name in var_order:
        _, lb, ub = var_bounds_map[var_name]
        if lb is None:
            lb = -100.0
        if ub is None:
            ub = 100.0
        M_input[var_name] = M_factor * max(abs(lb), abs(ub))
    
    layer_outputs = {}
    
    input_layer = layers[0]
    for i, var_name in enumerate(input_layer['var_names']):
        layer_outputs[(-1, i)] = var_name_to_component[var_name]
    
    for layer_idx_in_list, layer in enumerate(layers[1:-1], start=1):
        actual_layer_idx = layer['layer_idx']
        n_neurons = layer['size']
        weights = layer['weights']
        biases = layer['biases']
        layer_activation = layer['activation']
        
        if layer_idx_in_list == 1:
            prev_vars = [layer_outputs[(-1, i)] for i in range(layers[0]['size'])]
        else:
            prev_layer = layers[layer_idx_in_list - 1]
            prev_vars = [layer_outputs[(prev_layer['layer_idx'], i)] for i in range(prev_layer['size'])]
        
        for neuron_idx in range(n_neurons):
            z_var_name = f"z_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}"
            z_var = Var(within=Reals)
            mip_model.add_component(z_var_name, z_var)
            
            z_expr = sum(weights[i, neuron_idx] * prev_vars[i] for i in range(len(prev_vars))) + biases[neuron_idx]
            mip_model.add_component(
                f"z_expr_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}",
                Constraint(expr=z_var == z_expr)
            )
            
            a_var_name = f"a_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}"
            if layer_activation == 'relu':
                a_var = Var(within=Reals, bounds=(0, None))
                d_var = Var(within=Binary)
                
                mip_model.add_component(a_var_name, a_var)
                mip_model.add_component(f"d_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}", d_var)
                
                if layer_idx_in_list == 1:
                    M_z = sum(abs(weights[i, neuron_idx]) * M_input[var_order[i]] for i in range(len(prev_vars))) + abs(biases[neuron_idx])
                else:
                    max_prev_output = 1000.0
                    M_z = sum(abs(weights[i, neuron_idx]) * max_prev_output for i in range(len(prev_vars))) + abs(biases[neuron_idx])
                M_z = M_factor * M_z
                mip_model.add_component(
                    f"relu_lb1_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}",
                    Constraint(expr=a_var >= 0)
                )
                mip_model.add_component(
                    f"relu_lb2_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}",
                    Constraint(expr=a_var >= z_var)
                )
                mip_model.add_component(
                    f"relu_ub1_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}",
                    Constraint(expr=a_var <= z_var + M_z * (1 - d_var))
                )
                mip_model.add_component(
                    f"relu_ub2_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}",
                    Constraint(expr=a_var <= M_z * d_var)
                )
                mip_model.add_component(
                    f"relu_indicator_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}",
                    Constraint(expr=z_var >= -M_z * (1 - d_var))
                )
                mip_model.add_component(
                    f"relu_indicator2_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}",
                    Constraint(expr=z_var <= M_z * d_var)
                )
                
                layer_outputs[(actual_layer_idx, neuron_idx)] = a_var
                
            elif layer_activation == 'logistic':
                a_var = Var(within=Reals, bounds=(0, 1))
                mip_model.add_component(a_var_name, a_var)
                
                sigmoid_min, sigmoid_max = mlp_structure['sigmoid_range']
                n_breakpoints = mlp_structure['sigmoid_breakpoints']
                
                z_breaks = np.linspace(sigmoid_min, sigmoid_max, n_breakpoints)
                a_breaks = 1.0 / (1.0 + np.exp(-z_breaks))
                
                lambda_vars = []
                for bp_idx in range(n_breakpoints):
                    lambda_var_name = f"lambda_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}_BP{bp_idx}"
                    lambda_var = Var(within=Reals, bounds=(0.0, 1.0))
                    mip_model.add_component(lambda_var_name, lambda_var)
                    lambda_vars.append(lambda_var)
                
                mip_model.add_component(
                    f"sos2_sum_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}",
                    Constraint(expr=sum(lambda_vars) == 1.0)
                )
                
                mip_model.add_component(
                    f"z_pwl_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}",
                    Constraint(expr=z_var == sum(lambda_vars[bp_idx] * z_breaks[bp_idx] for bp_idx in range(n_breakpoints)))
                )
                
                mip_model.add_component(
                    f"a_pwl_{constraint_name}_L{actual_layer_idx}_N{neuron_idx}",
                    Constraint(expr=a_var == sum(lambda_vars[bp_idx] * a_breaks[bp_idx] for bp_idx in range(n_breakpoints)))
                )
                
                layer_outputs[(actual_layer_idx, neuron_idx)] = a_var
            else:
                raise ValueError(f"Unsupported activation: {layer_activation}")
    
    output_layer = layers[-1]
    output_weights = output_layer['weights']
    output_biases = output_layer['biases']
    
    if len(layers) == 2:
        prev_vars = [layer_outputs[(-1, i)] for i in range(layers[0]['size'])]
    else:
        last_hidden_layer = layers[-2]
        prev_vars = [layer_outputs[(last_hidden_layer['layer_idx'], i)] for i in range(last_hidden_layer['size'])]
    
    output_var_name = f"mlp_output_{constraint_name}"
    output_var = Var(within=Reals)
    mip_model.add_component(output_var_name, output_var)
    
    raw_output_var_name = f"mlp_raw_output_{constraint_name}"
    raw_output_var = Var(within=Reals)
    mip_model.add_component(raw_output_var_name, raw_output_var)
    
    raw_output_expr = sum(output_weights[i, 0] * prev_vars[i] for i in range(len(prev_vars))) + output_biases[0]
    mip_model.add_component(
        f"mlp_raw_output_expr_{constraint_name}",
        Constraint(expr=raw_output_var == raw_output_expr)
    )
    
    output_activation = output_layer.get('activation', 'identity')
    if output_activation == 'logistic':
        mip_model.add_component(
            f"mlp_feasible_{constraint_name}",
            Constraint(expr=raw_output_var >= 0.0)
        )
        output_var = raw_output_var
    else:
        output_var = raw_output_var
        mip_model.add_component(
            f"mlp_feasible_{constraint_name}",
            Constraint(expr=output_var >= feasibility_threshold)
        )
    
    return output_var

