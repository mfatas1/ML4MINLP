#!/usr/bin/env python3
"""
Train multilayer perceptrons (MLPs) with ReLU or Sigmoid activations for constraint feasibility classification.
"""

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def train_mlp_for_constraint(X, y, activation='relu', hidden_layer_sizes=(100, 50),
                              max_iter=500, alpha=0.0001, learning_rate='adaptive',
                              use_calibration=True, random_state=0, 
                              min_val_f1=0.5, min_val_accuracy=0.6,
                              max_iterations_without_improvement=3, verbose=False):
    """
    Train an MLP classifier for a single constraint with validation-based early stopping.
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Binary labels (1 = feasible, 0 = infeasible)
    activation : str
        Activation function: 'relu' or 'logistic' (sigmoid)
    hidden_layer_sizes : tuple
        Number of neurons in each hidden layer, e.g., (100, 50) = 2 layers with 100 and 50 neurons
    max_iter : int
        Maximum number of iterations
    alpha : float
        L2 regularization parameter
    learning_rate : str
        Learning rate schedule ('constant', 'invscaling', 'adaptive')
    use_calibration : bool
        Whether to use calibrated probabilities
    random_state : int
        Random seed
    min_val_f1 : float
        Minimum validation F1 score required
    min_val_accuracy : float
        Minimum validation accuracy required
    max_iterations_without_improvement : int
        Early stopping: stop if validation doesn't improve for this many iterations
    verbose : bool
        Print training progress
        
    Returns:
    --------
    clf : MLPClassifier
        Trained MLP classifier
    cal : CalibratedClassifierCV or None
        Calibrated classifier (if use_calibration=True)
    metrics : dict
        Training and validation metrics
    """
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)
    
    best_clf = None
    best_val_f1 = -1
    best_val_acc = -1
    iterations_without_improvement = 0
    
    if verbose:
        print(f"  Training MLP with {activation} activation...")
    
    for attempt in range(max_iterations_without_improvement + 1):
        clf = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver='adam',
            alpha=alpha,
            batch_size='auto',
            learning_rate=learning_rate,
            learning_rate_init=0.001,
            max_iter=max_iter,
            shuffle=True,
            random_state=random_state + attempt,
            tol=1e-4,
            verbose=False,
            warm_start=False,
            momentum=0.9,
            nesterovs_momentum=True,
            early_stopping=True,
            validation_fraction=0.1,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-8
        )
        
        clf.fit(Xtr, ytr)
        
        yva_pred = clf.predict(Xva)
        val_acc = accuracy_score(yva, yva_pred)
        val_f1 = f1_score(yva, yva_pred, zero_division=0.0)
        
        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_acc > best_val_acc):
            best_clf = clf
            best_val_f1 = val_f1
            best_val_acc = val_acc
            iterations_without_improvement = 0
        else:
            iterations_without_improvement += 1
        
        if val_f1 >= min_val_f1 and val_acc >= min_val_accuracy:
            break
        
        if iterations_without_improvement >= max_iterations_without_improvement:
            break
    
    clf = best_clf
    ytr_pred = clf.predict(Xtr)
    yva_pred = clf.predict(Xva)
    
    train_acc = accuracy_score(ytr, ytr_pred)
    train_f1 = f1_score(ytr, ytr_pred, zero_division=0.0)
    train_precision = precision_score(ytr, ytr_pred, zero_division=0.0)
    train_recall = recall_score(ytr, ytr_pred, zero_division=0.0)
    
    val_acc = accuracy_score(yva, yva_pred)
    val_f1 = f1_score(yva, yva_pred, zero_division=0.0)
    val_precision = precision_score(yva, yva_pred, zero_division=0.0)
    val_recall = recall_score(yva, yva_pred, zero_division=0.0)
    
    meets_requirements = (val_f1 >= min_val_f1 and val_acc >= min_val_accuracy)
    
    if verbose:
        print(f"  Train: Acc={train_acc:.3f}, F1={train_f1:.3f}, Prec={train_precision:.3f}, Rec={train_recall:.3f}")
        print(f"  Valid: Acc={val_acc:.3f}, F1={val_f1:.3f}, Prec={val_precision:.3f}, Rec={val_recall:.3f}")
        if not meets_requirements:
            print(f"  WARNING: Validation metrics below minimum (F1>={min_val_f1}, Acc>={min_val_accuracy})")
    
    metrics = {
        'train_accuracy': train_acc,
        'train_f1': train_f1,
        'train_precision': train_precision,
        'train_recall': train_recall,
        'val_accuracy': val_acc,
        'val_f1': val_f1,
        'val_precision': val_precision,
        'val_recall': val_recall,
        'meets_requirements': meets_requirements,
        'activation': activation,
        'hidden_layer_sizes': hidden_layer_sizes,
        'n_layers': len(hidden_layer_sizes),
        'n_neurons': sum(hidden_layer_sizes)
    }
    
    cal = None
    if use_calibration:
        try:
            cal = CalibratedClassifierCV(
                clf, method="isotonic", cv=5
            ).fit(Xva, yva)
        except Exception as e:
            if verbose:
                print(f"  Warning: Calibration failed: {e}")
            cal = None
    
    return clf, cal, metrics


def train_mlps_for_all_constraints(datasets, activation='relu', hidden_layer_sizes=(100, 50),
                                   **train_kwargs):
    """
    Train MLPs for all constraints in the datasets.
    
    Parameters:
    -----------
    datasets : dict
        Dictionary mapping constraint names to datasets.
        Each dataset is a list of dicts with keys 'x' and 'y'.
    activation : str
        Activation function: 'relu' or 'logistic' (sigmoid)
    hidden_layer_sizes : tuple
        Number of neurons in each hidden layer
    **train_kwargs : dict
        Additional arguments passed to train_mlp_for_constraint
        
    Returns:
    --------
    mlps : dict
        Dictionary mapping constraint names to (clf, cal) tuples
    metrics : dict
        Dictionary mapping constraint names to training metrics
    """
    mlps = {}
    all_metrics = {}
    
    verbose = train_kwargs.get('verbose', False)
    
    if verbose:
        activation_name = 'ReLU' if activation == 'relu' else 'Sigmoid'
        print(f"Training MLPs with {activation_name} activation...")
    
    for constraint_name, dataset in datasets.items():
        if dataset is None or not dataset:
            continue
            
        # Extract X and y
        X = np.array([sample['x'] for sample in dataset])
        y = np.array([sample['y'] for sample in dataset])
        
        # Check if we have both classes
        if len(np.unique(y)) < 2:
            if verbose:
                print(f"Warning: Constraint {constraint_name} has only one class. Skipping.")
            continue
        
        # Train MLP
        clf, cal, metrics = train_mlp_for_constraint(
            X, y, 
            activation=activation,
            hidden_layer_sizes=hidden_layer_sizes,
            **train_kwargs
        )
        
        mlps[constraint_name] = (clf, cal)
        all_metrics[constraint_name] = metrics
        
        # Print summary
        if verbose:
            activation_name = 'ReLU' if activation == 'relu' else 'Sigmoid'
            print(f"Trained MLP ({activation_name}) for {constraint_name}:")
            print(f"  layers={hidden_layer_sizes}, neurons={metrics['n_neurons']}")
            print(f"  train: Acc={metrics['train_accuracy']:.3f}, F1={metrics['train_f1']:.3f}")
            print(f"  valid: Acc={metrics['val_accuracy']:.3f}, F1={metrics['val_f1']:.3f}")
            if not metrics['meets_requirements']:
                print(f"  ⚠ WARNING: Validation metrics below minimum requirements!")
    
    return mlps, all_metrics

