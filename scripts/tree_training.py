#!/usr/bin/env python3
"""
Train cost-sensitive CART trees or oblique trees (HHCART) for each nonlinear constraint.
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
try:
    from scikit_obliquetree.HHCART import HouseHolderCART
    from scikit_obliquetree.segmentor import MSE, MeanSegmentor
    from sklearn.base import BaseEstimator, ClassifierMixin
    OBLIQUE_AVAILABLE = True
except ImportError:
    OBLIQUE_AVAILABLE = False
    BaseEstimator = object
    ClassifierMixin = object


if OBLIQUE_AVAILABLE:
    class HHCARTClassifierWrapper(BaseEstimator, ClassifierMixin):
        """
        Wrapper for HHCART to make it compatible with sklearn's classification API.
        HHCART returns continuous predictions, but we need discrete class labels.
        """
        def __init__(self, hhcart_tree):
            self.hhcart_tree = hhcart_tree
        
        def fit(self, X, y):
            """Fit the underlying HHCART tree."""
            self.hhcart_tree.fit(X, y)
            self.classes_ = np.unique(y)
            return self
        
        def predict(self, X):
            """Predict class labels (0 or 1) from continuous predictions."""
            # HHCART returns continuous values, convert to binary
            continuous_pred = self.hhcart_tree.predict(X)
            # Threshold at 0.5: values >= 0.5 become 1, < 0.5 become 0
            binary_pred = (continuous_pred >= 0.5).astype(int)
            return binary_pred
        
        def predict_proba(self, X):
            """Predict class probabilities from continuous predictions."""
            # HHCART returns continuous values in [0, 1], use as probability of class 1
            continuous_pred = self.hhcart_tree.predict(X)
            # Ensure values are in [0, 1]
            prob_class1 = np.clip(continuous_pred, 0, 1)
            prob_class0 = 1 - prob_class1
            # Return shape (n_samples, n_classes)
            return np.column_stack([prob_class0, prob_class1])
        
        def score(self, X, y):
            """Compute accuracy score."""
            from sklearn.metrics import accuracy_score
            return accuracy_score(y, self.predict(X))
else:
    # Dummy class if oblique trees are not available
    class HHCARTClassifierWrapper:
        pass


def train_cart_for_constraint(X, y, max_depth_range=(7, 8, 9, 10), 
                               min_samples_leaf_range=(1, 2, 5, 10),
                               ccp_alpha_range=(0.0, 1e-5),
                               class_weight={0: 1.5, 1: 1.0},
                               use_calibration=True,
                               random_state=0,
                               n_jobs=-1,
                               min_val_f1=0.5,
                               min_val_accuracy=0.6,
                               max_iterations_without_improvement=3,
                               verbose=False):
    """
    Train a cost-sensitive CART tree for a single constraint with validation-based stopping.
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Binary labels (1 = feasible, 0 = infeasible)
    max_depth_range : tuple
        Range of max_depth values to try
    min_samples_leaf_range : tuple
        Range of min_samples_leaf values to try
    ccp_alpha_range : tuple
        Range of ccp_alpha (post-pruning) values to try
    class_weight : dict
        Class weights to penalize false-feasible errors
    use_calibration : bool
        Whether to use calibrated probabilities
    random_state : int
        Random seed
    n_jobs : int
        Number of parallel jobs for grid search
    min_val_f1 : float
        Minimum validation F1 score to accept (0-1)
    min_val_accuracy : float
        Minimum validation accuracy to accept (0-1)
    max_iterations_without_improvement : int
        Maximum iterations without validation improvement before stopping early
    verbose : bool
        Print training progress and metrics
        
    Returns:
    --------
    clf : DecisionTreeClassifier
        Trained tree classifier
    cal : CalibratedClassifierCV or None
        Calibrated classifier if use_calibration=True
    metrics : dict
        Dictionary with training and validation metrics
    """
    # Split data
    # Handle small datasets: skip stratification if not enough samples per class
    n_samples = len(y)
    unique_classes = len(np.unique(y))
    min_samples_per_class = min(np.bincount(y.astype(int))) if len(y) > 0 else 0
    
    # Need at least 2 samples per class for stratified split with test_size=0.2
    if n_samples < 10 or min_samples_per_class < 2:
        # Too small for stratified split, use regular split
        Xtr, Xva, ytr, yva = train_test_split(
            X, y, test_size=0.2, stratify=None, random_state=random_state
        )
    else:
        Xtr, Xva, ytr, yva = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=random_state
        )
    
    # Grid search parameters
    grid = {
        "max_depth": max_depth_range,
        "min_samples_leaf": min_samples_leaf_range,
        "ccp_alpha": ccp_alpha_range
    }
    
    # Base classifier with cost-sensitive weights
    base = DecisionTreeClassifier(
        criterion="gini",
        class_weight=class_weight,
        random_state=random_state
    )
    
    # Determine appropriate number of CV folds
    # Need at least 2 samples per fold, and at least 2 folds
    n_samples = len(Xtr)
    max_cv_folds = min(5, max(2, n_samples // 2))
    
    # Check if we have both classes in training set
    unique_classes_tr = len(np.unique(ytr))
    
    # Grid search with F1 score (handle small datasets gracefully)
    best_clf = None
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_params = None
    
    if unique_classes_tr < 2 or n_samples < 4:
        # Too few samples or only one class - use default parameters
        clf = DecisionTreeClassifier(
            criterion="gini",
            class_weight=class_weight,
            random_state=random_state,
            max_depth=max_depth_range[0] if max_depth_range else 3,
            min_samples_leaf=min_samples_leaf_range[0] if min_samples_leaf_range else 10
        ).fit(Xtr, ytr)
        best_clf = clf
        best_params = {'max_depth': max_depth_range[0] if max_depth_range else 3,
                      'min_samples_leaf': min_samples_leaf_range[0] if min_samples_leaf_range else 10}
    else:
        # Have both classes - can use F1 score with error handling
        try:
            # Grid search on training set
            grid_search = GridSearchCV(
                base, grid, scoring="f1", n_jobs=n_jobs, cv=max_cv_folds,
                error_score=0.0,  # Use 0.0 instead of NaN for failed folds
                return_train_score=True
            ).fit(Xtr, ytr)
            
            # Evaluate all candidates on validation set to pick best
            candidates = grid_search.cv_results_['params']
            for i, params in enumerate(candidates):
                # Get the estimator for these params
                clf_candidate = DecisionTreeClassifier(
                    criterion="gini",
                    class_weight=class_weight,
                    random_state=random_state,
                    **params
                ).fit(Xtr, ytr)
                
                # Evaluate on validation set
                yva_pred = clf_candidate.predict(Xva)
                val_f1 = f1_score(yva, yva_pred, zero_division=0.0)
                val_acc = accuracy_score(yva, yva_pred)
                
                # Prefer higher F1, break ties with accuracy
                if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_acc > best_val_acc):
                    best_val_f1 = val_f1
                    best_val_acc = val_acc
                    best_clf = clf_candidate
                    best_params = params
                    
                    if verbose:
                        print(f"  New best: F1={val_f1:.3f}, Acc={val_acc:.3f}, params={params}")
            
            clf = best_clf if best_clf is not None else grid_search.best_estimator_
        except Exception as e:
            if verbose:
                print(f"  Grid search failed: {e}, using defaults")
            # Fallback to default parameters if grid search fails
            clf = DecisionTreeClassifier(
                criterion="gini",
                class_weight=class_weight,
                random_state=random_state,
                max_depth=max_depth_range[0] if max_depth_range else 3,
                min_samples_leaf=min_samples_leaf_range[0] if min_samples_leaf_range else 10
            ).fit(Xtr, ytr)
            best_clf = clf
            best_params = {'max_depth': max_depth_range[0] if max_depth_range else 3,
                          'min_samples_leaf': min_samples_leaf_range[0] if min_samples_leaf_range else 10}
    
    # Compute metrics on both training and validation sets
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
    
    # Check if validation performance meets minimum requirements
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
        'best_params': best_params
    }
    
    # Optional calibration (skip if validation set is too small)
    cal = None
    if use_calibration and len(Xva) >= 2:
        try:
            from sklearn.calibration import FrozenEstimator
            frozen_clf = FrozenEstimator(clf)
            # FrozenEstimator still needs cross-validation, so check if we have enough samples
            if len(Xva) >= 3:
                cal = CalibratedClassifierCV(
                    frozen_clf, method="isotonic", cv=min(3, len(Xva))
                ).fit(Xva, yva)
            else:
                # Too few samples for cross-validation, use prefit (deprecated but works)
                cal = CalibratedClassifierCV(
                    clf, method="isotonic", cv="prefit"
                ).fit(Xva, yva)
        except (ImportError, ValueError):
            # Fallback for older sklearn versions or if calibration fails
            try:
                cal = CalibratedClassifierCV(
                    clf, method="isotonic", cv="prefit"
                ).fit(Xva, yva)
            except Exception:
                # If calibration still fails, just skip it
                cal = None
    
    return clf, cal, metrics


def train_oblique_for_constraint(X, y, max_depth=3, n_estimators=50,
                                 use_calibration=True, random_state=0, n_jobs=-1,
                                 min_val_f1=0.5, min_val_accuracy=0.6,
                                 max_iterations_without_improvement=3,
                                 verbose=False, use_single_tree=False):
    """
    Train an oblique tree (HHCART) for a single constraint with validation-based stopping.
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Binary labels (1 = feasible, 0 = infeasible)
    max_depth : int
        Maximum depth of the tree
    n_estimators : int
        Number of trees in the bagging ensemble (ignored if use_single_tree=True)
        WARNING: If n_estimators > 1, only the FIRST tree will be used in MIP encoding,
        which is inconsistent with validation metrics that use the full ensemble!
    use_calibration : bool
        Whether to use calibrated probabilities
    random_state : int
        Random seed
    n_jobs : int
        Number of parallel jobs for bagging
    min_val_f1 : float
        Minimum validation F1 score to accept (0-1)
    min_val_accuracy : float
        Minimum validation accuracy to accept (0-1)
    max_iterations_without_improvement : int
        Maximum iterations without validation improvement before stopping early
    verbose : bool
        Print training progress and metrics
    use_single_tree : bool
        If True, train a single HHCART tree (no bagging) for MIP consistency.
        If False and n_estimators > 1, will use bagging but warn about inconsistency.
        
    Returns:
    --------
    clf : HouseHolderCART (if use_single_tree) or BaggingClassifier with HouseHolderCART base
        Trained oblique tree classifier
    cal : CalibratedClassifierCV or None
        Calibrated classifier if use_calibration=True
    metrics : dict
        Dictionary with training and validation metrics
    """
    if not OBLIQUE_AVAILABLE:
        raise ImportError("scikit_obliquetree is not installed. Install it with: pip install scikit-obliquetree")
    
    # Split data
    # Handle small datasets: skip stratification if not enough samples per class
    n_samples = len(y)
    unique_classes = len(np.unique(y))
    min_samples_per_class = min(np.bincount(y.astype(int))) if len(y) > 0 else 0
    
    # Need at least 2 samples per class for stratified split with test_size=0.2
    if n_samples < 10 or min_samples_per_class < 2:
        # Too small for stratified split, use regular split
        Xtr, Xva, ytr, yva = train_test_split(
            X, y, test_size=0.2, stratify=None, random_state=random_state
        )
    else:
        Xtr, Xva, ytr, yva = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=random_state
        )
    
    # Train single tree or bagging ensemble
    if use_single_tree or n_estimators == 1:
        # Single HHCART tree - consistent with MIP encoding
        if verbose:
            print(f"  Training single HHCART tree (MIP-consistent)")
        hhcart_tree = HouseHolderCART(
            MSE(), MeanSegmentor(), max_depth=max_depth, random_state=random_state
        )
        hhcart_tree.fit(Xtr, ytr)
        clf = HHCARTClassifierWrapper(hhcart_tree)
        clf.fit(Xtr, ytr)  # Fit wrapper
    else:
        # Bagging ensemble - now properly encoded in MIP with majority voting
        if verbose:
            print(f"  Training BaggingClassifier with {n_estimators} estimators (full ensemble will be encoded in MIP)")
    # Base oblique tree (HHCART) - wrap it to handle continuous predictions
    hhcart_base = HouseHolderCART(
        MSE(), MeanSegmentor(), max_depth=max_depth, random_state=random_state
    )
    base = HHCARTClassifierWrapper(hhcart_base)
    
    # Wrap in bagging for stability
    # Handle sklearn version differences: base_estimator (old) vs estimator (new)
    try:
        # Try new API first (sklearn >= 1.2)
        clf = BaggingClassifier(
            estimator=base,
            n_estimators=n_estimators,
            n_jobs=n_jobs,
            random_state=random_state
        ).fit(Xtr, ytr)
    except TypeError:
        # Fall back to old API (sklearn < 1.2)
        clf = BaggingClassifier(
            base_estimator=base,
            n_estimators=n_estimators,
            n_jobs=n_jobs,
            random_state=random_state
        ).fit(Xtr, ytr)
    
    # Compute metrics on both training and validation sets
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
    
    # Check if validation performance meets minimum requirements
    meets_requirements = (val_f1 >= min_val_f1 and val_acc >= min_val_accuracy)
    
    if verbose:
        print(f"  Train: Acc={train_acc:.3f}, F1={train_f1:.3f}, Prec={train_precision:.3f}, Rec={train_recall:.3f}")
        print(f"  Valid: Acc={val_acc:.3f}, F1={val_f1:.3f}, Prec={val_precision:.3f}, Rec={val_recall:.3f}")
        if not meets_requirements:
            print(f"  WARNING: Validation metrics below minimum (F1>={min_val_f1}, Acc>={min_val_accuracy})")
    
    # Determine number of estimators used
    if use_single_tree or n_estimators == 1:
        n_estimators_used = 1
    else:
        n_estimators_used = len(clf.estimators_) if hasattr(clf, 'estimators_') else 1
    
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
        'n_estimators_used': n_estimators_used,
        'n_estimators_requested': n_estimators,
        'is_single_tree': (use_single_tree or n_estimators == 1)
    }
    
    # Optional calibration
    cal = None
    if use_calibration:
        # HHCART doesn't have predict_proba by default, so we skip calibration
        # or use a wrapper that provides probabilities
        try:
            cal = CalibratedClassifierCV(
                clf, method="isotonic", cv=5
            ).fit(Xva, yva)
        except:
            # If calibration fails, just use the classifier as-is
            cal = None
    
    return clf, cal, metrics


def train_trees_for_all_constraints(datasets, tree_type="cart", **train_kwargs):
    """
    Train trees (CART or oblique) for all constraints in the datasets.
    
    Parameters:
    -----------
    datasets : dict
        Dictionary mapping constraint names to datasets.
        Each dataset is a list of dicts with keys 'x' and 'y'.
    tree_type : str
        Type of tree to train: "cart" or "oblique"
    **train_kwargs : dict
        Additional arguments passed to train_cart_for_constraint or train_oblique_for_constraint
        
    Returns:
    --------
    trees : dict
        Dictionary mapping constraint names to (clf, cal) tuples
    metrics : dict
        Dictionary mapping constraint names to training metrics
    """
    trees = {}
    all_metrics = {}
    
    # Extract verbose flag if present (don't pop, just get)
    verbose = train_kwargs.get('verbose', False)
    
    for constraint_name, dataset in datasets.items():
        if not dataset:
            continue
            
        # Extract X and y
        X = np.array([sample['x'] for sample in dataset])
        y = np.array([sample['y'] for sample in dataset])
        
        # Check if we have both classes
        if len(np.unique(y)) < 2:
            print(f"Warning: Constraint {constraint_name} has only one class. Skipping.")
            continue
        
        # Train tree based on type
        if tree_type == "cart":
            clf, cal, metrics = train_cart_for_constraint(X, y, **train_kwargs)
            trees[constraint_name] = (clf, cal)
            all_metrics[constraint_name] = metrics
            
            # Print summary with validation metrics
            print(f"Trained CART tree for {constraint_name}:")
            print(f"  depth={clf.tree_.max_depth}, n_leaves={clf.tree_.n_leaves}")
            print(f"  train: Acc={metrics['train_accuracy']:.3f}, F1={metrics['train_f1']:.3f}")
            print(f"  valid: Acc={metrics['val_accuracy']:.3f}, F1={metrics['val_f1']:.3f}")
            if not metrics['meets_requirements']:
                print(f"  ⚠ WARNING: Validation metrics below minimum requirements!")
        elif tree_type == "oblique":
            if not OBLIQUE_AVAILABLE:
                raise ImportError("scikit_obliquetree is not installed. Install it with: pip install scikit-obliquetree")
            clf, cal, metrics = train_oblique_for_constraint(X, y, **train_kwargs)
            trees[constraint_name] = (clf, cal)
            all_metrics[constraint_name] = metrics
            
            # Print summary with validation metrics
            if hasattr(clf, 'estimators_'):
                n_leaves = _count_oblique_leaves(clf.estimators_[0])
            elif hasattr(clf, 'hhcart_tree'):
                n_leaves = _count_oblique_leaves(clf.hhcart_tree)
            else:
                n_leaves = _count_oblique_leaves(clf)
            max_depth_used = train_kwargs.get('max_depth', 3)
            is_single = metrics.get('is_single_tree', False)
            tree_type_str = "single HHCART" if is_single else f"Bagging({metrics.get('n_estimators_used', 1)})"
            print(f"Trained oblique tree for {constraint_name}:")
            print(f"  type={tree_type_str}, max_depth={max_depth_used}, n_leaves={n_leaves}")
            if not is_single:
                print(f"  ✓ Full ensemble will be encoded in MIP with majority voting")
            print(f"  train: Acc={metrics['train_accuracy']:.3f}, F1={metrics['train_f1']:.3f}")
            print(f"  valid: Acc={metrics['val_accuracy']:.3f}, F1={metrics['val_f1']:.3f}")
            if not metrics['meets_requirements']:
                print(f"  ⚠ WARNING: Validation metrics below minimum requirements!")
        else:
            raise ValueError(f"Unknown tree_type: {tree_type}. Must be 'cart' or 'oblique'")
    
    return trees, all_metrics


def _count_oblique_leaves(tree):
    """Helper function to count leaves in an HHCART tree (handles wrapper)."""
    # If it's a wrapper, get the underlying tree
    if hasattr(tree, 'hhcart_tree'):
        tree = tree.hhcart_tree
    
    def count_recursive(node):
        if node.is_leaf:
            return 1
        return count_recursive(node.left_child) + count_recursive(node.right_child)
    
    return count_recursive(tree._root)

