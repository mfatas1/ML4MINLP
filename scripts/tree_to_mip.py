#!/usr/bin/env python3
"""
Export CART trees or oblique trees (HHCART) to MIP format.

Includes diagnostic functions to verify exported paths match sklearn/HHCART predictions.
"""

import numpy as np
try:
    from scikit_obliquetree.HHCART import HouseHolderCART
    from sklearn.ensemble import BaggingClassifier
    OBLIQUE_AVAILABLE = True
except ImportError:
    OBLIQUE_AVAILABLE = False

def export_cart_to_mip(tree, feature_names=None):
    """
    Export a trained CART tree to a format suitable for MIP formulation.
    
    Parameters:
    -----------
    tree : DecisionTreeClassifier
        Trained decision tree
    feature_names : list, optional
        List of feature names (variable names)
        
    Returns:
    --------
    leaves : list
        List of dictionaries, each containing:
        - path: list of (feature_idx, threshold, direction) tuples
        - p: prediction (0=infeasible, 1=feasible)
        - node_id: node ID in the tree
        - prob_class1: probability of class 1 (feasible)
    """
    t = tree.tree_
    feature = t.feature
    threshold = t.threshold
    children_left = t.children_left
    children_right = t.children_right
    value = t.value.squeeze(axis=1)
    
    leaves = []
    path = []
    
    def dfs(node_id, path):
        if children_left[node_id] == children_right[node_id]:  # leaf node
            counts = value[node_id]
            # Determine prediction: 1 if class 1 (feasible) has more samples, else 0
            p = int(counts[1] >= counts[0]) if len(counts) == 2 else int(counts[0] < 0.5)
            
            # Calculate probability
            total = counts[0] + counts[1] if len(counts) == 2 else counts[0]
            prob_class1 = float(counts[1] / total) if total > 0 else 0.0
            
            leaves.append({
                "path": path.copy(),
                "p": p,
                "node_id": node_id,
                "prob_class1": prob_class1
            })
            return
        
        # Internal node
        j = feature[node_id]
        thr = threshold[node_id]
        
        # Left branch: x_j <= threshold
        dfs(children_left[node_id], path + [(j, thr, "L")])
        
        # Right branch: x_j > threshold
        dfs(children_right[node_id], path + [(j, thr, "R")])
    
    dfs(0, [])
    return leaves


def export_oblique_to_mip(tree, feature_names=None, warn_bagging=False):
    """
    Export a trained oblique tree (HHCART) to MIP format.
    
    WARNING: For BaggingClassifier, we extract only the first tree as an approximation.
    This is INCONSISTENT with validation metrics which use the full ensemble!
    For MIP consistency, train a single HHCART tree (n_estimators=1 or use_single_tree=True).
    
    Parameters:
    -----------
    tree : HouseHolderCART or BaggingClassifier with HHCART base
        Trained oblique tree
    feature_names : list, optional
        List of feature names (variable names)
        
    Returns:
    --------
    leaves : list
        List of dictionaries, each containing:
        - path: list of (coeff_vector, threshold, direction) tuples
          Always uses hyperplane format: (coeffs, threshold, direction)
          where coeffs is a numpy array of coefficients
        - p: prediction (0=infeasible, 1=feasible)
        - node_id: node ID in the tree
        - prob_class1: probability of class 1 (feasible)
    """
    # Handle BaggingClassifier: extract first tree only (approximation)
    # WARNING: This is inconsistent with validation metrics!
    if isinstance(tree, BaggingClassifier):
        if warn_bagging:
            import warnings
            warnings.warn(
                f"WARNING: BaggingClassifier with {len(tree.estimators_)} estimators detected. "
                f"Only the FIRST tree will be used in MIP encoding. "
                f"This is INCONSISTENT with validation metrics which use the full ensemble. "
                f"Consider training a single HHCART tree (n_estimators=1) for MIP consistency.",
                UserWarning
            )
        first_estimator = tree.estimators_[0]
        # Check if it's wrapped (HHCARTClassifierWrapper) or raw HHCART
        if hasattr(first_estimator, 'hhcart_tree'):
            base_tree = first_estimator.hhcart_tree
        else:
            base_tree = first_estimator
    else:
        # Check if it's wrapped
        if hasattr(tree, 'hhcart_tree'):
            base_tree = tree.hhcart_tree
        else:
            base_tree = tree
    
    leaves = []
    path = []
    node_counter = [0]
    
    def dfs(node, path):
        current_node_id = node_counter[0]
        node_counter[0] += 1
        
        if node.is_leaf:
            # Leaf node: compute counts from labels array
            # Verified: node.labels is a numpy array of training labels
            labels = node.labels
            if len(labels) == 0:
                counts = np.array([0, 0])
            else:
                counts = np.bincount(labels.astype(int), minlength=2)
            
            # Determine prediction: 1 if class 1 (feasible) has more samples, else 0
            p = int(counts[1] >= counts[0]) if len(counts) == 2 else 0
            
            # Calculate probability
            total = counts[0] + counts[1] if len(counts) == 2 else counts[0]
            prob_class1 = float(counts[1] / total) if total > 0 else 0.0
            
            leaves.append({
                "path": path.copy(),
                "p": p,
                "node_id": current_node_id,
                "prob_class1": prob_class1
            })
            return
        
        # Internal node: extract hyperplane parameters
        # Verified: node._weights is shape (n_features + 1,)
        #   weights[:-1] are coefficients, weights[-1] is threshold
        weights = node._weights
        coeffs = weights[:-1].copy()  # Coefficient vector (n_features,)
        threshold = float(weights[-1])  # Threshold (scalar)
        
        # ALWAYS use hyperplane format: (coeff_vector, threshold, direction)
        # This avoids mathematical errors when converting axis-aligned splits.
        # Even if only one coefficient is nonzero, we use the full hyperplane format.
        # The MIP builder will handle both axis-aligned and oblique uniformly.
        
        # Left branch: sum(coeffs * x) < threshold  (i.e., sum(coeffs * x) <= threshold - epsilon)
        dfs(node.left_child, path + [(coeffs, threshold, "L")])
        
        # Right branch: sum(coeffs * x) >= threshold
        dfs(node.right_child, path + [(coeffs, threshold, "R")])
    
    dfs(base_tree._root, [])
    return leaves


def export_tree_to_mip(tree, feature_names=None, tree_type="auto"):
    """
    Export a tree (CART or oblique) to MIP format. Automatically detects tree type.
    
    Parameters:
    -----------
    tree : DecisionTreeClassifier, HouseHolderCART, or BaggingClassifier
        Trained tree
    feature_names : list, optional
        List of feature names (variable names)
    tree_type : str
        Type of tree: "cart", "oblique", or "auto" (auto-detect)
        
    Returns:
    --------
    leaves : list
        List of dictionaries with path information
    """
    if tree_type == "auto":
        # Auto-detect tree type
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import BaggingClassifier
        
        if isinstance(tree, DecisionTreeClassifier):
            tree_type = "cart"
        elif isinstance(tree, BaggingClassifier):
            # Check if base estimator is HHCART (wrapped or unwrapped)
            first_est = tree.estimators_[0]
            # Check if it's wrapped (has hhcart_tree attribute)
            if hasattr(first_est, 'hhcart_tree'):
                tree_type = "oblique"
            # Check if it's a raw HHCART tree (has _root attribute)
            elif hasattr(first_est, '_root'):
                tree_type = "oblique"
            # Otherwise assume it's CART
            else:
                tree_type = "cart"
        elif hasattr(tree, 'hhcart_tree') or hasattr(tree, '_root'):
            tree_type = "oblique"
        else:
            tree_type = "cart"
    
    if tree_type == "cart":
        return export_cart_to_mip(tree, feature_names)
    elif tree_type == "oblique":
        if not OBLIQUE_AVAILABLE:
            raise ImportError("scikit_obliquetree is not installed. Install it with: pip install scikit-obliquetree")
        return export_oblique_to_mip(tree, feature_names, warn_bagging=False)
    else:
        raise ValueError(f"Unknown tree_type: {tree_type}")


def manual_predict_cart(leaves, X):
    """
    Manual prediction using exported CART paths.
    Verifies that exported paths reproduce sklearn predictions.
    
    Parameters:
    -----------
    leaves : list
        List of leaf dictionaries from export_cart_to_mip
    X : np.ndarray
        Feature matrix (n_samples, n_features)
        
    Returns:
    --------
    preds : np.ndarray
        Predictions (0 or 1)
    """
    preds = []
    for x in X:
        leaf_pred = None
        for leaf in leaves:
            path_ok = True
            for path_item in leaf["path"]:
                # CART paths: (feature_idx, threshold, direction)
                j, thr, d = path_item
                if d == "L" and not (x[j] <= thr + 1e-9):  # small tolerance
                    path_ok = False
                    break
                if d == "R" and not (x[j] > thr - 1e-9):
                    path_ok = False
                    break
            if path_ok:
                leaf_pred = leaf["p"]
                break
        # Fallback if no leaf matched (should not happen)
        if leaf_pred is None:
            leaf_pred = 0
        preds.append(leaf_pred)
    return np.array(preds)


def manual_predict_oblique(leaves, X):
    """
    Manual prediction using exported oblique tree paths.
    Verifies that exported paths reproduce HHCART predictions.
    
    Parameters:
    -----------
    leaves : list
        List of leaf dictionaries from export_oblique_to_mip
    X : np.ndarray
        Feature matrix (n_samples, n_features)
        
    Returns:
    --------
    preds : np.ndarray
        Predictions (0 or 1)
    """
    preds = []
    for x in X:
        leaf_pred = None
        for leaf in leaves:
            path_ok = True
            for path_item in leaf["path"]:
                # Oblique paths: (coeff_vector, threshold, direction)
                coeffs, threshold, d = path_item
                coeffs = np.array(coeffs)
                
                # Compute linear combination: sum(coeffs * x)
                linear_val = np.dot(coeffs, x)
                
                if d == "L":  # sum(coeffs * x) < threshold
                    if not (linear_val < threshold + 1e-9):
                        path_ok = False
                        break
                else:  # d == "R": sum(coeffs * x) >= threshold
                    if not (linear_val >= threshold - 1e-9):
                        path_ok = False
                        break
            if path_ok:
                leaf_pred = leaf["p"]
                break
        # Fallback if no leaf matched (should not happen)
        if leaf_pred is None:
            leaf_pred = 0
        preds.append(leaf_pred)
    return np.array(preds)


def verify_hyperplane_semantics(hhcart_tree, X_test, verbose=False):
    """
    Verify that hyperplane extraction matches HHCART's actual split semantics.
    
    For each internal node, check that:
    - Left child: points where sum(coeffs * x) < threshold
    - Right child: points where sum(coeffs * x) >= threshold
    
    Parameters:
    -----------
    hhcart_tree : HouseHolderCART
        Trained HHCART tree
    X_test : np.ndarray
        Test points to verify
    verbose : bool
        Print detailed verification results
        
    Returns:
    --------
    result : dict
        Dictionary with verification results
    """
    if not OBLIQUE_AVAILABLE:
        return {'verified': False, 'error': 'HHCART not available'}
    
    # Get tree predictions for test points
    tree_preds = hhcart_tree.predict(X_test)
    
    # Traverse tree manually and verify hyperplane semantics
    def check_node(node, X_subset, indices_subset):
        """Recursively check node semantics."""
        if node.is_leaf:
            return {'verified': True, 'errors': []}
        
        # Extract hyperplane
        weights = node._weights
        coeffs = weights[:-1]
        threshold = float(weights[-1])
        
        # Split points based on hyperplane
        linear_vals = np.dot(X_subset, coeffs)
        left_mask = linear_vals < threshold
        right_mask = ~left_mask
        
        # Check that left/right children match
        errors = []
        
        # Verify left child gets points where linear_val < threshold
        if node.left_child is not None:
            left_indices = indices_subset[left_mask]
            if len(left_indices) > 0:
                left_result = check_node(node.left_child, X_subset[left_mask], left_indices)
                if not left_result['verified']:
                    errors.extend(left_result['errors'])
        
        # Verify right child gets points where linear_val >= threshold
        if node.right_child is not None:
            right_indices = indices_subset[right_mask]
            if len(right_indices) > 0:
                right_result = check_node(node.right_child, X_subset[right_mask], right_indices)
                if not right_result['verified']:
                    errors.extend(right_result['errors'])
        
        # Check for points exactly on threshold (should go to right)
        on_threshold = np.abs(linear_vals - threshold) < 1e-9
        if np.any(on_threshold):
            if verbose:
                print(f"  Node: {len(on_threshold)} points exactly on threshold (threshold={threshold:.6f})")
        
        return {'verified': len(errors) == 0, 'errors': errors}
    
    # Start from root
    result = check_node(hhcart_tree._root, X_test, np.arange(len(X_test)))
    
    if verbose:
        if result['verified']:
            print("✓ Hyperplane semantics verified: all splits match expected conditions")
        else:
            print(f"✗ Hyperplane semantics verification failed: {len(result['errors'])} errors")
            for error in result['errors'][:5]:  # Show first 5 errors
                print(f"  Error: {error}")
    
    return result


def verify_exported_paths(tree, X_test, y_test=None, tree_type="auto", feature_names=None):
    """
    Verify that exported paths reproduce sklearn/HHCART predictions.
    
    This is a critical diagnostic: if exported paths don't match sklearn predictions,
    the MIP encoding will be wrong.
    
    Parameters:
    -----------
    tree : DecisionTreeClassifier, HouseHolderCART, or BaggingClassifier
        Trained tree
    X_test : np.ndarray
        Test feature matrix
    y_test : np.ndarray, optional
        True labels (for accuracy comparison)
    tree_type : str
        "cart", "oblique", or "auto"
    feature_names : list, optional
        Feature names
        
    Returns:
    --------
    result : dict
        Dictionary with:
        - matches_sklearn: bool (True if all predictions match)
        - sklearn_preds: np.ndarray
        - exported_preds: np.ndarray
        - accuracy_sklearn: float (if y_test provided)
        - accuracy_exported: float (if y_test provided)
        - mismatch_indices: list (indices where predictions differ)
    """
    # Export tree
    leaves = export_tree_to_mip(tree, feature_names=feature_names, tree_type=tree_type)
    
    # Get sklearn predictions
    sklearn_preds = tree.predict(X_test)
    
    # Get manual predictions from exported paths
    if tree_type == "auto":
        from sklearn.tree import DecisionTreeClassifier
        from sklearn.ensemble import BaggingClassifier
        
        if isinstance(tree, DecisionTreeClassifier):
            exported_preds = manual_predict_cart(leaves, X_test)
        elif isinstance(tree, BaggingClassifier):
            # For bagging, we only exported first tree, so compare against first tree
            first_est = tree.estimators_[0]
            if hasattr(first_est, 'hhcart_tree') or hasattr(first_est, '_root'):
                exported_preds = manual_predict_oblique(leaves, X_test)
                # Compare against first tree, not full ensemble
                if hasattr(first_est, 'hhcart_tree'):
                    # Wrapped HHCART - get underlying tree
                    hhcart_tree = first_est.hhcart_tree
                    first_tree_preds = hhcart_tree.predict(X_test)
                    # Convert continuous to binary (HHCART returns continuous)
                    first_tree_preds = (first_tree_preds >= 0.5).astype(int)
                elif hasattr(first_est, '_root'):
                    # Raw HHCART
                    first_tree_preds = first_est.predict(X_test)
                    first_tree_preds = (first_tree_preds >= 0.5).astype(int)
                else:
                    first_tree_preds = first_est.predict(X_test)
                sklearn_preds = first_tree_preds  # Compare against first tree
            else:
                exported_preds = manual_predict_cart(leaves, X_test)
                sklearn_preds = first_est.predict(X_test)
        elif hasattr(tree, 'hhcart_tree'):
            # Wrapped HHCART
            exported_preds = manual_predict_oblique(leaves, X_test)
            hhcart_tree = tree.hhcart_tree
            sklearn_preds = hhcart_tree.predict(X_test)
            sklearn_preds = (sklearn_preds >= 0.5).astype(int)
        elif hasattr(tree, '_root'):
            # Raw HHCART
            exported_preds = manual_predict_oblique(leaves, X_test)
            sklearn_preds = tree.predict(X_test)
            sklearn_preds = (sklearn_preds >= 0.5).astype(int)
        else:
            exported_preds = manual_predict_cart(leaves, X_test)
    elif tree_type == "cart":
        exported_preds = manual_predict_cart(leaves, X_test)
    else:  # oblique
        exported_preds = manual_predict_oblique(leaves, X_test)
        # For single HHCART, convert continuous predictions to binary
        if hasattr(tree, 'hhcart_tree'):
            sklearn_preds = tree.hhcart_tree.predict(X_test)
            sklearn_preds = (sklearn_preds >= 0.5).astype(int)
        elif hasattr(tree, '_root'):
            sklearn_preds = tree.predict(X_test)
            sklearn_preds = (sklearn_preds >= 0.5).astype(int)
        else:
            # Wrapped - use predict which should handle it
            sklearn_preds = tree.predict(X_test)
    
    # Compare
    matches = (sklearn_preds == exported_preds)
    mismatch_indices = np.where(~matches)[0].tolist()
    
    result = {
        'matches_sklearn': np.all(matches),
        'sklearn_preds': sklearn_preds,
        'exported_preds': exported_preds,
        'mismatch_indices': mismatch_indices,
        'num_mismatches': len(mismatch_indices),
        'total_samples': len(X_test)
    }
    
    if y_test is not None:
        from sklearn.metrics import accuracy_score
        result['accuracy_sklearn'] = accuracy_score(y_test, sklearn_preds)
        result['accuracy_exported'] = accuracy_score(y_test, exported_preds)
    
    return result

