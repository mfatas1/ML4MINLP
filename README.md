# ML4MINLP: Machine Learning for Mixed-Integer Nonlinear Programming

A Python package that uses machine learning (decision trees and neural networks) to approximate MINLP problems by training on constraint feasibility and embedding the learned models into MIP formulations.

## Overview

This package implements a machine learning approach to solve Mixed-Integer Nonlinear Programming (MINLP) problems by:

1. **Sampling**: Generating samples from the feasible region of nonlinear constraints
2. **Training**: Training decision trees (CART or oblique) or neural networks (MLPs) to classify constraint feasibility
3. **MIP Encoding**: Embedding the trained models into a Mixed-Integer Programming (MIP) formulation
4. **Solving**: Solving the approximating MIP and optionally repairing the solution using NLP methods

## Installation

### Requirements

- Python 3.8+
- Pyomo
- Gurobi (or another MIP solver)
- IPOPT (for NLP repair)
- scikit-learn
- scikit-obliquetree (for oblique trees)
- pyDOE2
- numpy

### Install Dependencies

```bash
pip install pyomo scikit-learn numpy pyDOE2
pip install scikit-obliquetree  # For oblique tree support
```

For Gurobi and IPOPT, follow their respective installation instructions:
- [Gurobi](https://www.gurobi.com/academia/academic-program-and-licenses/)
- [IPOPT](https://coin-or.github.io/Ipopt/)

## Architecture and Core Components

### Project Structure

```
PRL-ML4MINLP/
├── ml4minlp/              # Main package
│   ├── __init__.py        # Package initialization and exports
│   ├── benchmark_comparison.py  # Main benchmark script
│   ├── model_utils.py           # Model parsing and utilities
│   ├── sampling.py              # Sampling interface
│   ├── sampling_methods.py      # Sampling implementations
│   ├── feasibility.py           # Feasibility checking utilities
│   ├── tree_training.py         # Tree training (CART and oblique)
│   ├── tree_to_mip.py           # Tree to MIP conversion
│   ├── mlp_training.py          # Neural network training
│   ├── mlp_to_mip.py            # Neural network to MIP conversion
│   ├── mip_builder.py           # MIP building and solving
│   ├── pgd_repair.py            # PGD repair method
│   ├── nlp_repair.py            # NLP repair method
│   ├── results_output.py        # Results saving and summary
│   └── cart_mip_solver.py       # Alternative solver interface
├── docs/
│   ├── models/            # Example Pyomo models
│   ├── literature/         # Research papers
│   └── BENCHMARK_EXPLANATION.md
├── results/               # Output directory (created automatically)
└── README.md
```

## Detailed Component Documentation

### 1. Model Utilities (`model_utils.py`)

**Purpose**: Parse Pyomo models and extract constraint information.

**Key Functions**:
- `parse_pyomo_model(model_file)`: Loads a Pyomo model from a Python file
- `identify_nonlinear_constraints(model)`: Identifies constraints with nonlinear expressions (polynomial degree > 1)
- `identify_all_constraints(model)`: Identifies all constraints (linear and nonlinear)
- `var_bounds_map(model)`: Extracts variable bounds from the model
- `infer_variable_bounds(pyomo_model, ...)`: Data-driven bound inference for unbounded variables using sampling

**How it works**:
- Uses Pyomo's expression visitor to check polynomial degree of constraint bodies
- For unbounded variables, performs Latin Hypercube Sampling (LHS) on a default box and shrinks bounds based on feasible samples
- Handles binary, integer, and continuous variables appropriately

### 2. Sampling (`sampling.py` and `sampling_methods.py`)

**Purpose**: Generate training data by sampling the feasible region of nonlinear constraints.

**Key Functions**:
- `sampling(model_file, max_samples_per_constraint, sampling_method)`: Main sampling interface
- `constraint_boundary_sampling(...)`: Boundary-focused sampling
- `constraint_lhs_sampling(...)`: Latin Hypercube Sampling
- `constraint_knn_quasi_newton_sampling(...)`: KNN-based adaptive sampling
- `constraint_ensemble_adaptive_sampling(...)`: Ensemble-based adaptive sampling
- `add_binary_aware_boundary_samples(...)`: Special sampling for binary variables

**Sampling Methods**:

1. **Boundary Sampling** (`boundary`):
   - Focuses on constraint boundaries where feasibility changes
   - Uses hit-and-run sampling near boundaries
   - Good for learning decision boundaries

2. **LHS Sampling** (`lhs`):
   - Latin Hypercube Sampling for uniform coverage
   - Uses pyDOE2 for optimal LHS design
   - Good baseline for general problems

3. **KNN Quasi-Newton** (`knn`):
   - Starts with LHS base samples
   - Uses KNN to find regions of high disagreement
   - Applies quasi-Newton method to find boundary points
   - Good for complex, non-convex feasible regions

4. **Ensemble Adaptive** (`ensemble`):
   - Iteratively trains tree ensembles on current samples
   - Identifies regions of high disagreement between trees
   - Uses hit-and-run sampling in disagreement regions
   - Best for complex problems with multiple feasible regions

5. **Binary-Aware Sampling**:
   - Special handling for constraints involving binary variables
   - Samples at binary variable boundaries (0/1 transitions)
   - Important for conditional constraints (if-then logic)

**How it works**:
- For each nonlinear constraint, samples variable values within their bounds
- Evaluates constraint feasibility at each sample point
- Labels samples as feasible (1) or infeasible (0)
- Returns datasets with features (variable values) and labels (feasibility)

### 3. Feasibility Checking (`feasibility.py`)

**Purpose**: Evaluate constraint feasibility and compute residuals.

**Key Functions**:
- `set_sample_values(sample_values, round_integers)`: Set variable values in Pyomo model
- `feasibility_label(cdata, eps)`: Binary feasibility label (1=feasible, 0=infeasible)
- `constraint_signed_residual(cdata, eps)`: Signed residual (positive=feasible, negative=violated)
- `label_constraint_samples(constraint_info, samples)`: Label samples for a constraint

**How it works**:
- Sets variable values in the Pyomo model
- Evaluates constraint body expression
- Compares against constraint bounds (lower/upper) with tolerance `eps`
- Returns binary labels or signed residuals for optimization

### 4. Tree Training (`tree_training.py`)

**Purpose**: Train decision trees to classify constraint feasibility.

**Key Functions**:
- `train_cart_for_constraint(X, y, ...)`: Train CART (axis-aligned) decision tree
- `train_oblique_for_constraint(X, y, ...)`: Train oblique (hyperplane) decision tree
- `train_trees_for_all_constraints(datasets, tree_type, ...)`: Train trees for all constraints

**Tree Types**:

1. **CART Trees** (`tree_type='cart'`):
   - Axis-aligned splits (single variable at a time)
   - Uses scikit-learn's DecisionTreeClassifier
   - Simpler MIP encoding, but may require deeper trees
   - Good for problems with separable constraints

2. **Oblique Trees** (`tree_type='oblique'`):
   - Hyperplane splits (linear combinations of variables)
   - Uses scikit-obliquetree's HHCART
   - More expressive, can capture interactions
   - Requires more MIP constraints but often shallower trees
   - Good for problems with correlated variables

**Training Process**:
- Splits data into train/validation sets
- Tries multiple hyperparameters (max_depth, min_samples_leaf)
- Selects best model based on validation F1 score
- Optionally uses calibration for probability estimates
- Returns trained classifier and calibration object

**Key Parameters**:
- `max_depth_range`: Range of tree depths to try
- `min_samples_leaf_range`: Range of minimum samples per leaf
- `class_weight`: Weighting for imbalanced classes
- `use_calibration`: Whether to use calibrated probabilities

### 5. Neural Network Training (`mlp_training.py`)

**Purpose**: Train multilayer perceptrons (MLPs) to classify constraint feasibility.

**Key Functions**:
- `train_mlp_for_constraint(X, y, ...)`: Train MLP for a single constraint
- `train_mlps_for_all_constraints(datasets, ...)`: Train MLPs for all constraints

**Architecture**:
- Default: 2 hidden layers with (20, 10) neurons
- Activation: ReLU or Sigmoid (logistic)
- Optimizer: Adam with adaptive learning rate
- Regularization: L2 (alpha parameter)

**Training Process**:
- Splits data into train/validation sets (80/20)
- Trains with early stopping based on validation metrics
- Retries with different random seeds if validation doesn't meet requirements
- Validates minimum F1 score (default 0.65) and accuracy (default 0.75)
- Optionally uses calibration for probability estimates

**Key Parameters**:
- `hidden_layer_sizes`: Tuple of neurons per layer, e.g., (20, 10)
- `activation`: 'relu' or 'logistic' (sigmoid)
- `min_val_f1`: Minimum validation F1 score (default 0.65)
- `min_val_accuracy`: Minimum validation accuracy (default 0.75)
- `max_iter`: Maximum training iterations (default 500)

### 6. Tree to MIP Conversion (`tree_to_mip.py`)

**Purpose**: Convert trained decision trees into MIP constraints.

**Key Functions**:
- `export_cart_to_mip(tree, feature_names)`: Export CART tree structure
- `export_oblique_to_mip(tree, feature_names)`: Export oblique tree structure
- `export_tree_to_mip(tree, feature_names, tree_type)`: Auto-detect and export

**How it works**:

**CART Trees**:
- Each leaf represents a path from root to leaf
- Path consists of axis-aligned splits: `x_j <= threshold` or `x_j > threshold`
- Each leaf has a prediction: feasible (1) or infeasible (0)

**Oblique Trees**:
- Each leaf represents a path with hyperplane splits
- Path consists of linear combinations: `sum(coeffs * x) <= threshold` or `>= threshold`
- More expressive but requires more MIP constraints

**MIP Encoding** (done in `mip_builder.py`):
- Binary variable `z_ℓ` for each leaf `ℓ`
- Constraint: exactly one feasible leaf must be active
- Path constraints using big-M formulation:
  - If leaf `ℓ` is active (`z_ℓ = 1`), all path conditions must hold
  - If leaf `ℓ` is inactive (`z_ℓ = 0`), path conditions are relaxed via big-M

**Big-M Formulation**:
- For split `x_j <= threshold`: `x_j <= threshold + M(1 - z_ℓ)`
- For split `x_j >= threshold`: `x_j >= threshold - M(1 - z_ℓ)`
- `M` is computed from variable bounds: `M = M_factor * max(|lb|, |ub|)`

### 7. Neural Network to MIP Conversion (`mlp_to_mip.py`)

**Purpose**: Convert trained MLPs into MIP constraints.

**Key Functions**:
- `export_mlp_to_mip(mlp, var_order, var_bounds_map, ...)`: Export MLP structure
- `add_mlp_constraints_to_mip(mip_model, mlp_structure, ...)`: Add constraints to MIP

**How it works**:

**ReLU Activation**:
- Exact encoding using big-M formulation
- For each neuron: `y = ReLU(sum(weights * x) + bias)`
- Binary variable `b` indicates if input is positive
- Constraints:
  - `y >= sum(weights * x) + bias`
  - `y <= sum(weights * x) + bias + M(1 - b)`
  - `y <= M * b`
  - `y >= 0`

**Sigmoid Activation**:
- Piecewise linear approximation using SOS2 (Special Ordered Set of Type 2)
- Creates breakpoints over the sigmoid range (typically [-5, 5])
- Continuous lambda variables form convex combination of breakpoints
- Allows output to lie anywhere in the convex hull of breakpoints
- More accurate than forcing exact breakpoint values

**Output Layer**:
- Binary classification: output >= threshold (default 0.5) means feasible
- Creates binary variable `y` for final prediction
- Constraint: `y = 1` if and only if MLP output >= threshold

### 8. MIP Builder (`mip_builder.py`)

**Purpose**: Build and solve the approximating MIP model.

**Key Functions**:
- `build_approximating_mip(pyomo_model, trees_dict, mlps_dict, ...)`: Build MIP model
- `solve_approximating_mip(mip_model, solver_name, ...)`: Solve MIP model
- `_map_constraint_expr(expr, var_name_to_component, ...)`: Map Pyomo expressions to MIP variables

**How it works**:

**Variable Creation**:
- Creates MIP variables matching original model variables
- Preserves variable types: Binary, Integer, Continuous
- Handles unbounded variables with default bounds [-100, 100]

**Objective Mapping**:
- Linear/quadratic objectives: Direct mapping
- Nonlinear objectives: Creates linear surrogate using gradient at reference point
- For minimization: uses gradient as coefficients
- For maximization: negates gradient

**Tree Constraints**:
- For each constraint, adds tree-based feasibility constraints
- Supports single trees and bagging ensembles (majority voting)
- Creates binary variables for leaves and path constraints

**MLP Constraints**:
- For each constraint, adds MLP-based feasibility constraints
- Creates intermediate variables for hidden layers
- Adds ReLU or sigmoid activation constraints
- Creates output variable with threshold constraint

**Linear Constraints**:
- Copies original linear constraints to MIP
- Maps variables using `_map_constraint_expr`
- Preserves constraint bounds (equality, inequality, range)

**Solving**:
- Uses Gurobi, CBC, or other MIP solvers
- Supports time limits and solver options
- Extracts solution dictionary

### 9. Repair Methods

#### PGD Repair (`pgd_repair.py`)

**Purpose**: Repair infeasible MIP solutions using Projected Gradient Descent.

**Key Functions**:
- `pgd_repair_step(solution_dict, pyomo_model, ...)`: Single PGD repair step
- `check_feasibility(solution_dict, constraint_info_list, ...)`: Check solution feasibility
- `evaluate_penalty(pyomo_model, constraint_info_list, ...)`: Evaluate penalty function
- `compute_penalty_gradient(...)`: Compute gradient of penalty function

**How it works**:
- Penalty function: `φ(x) = f(x) + μ * sum(max(0, -g_i(x))²)`
  - `f(x)`: Original objective
  - `g_i(x)`: Signed residual of constraint `i` (positive=feasible, negative=violated)
  - `μ`: Penalty weight (adaptive, starts at 100.0)
- Projects gradient step onto variable bounds
- Uses line search with Armijo condition
- Tracks best feasible point found
- Stops when no improvement or maximum iterations

**Key Parameters**:
- `max_iter`: Maximum iterations (default 100)
- `step_size`: Initial step size (default 0.1, auto-tuned)
- `mu`: Penalty weight (default 100.0, adaptive)
- `tol`: Feasibility tolerance (default 1e-6)

#### NLP Repair (`nlp_repair.py`)

**Purpose**: Repair MIP solutions using nonlinear optimization (IPOPT).

**Key Functions**:
- `repair_with_nlp(pyomo_model, mip_solution, ...)`: Main NLP repair function
- `build_feasibility_restoration_model(...)`: Build repair NLP model

**How it works**:
- Fixes integer/binary variables from MIP solution
- Creates NLP subproblem with only continuous variables
- Solves with IPOPT to optimize objective while maintaining feasibility
- Two modes:
  - `'feasibility'`: Only restore feasibility, don't optimize
  - `'optimize'`: Optimize objective while maintaining feasibility

**Key Parameters**:
- `repair_mode`: 'feasibility' or 'optimize' (default 'auto')
- `solver_name`: NLP solver (default 'ipopt')
- `fix_integers`: Whether to fix integer variables (default True)

### 10. Benchmark Comparison (`benchmark_comparison.py`)

**Purpose**: Compare different solution methods on a problem.

**Key Functions**:
- `benchmark_all_methods(model_file, ...)`: Run all benchmark methods
- `solve_original_with_ipopt(pyomo_model, ...)`: Solve original problem directly
- `print_comparison_table(results)`: Print comparison table

**Methods Compared**:

1. **IPOPT_direct**: Solve original MINLP/NLP directly with IPOPT
   - Best solution quality (if it converges)
   - Cannot handle integer variables directly (relaxes them)
   - Fast for small problems

2. **MILP_only**: Solve MIP approximation only
   - Fast MIP solve
   - Solution may be infeasible in original problem
   - Good for getting approximate solutions quickly

3. **MILP_PGD**: MIP + PGD repair
   - Repairs infeasible MIP solutions
   - Can improve objective while maintaining feasibility
   - Good for problems where MIP solution is close to feasible

4. **MILP_IPOPT**: MIP + IPOPT repair
   - Repairs infeasible MIP solutions using NLP
   - Best solution quality among repair methods
   - Slower but more accurate than PGD

**Workflow**:
1. Parse Pyomo model
2. Infer bounds for unbounded variables (if needed)
3. Sample constraints (using specified method)
4. Train models (trees or MLPs)
5. Build MIP approximation
6. Solve MIP
7. Optionally repair solution
8. Compare all methods and return results

### 11. Results Output (`results_output.py`)

**Purpose**: Save and summarize benchmark results.

**Key Functions**:
- `save_results_json(results, model_name, ...)`: Save results to JSON
- `save_results_csv(results, model_name, ...)`: Save results to CSV
- `create_summary_table(results_dir, ...)`: Aggregate all results
- `print_results_summary(results_dir)`: Print summary table

**Output Format**:
- JSON: Complete results with metadata
- CSV: Tabular format for analysis
- Summary: Aggregates all model results into single table

## Usage

### Quick Start

```python
from ml4minlp import benchmark_all_methods

# Run benchmark on a Pyomo model
results = benchmark_all_methods(
    model_file='docs/models/model7.py',
    max_samples_per_constraint=1000,
    sampling_method='ensemble',
    tree_type='oblique',
    verbose=True
)

# Results include:
# - IPOPT_direct: Direct solve of original problem
# - MILP_only: MIP approximation only
# - MILP_PGD: MIP + PGD repair
# - MILP_IPOPT: MIP + IPOPT repair
```

### Basic Pipeline

```python
from ml4minlp import (
    parse_pyomo_model,
    sampling,
    train_trees_for_all_constraints,
    build_approximating_mip,
    solve_approximating_mip
)

# 1. Parse model
model = parse_pyomo_model('model.py')

# 2. Sample constraints
datasets = sampling('model.py', max_samples_per_constraint=500, sampling_method='ensemble')

# 3. Train trees
trees, metrics = train_trees_for_all_constraints(datasets, tree_type='oblique')

# 4. Build MIP
mip_model, _ = build_approximating_mip(
    model, 
    trees_dict=trees,
    datasets_dict=datasets,
    var_bounds_map_obj=var_bounds_map(model),
    constraint_info_map=identify_all_constraints(model),
    approximation_type='tree'
)

# 5. Solve MIP
result, solution = solve_approximating_mip(mip_model, solver_name='gurobi')
```

### Using Neural Networks

```python
from ml4minlp import benchmark_all_methods

# Use MLPs instead of trees
results = benchmark_all_methods(
    model_file='docs/models/model7.py',
    max_samples_per_constraint=1000,
    sampling_method='ensemble',
    use_mlp=True,  # Use MLPs instead of trees
    activation='relu',  # or 'logistic'
    hidden_layer_sizes=(20, 10),  # 2 hidden layers
    verbose=True
)
```

### Command Line

```bash
# Run benchmark comparison
python -m ml4minlp.benchmark_comparison docs/models/model7.py

# With options
python -m ml4minlp.benchmark_comparison docs/models/model7.py \
    --max-samples 1000 \
    --sampling-method ensemble \
    --tree-type oblique \
    --verbose

# Save results to files
python -m ml4minlp.benchmark_comparison docs/models/model7.py \
    --save-json --save-csv --output-dir results

# Run benchmarks on all models
python run_all_models.py
```

## Key Algorithms and Methods

### 1. Constraint Feasibility Classification

The core idea is to learn a binary classifier `c_i(x) ∈ {0, 1}` for each nonlinear constraint `i`:
- `c_i(x) = 1` if constraint `i` is feasible at point `x`
- `c_i(x) = 0` if constraint `i` is infeasible at point `x`

This is learned from sampled data where we evaluate constraint feasibility.

### 2. MIP Encoding of Trees

For a decision tree with leaves `L`:
- Binary variable `z_ℓ` for each leaf `ℓ`
- Constraint: `sum_{ℓ: p_ℓ=1} z_ℓ = 1` (exactly one feasible leaf active)
- Path constraints: If `z_ℓ = 1`, all splits on path to `ℓ` must hold
- Big-M formulation relaxes path constraints when `z_ℓ = 0`

### 3. MIP Encoding of Neural Networks

**ReLU**: Exact encoding with binary variables
- `y = max(0, w^T x + b)`
- Binary `b` indicates if input is positive
- Linear constraints enforce ReLU behavior

**Sigmoid**: Piecewise linear approximation
- Breakpoints over range [-5, 5]
- SOS2 formulation with continuous lambda variables
- Output is convex combination of breakpoint values

### 4. Adaptive Sampling

Ensemble adaptive sampling:
1. Train tree ensemble on current samples
2. Find regions where trees disagree (uncertainty)
3. Sample in disagreement regions using hit-and-run
4. Iterate to improve coverage of decision boundary

### 5. Repair Methods

**PGD**: Gradient-based local search
- Penalty function combines objective and constraint violations
- Projects gradient step onto feasible box
- Line search ensures sufficient decrease

**NLP Repair**: Fix integers, optimize continuous variables
- Creates NLP subproblem
- Solves with IPOPT for global or local optimum

## Configuration Options

### Sampling Parameters

- `max_samples_per_constraint`: Maximum samples per constraint (default: None, uses method-specific defaults)
- `sampling_method`: 'boundary', 'lhs', 'knn', or 'ensemble' (default: 'boundary')
- `n_boundary_samples`: For binary-aware sampling (default: 50)

### Tree Training Parameters

- `tree_type`: 'cart' or 'oblique' (default: 'cart')
- `max_depth_range`: Range of depths to try (default: (7, 8, 9, 10) for CART, 3 for oblique)
- `min_samples_leaf_range`: Range of min samples per leaf (default: (10, 20, 50))
- `class_weight`: Class weights for imbalanced data (default: {0: 1.5, 1: 1.0})
- `use_calibration`: Use calibrated probabilities (default: True)
- `oblique_n_estimators`: Number of trees in oblique ensemble (default: 50)

### MLP Training Parameters

- `activation`: 'relu' or 'logistic' (default: 'relu')
- `hidden_layer_sizes`: Tuple of neurons per layer (default: (20, 10))
- `min_val_f1`: Minimum validation F1 score (default: 0.65)
- `min_val_accuracy`: Minimum validation accuracy (default: 0.75)
- `max_iter`: Maximum training iterations (default: 500)
- `alpha`: L2 regularization (default: 0.0001)

### MIP Building Parameters

- `M_factor`: Factor for big-M values (default: 1.1)
- `epsilon`: Small constant for strict inequalities (default: 1e-6)
- `feasibility_threshold`: Threshold for MLP output (default: 0.5)
- `robust_buffer_rho`: Robust inner approximation buffer (default: 0.0)
- `include_original_linear`: Include original linear constraints (default: True)

### Repair Parameters

**PGD**:
- `max_iter`: Maximum iterations (default: 100)
- `step_size`: Initial step size (default: 0.1, auto-tuned)
- `mu`: Penalty weight (default: 100.0, adaptive)

**NLP**:
- `repair_mode`: 'feasibility', 'optimize', or 'auto' (default: 'auto')
- `solver_name`: NLP solver (default: 'ipopt')
- `fix_integers`: Fix integer variables (default: True)

### Solver Parameters

- `solver_name`: 'gurobi', 'cbc', etc. (default: 'gurobi')
- `time_limit`: Time limit in seconds (default: 300)
- `solver_options`: Dictionary of solver-specific options

## Results Output

Results are saved to the `results/` directory (created automatically):

- **Individual model results**: `{model_name}_results.json` and `{model_name}_results.csv`
- **Summary table**: `results/summary.csv` (aggregates all model results)

Each result file includes:
- Objective values for each method
- Computation times (total, repair, MIP build/solve, sampling/training)
- Feasibility and success status
- Metadata (sampling method, tree type, etc.)

View summary:
```python
from ml4minlp.results_output import print_results_summary
print_results_summary('results')
```

## Important Notes

### Variable Bounds

- The code works best with **bounded variables**
- Unbounded variables are handled with data-driven bound inference
- Default bounds [-100, 100] are used if inference fails
- Results may vary for problems with many unbounded variables

### Nonlinear Objectives

- Linear/quadratic objectives are mapped directly
- Nonlinear objectives use a **linear surrogate** based on gradient at reference point
- This may cause suboptimal solutions
- Consider using NLP repair to improve objective

### Integer Variables

- IPOPT cannot handle integer variables directly (relaxes them)
- MIP approximation handles integers correctly
- NLP repair fixes integers from MIP solution

### Model Requirements

- Pyomo models must define a `ConcreteModel` named `m`
- Constraints should be inequalities (not equalities)
- Nonlinear constraints are automatically detected

## Troubleshooting

### MIP is Infeasible

- Check if trees/MLPs have any feasible leaves
- Increase sampling (more samples per constraint)
- Try different sampling methods
- Check variable bounds

### Poor Solution Quality

- Increase model capacity (deeper trees, more neurons)
- Use ensemble adaptive sampling
- Enable NLP repair
- Check if linear surrogate objective is accurate

### Slow Performance

- Reduce `max_samples_per_constraint`
- Use CART trees instead of oblique
- Reduce MLP capacity (`hidden_layer_sizes`)
- Use simpler sampling method (LHS instead of ensemble)

## License

This project is for academic research purposes.

## Citation

If you use this code in your research, please cite the relevant papers in `docs/literature/`.
