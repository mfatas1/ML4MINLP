from pyomo.environ import *
m = ConcreteModel()

# --------------------------------------------------
# Continuous variables (all bounded, continuous)
# --------------------------------------------------
m.x1 = Var(domain=Reals, bounds=(0.0, 5.0))
m.x2 = Var(domain=Reals, bounds=(0.0, 5.0))
m.x3 = Var(domain=Reals, bounds=(-2.0, 4.0))
m.x4 = Var(domain=Reals, bounds=(-1.0, 3.0))
m.x5 = Var(domain=Reals, bounds=(0.0, 6.0))
m.x6 = Var(domain=Reals, bounds=(0.0, 4.0))

# Short aliases
x1, x2, x3, x4, x5, x6 = m.x1, m.x2, m.x3, m.x4, m.x5, m.x6

# --------------------------------------------------
# Binary variables (bounded by definition in {0,1})
# --------------------------------------------------
m.b1 = Var(domain=Binary)
m.b2 = Var(domain=Binary)
m.b3 = Var(domain=Binary)
m.b4 = Var(domain=Binary)

b1, b2, b3, b4 = m.b1, m.b2, m.b3, m.b4

# Big-M for linking binaries and continuous vars
M = 10.0

# --------------------------------------------------
# Objective (nonlinear, includes binaries)
#   Minimize squared distance to a target + mild binary penalty
# --------------------------------------------------
m.obj = Objective(
    expr=(
        (x1 - 1.0)**2
        + (x2 - 2.0)**2
        + (x3 - 0.5)**2
        + (x4 + 0.5)**2
        + (x5 - 3.0)**2
        + (x6 - 1.5)**2
        + 0.5*b1 + 0.3*b2 + 0.7*b3 + 0.2*b4
    ),
    sense=minimize
)

# --------------------------------------------------
# Linear inequality constraints (as before, continuous only)
# --------------------------------------------------
m.c1  = Constraint(expr= x1 + x2 <= 6.0)
m.c2  = Constraint(expr= x1 + 2.0*x2 <= 8.0)
m.c3  = Constraint(expr= 2.0*x1 + x2 <= 9.0)
m.c4  = Constraint(expr= x1 - x2 <= 2.0)
m.c5  = Constraint(expr=-x1 + x2 <= 2.0)
m.c6  = Constraint(expr= x3 + x4 <= 4.0)
m.c7  = Constraint(expr= x3 + 2.0*x4 <= 6.0)
m.c8  = Constraint(expr= 2.0*x3 + x4 <= 7.0)
m.c9  = Constraint(expr= x3 - x4 <= 3.0)
m.c10 = Constraint(expr=-x3 + x4 <= 3.0)

m.c11 = Constraint(expr= x5 + x6 <= 7.0)
m.c12 = Constraint(expr= 2.0*x5 + x6 <= 10.0)
m.c13 = Constraint(expr= x5 + 2.0*x6 <= 9.0)
m.c14 = Constraint(expr= x5 - x6 <= 4.0)
m.c15 = Constraint(expr=-x5 + x6 <= 4.0)

m.c16 = Constraint(expr= x1 + x3 + x5 <= 9.0)
m.c17 = Constraint(expr= x2 + x4 + x6 <= 8.0)
m.c18 = Constraint(expr= x1 + x4 + x6 <= 8.5)
m.c19 = Constraint(expr= x2 + x3 + x5 <= 9.5)
m.c20 = Constraint(expr= x1 + x2 + x3 <= 10.0)

m.c21 = Constraint(expr= x4 + x5 + x6 <= 10.0)
m.c22 = Constraint(expr= 0.5*x1 + x2 + 0.5*x3 <= 7.0)
m.c23 = Constraint(expr= x2 + 0.5*x4 + 0.5*x6 <= 6.5)
m.c24 = Constraint(expr= 0.3*x1 + 0.7*x5 + x6 <= 8.0)
m.c25 = Constraint(expr= 0.6*x2 + 0.4*x3 + x4 <= 7.5)

m.c26 = Constraint(expr= x1 + x2 + x5 <= 11.0)
m.c27 = Constraint(expr= x3 + x4 + x6 <= 8.0)
m.c28 = Constraint(expr= x1 + x6 <= 6.0)
m.c29 = Constraint(expr= x2 + x5 <= 7.0)
m.c30 = Constraint(expr= x3 + x5 <= 7.5)

# --------------------------------------------------
# Simple nonlinear inequality constraints (continuous only)
# --------------------------------------------------
m.c31 = Constraint(expr= x1**2 + x2**2 <= 20.0)
m.c32 = Constraint(expr= x3**2 + x4**2 <= 16.0)
m.c33 = Constraint(expr= x5**2 + x6**2 <= 40.0)

m.c34 = Constraint(expr= (x1 - 1.0)**2 + (x3 - 0.5)**2 <= 10.0)
m.c35 = Constraint(expr= (x2 - 2.0)**2 + (x4 + 0.5)**2 <= 9.0)
m.c36 = Constraint(expr= (x5 - 3.0)**2 + (x6 - 1.5)**2 <= 20.0)

m.c37 = Constraint(expr= x1*x2 <= 10.0)
m.c38 = Constraint(expr= x3*x4 <= 6.0)
m.c39 = Constraint(expr= x5*x6 <= 15.0)

m.c40 = Constraint(expr= x1*x3 + x2*x4 <= 12.0)
m.c41 = Constraint(expr= x2*x5 + x4*x6 <= 18.0)
m.c42 = Constraint(expr= x1*x6 + x3*x5 <= 16.0)

m.c43 = Constraint(expr= x1 + 0.5*x2 + 0.2*x5 <= 8.5)
m.c44 = Constraint(expr= 0.5*x3 + x4 + 0.3*x6 <= 7.0)
m.c45 = Constraint(expr= 0.4*x1 + 0.4*x3 + 0.4*x5 <= 7.5)
m.c46 = Constraint(expr= 0.3*x2 + 0.3*x4 + 0.3*x6 <= 6.0)

m.c47 = Constraint(expr= (x1 + x2)**2 + (x3 + x4)**2 <= 64.0)
m.c48 = Constraint(expr= (x5 + x6)**2 <= 81.0)
m.c49 = Constraint(expr= (x1 - x2)**2 + (x5 - x6)**2 <= 25.0)
m.c50 = Constraint(expr= (x3 + 0.5*x5)**2 <= 36.0)

# --------------------------------------------------
# New constraints linking binaries and continuous variables
# (all inequalities, bounded variables)
# --------------------------------------------------

# Mode-selection style constraints:
# If b1 = 0, push (x1, x2) near (1,2); if b1 = 1, allow them to move
m.c51 = Constraint(expr=(x1 - 1.0)**2 + (x2 - 2.0)**2 <= 4.0 + M*b1)
# If b2 = 0, require x3 and x4 to stay near (-0.5, 0.5)
m.c52 = Constraint(expr=(x3 + 0.5)**2 + (x4 - 0.5)**2 <= 5.0 + M*b2)

# On/off-like bounds:
# If b3 = 0, x5 <= 2; if b3 = 1, x5 can go up to its normal bound (6)
m.c53 = Constraint(expr=x5 <= 2.0 + (6.0 - 2.0)*b3)

# If b4 = 0, x6 <= 1.0; if b4 = 1, x6 can use its full bound (4)
m.c54 = Constraint(expr=x6 <= 1.0 + (4.0 - 1.0)*b4)

# Mild cardinality-like control: at most two "modes" active
m.c55 = Constraint(expr=b1 + b2 + b3 + b4 <= 2)

# Bilinear links between binaries and continuous variables (nonconvex)
# If b1 = 0, (x1 + x2) must be small; if b1 = 1, sum can be larger
m.c56 = Constraint(expr=x1 + x2 <= 3.0 + 3.0*b1)

# If b2 = 0, restrict (x3+x4) sum; if b2 = 1, allow more slack
m.c57 = Constraint(expr=x3 + x4 <= 2.0 + 4.0*b2)

# Binary-continuous interaction in a mild nonlinear way:
m.c58 = Constraint(expr=x1*x5 <= 8.0 + 5.0*b3)
m.c59 = Constraint(expr=x2*x6 <= 6.0 + 4.0*b4)

# Another simple binary-controlled restriction:
# If b3 = 0, (x5 + x6) must be moderate; if b3 = 1, more flexible
m.c60 = Constraint(expr=x5 + x6 <= 5.0 + 4.0*b3)