from pyomo.environ import *

m = ConcreteModel()

# Bounded continuous variables
m.x = Var(bounds=(0, 2))
m.y = Var(bounds=(0, 2))

# Bounded integer variable
m.k = Var(domain=Integers, bounds=(0, 1))   # k ∈ {0,1}

# Nonlinear constraint (pure algebraic: bilinear)
# When k = 0, we require x*y >= 1
# When k = 1, we require x*y >= 0.1
m.nl_con = Constraint(expr = m.x * m.y >= 1 - 0.9*m.k)

# Smooth nonlinear objective
m.obj = Objective(expr = (m.x - 1.2)**2 + (m.y - 0.1)**2, sense=minimize)
