from pyomo.environ import *
m = ConcreteModel()
m.x = Var(bounds=(-4, 4))
m.y = Var(bounds=(-3, 3))
m.z = Var(domain=Binary)

# Well 0: (x+2)^2 + y^2
# Well 1: (x-2)^2 + (y)^2
# Only one well "active" based on z.
# Objective: pick the deeper well, but relaxation can blend.
M = 1e2

m.obj = Objective(expr=(m.x + 2)**2 + m.y**2 + (m.x - 2)**2 + m.y**2, sense=minimize)

# Enforce “mode 0 shape” when z=0 (roughly)
m.mode0_lo = Constraint(expr=(m.x + 2)**2 + m.y**2 <= 1 + M * m.z)
# Enforce “mode 1 shape” when z=1 (roughly)
m.mode1_lo = Constraint(expr=(m.x - 2)**2 + m.y**2 <= 1 + M * (1 - m.z))
