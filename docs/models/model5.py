from pyomo.environ import *

m = ConcreteModel()
m.x = Var(bounds=(-1, 3))
m.y = Var(bounds=(-1, 3))
m.z = Var(domain=Binary)

m.obj = Objective(expr=m.x + m.y, sense=minimize)

# Big-M for disc constraints
# With x,y in [-1,3], max squared distance is at most 18;
# M = 20 is safe.
M = 20.0

# If z = 0: (x^2 + y^2) <= 1, second disc relaxed
# If z = 1: ((x-2)^2 + (y-2)^2) <= 1, first disc relaxed
m.disc1 = Constraint(expr=m.x**2 + m.y**2 <= 1 + M * m.z)
m.disc2 = Constraint(expr=(m.x - 2)**2 + (m.y - 2)**2 <= 1 + M * (1 - m.z))