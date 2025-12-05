from pyomo.environ import *

m = ConcreteModel()
m.x = Var(bounds=(-2, 2))
m.y = Var(bounds=(0, 4))

m.obj = Objective(expr=m.x + m.y, sense=minimize)

m.c1 = Constraint(expr=exp(m.x) + m.y <= 4)
m.c2 = Constraint(expr=m.y >= 0)