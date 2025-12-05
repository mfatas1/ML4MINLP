from pyomo.environ import *

m = ConcreteModel()
m.x1 = Var(bounds=(0.51, 1.5))
m.x2 = Var(bounds=(0.3, 1.6))

m.obj = Objective(expr=-m.x1, sense=minimize)

m.g1 = Constraint(expr=-0.43 * log(m.x1 - 0.5) - 1.1 - m.x1 + m.x2 <= 0)
m.g2 = Constraint(expr=-m.x2 + 0.33 * log(m.x1 - 0.4) + 1.2 - 0.2*m.x1 <= 0)
m.g3 = Constraint(expr=-m.x2 + 1.1*m.x1 + 0.3 >= 0)
m.g4 = Constraint(expr=-m.x2 - 1.5*m.x1 + 2.6 >= 0)
