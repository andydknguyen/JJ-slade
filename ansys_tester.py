from dolfinx import mesh, fem, plot, io, default_scalar_type, geometry
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from basix.ufl import element, mixed_element
import numpy as np
import matplotlib.pyplot as plt

# Beam dimensions
L_0 = 0.1 # [m]
H_0 = 0.001 # [m]

# Material parameters
#mu = 0.715 * 10**6 # [Pa]
#kappa = 3.25 * 10**6 # [Pa]
#lambda_ = kappa - (2/3)*mu
rho = 1000 # [kg/m^3]
g = 9.8 # [m/s^2]

# Convert piezoelectric strain coefficients into stress coefficients if needed
def d_to_e(d,s):
    c = np.linalg.inv(s)
    e = d @ c
    print(e)
    return ufl.as_tensor(e)

# Piezeoelectric constants (PVDF from Ansys)
E1 = 2.0 * 10**9
E2 = E1
v12 = 0.29
G12 = 0.775 * 10**9
S_E = np.array(([1/E1, -v12/E2, 0],
                [-v12/E2, 1/E2, 0],
                [0, 0, 1/G12]))

C_E = ufl.as_tensor(np.linalg.inv(S_E))

eps_0 = 8.854 * 10**-12
eps_S = ufl.as_tensor(([11.75*eps_0, 0],
                       [0, 11.75*eps_0]))

# d = np.array(([0, 0, 0],
#               [2.2, 0.3, -3.0])) * 10**-11

# e = d_to_e(d,S_E)

e = ufl.as_tensor(([0, 0, 0],
                   [0.02876, -0.05186, -0.0007014]))

e_T = ufl.as_tensor(e.T)

# 2D Geometry
domain = mesh.create_rectangle(
    MPI.COMM_WORLD,
    [np.array([0,0]),np.array([L_0,H_0])],
    [400,10],
    cell_type=mesh.CellType.quadrilateral,
)

el_u = element("Lagrange", domain.basix_cell(), 1, shape=(2,))
el_phi = element("Lagrange", domain.basix_cell(), 1)
el_mixed = mixed_element([el_u, el_phi])

ME = fem.functionspace(domain, el_mixed)
W = fem.Function(ME)
u_h, phi_h = ufl.split(W)

# Trial and test functions
# u, p = ufl.TrialFunctions(ME)
v, q = ufl.TestFunctions(ME)

# Boundary conditions
def clamped_boundary(x):
    return np.isclose(x[0],0)

def top(x):
    return np.isclose(x[1],H_0)

def bottom(x):
    return np.isclose(x[1],0)

fdim = domain.topology.dim - 1
clamped_facets = mesh.locate_entities_boundary(domain,fdim,clamped_boundary)
top_facets = mesh.locate_entities_boundary(domain,fdim,top)
bottom_facets = mesh.locate_entities_boundary(domain,fdim,bottom)

clamped_dofs_x = fem.locate_dofs_topological(ME.sub(0).sub(0),fdim,clamped_facets)
clamped_dofs_y = fem.locate_dofs_topological(ME.sub(0).sub(1),fdim,clamped_facets)
top_dofs = fem.locate_dofs_topological(ME.sub(1),fdim,top_facets)
bottom_dofs = fem.locate_dofs_topological(ME.sub(1),fdim,bottom_facets)

u_dx = fem.dirichletbc(default_scalar_type(0), clamped_dofs_x, ME.sub(0).sub(0))
u_dy = fem.dirichletbc(default_scalar_type(0), clamped_dofs_y, ME.sub(0).sub(1))
phi_top = fem.dirichletbc(default_scalar_type(100), top_dofs, ME.sub(1))
phi_bot = fem.dirichletbc(default_scalar_type(0), bottom_dofs, ME.sub(1))
bcs = [u_dx, u_dy, phi_top, phi_bot]

# # Track cell in which top point (L_0, H_0) of beam tip is contained
# bb_tree = geometry.bb_tree(domain, domain.topology.dim, padding=1e-10)
# point = np.array([[L_0, H_0, 0.0]], dtype=domain.geometry.x.dtype)
# potential_colliding_cells = geometry.compute_collisions_points(bb_tree, point)
# colliding_cells = geometry.compute_colliding_cells(domain, potential_colliding_cells, point)

# points_on_proc = []
# cells = []
# for i, point in enumerate(point):
#     if len(colliding_cells.links(i)) > 0:
#         points_on_proc.append(point)
#         cells.append(colliding_cells.links(i)[0])

# points_on_proc = np.array(points_on_proc, dtype=np.float64).reshape(-1, 3)
# cells = np.array(cells, dtype=np.int32)

T = fem.Constant(domain,default_scalar_type((0,0))) # traction
ds = ufl.Measure("ds", domain=domain)
f = fem.Constant(domain,default_scalar_type((0,0))) # body force
q_s = fem.Constant(domain,default_scalar_type((0))) # surface charge

# Weak form
def epsilon(u):
    eps = 0.5*(ufl.grad(u) + ufl.grad(u).T)
    return ufl.as_vector([eps[0,0],eps[1,1],2*eps[0,1]])

def E(phi):
    return -1 * ufl.grad(phi)

x = ufl.SpatialCoordinate(domain)
sign = ufl.conditional(ufl.lt(x[1],H_0/2), 1, -1)
def sigma(u,phi):
    return ufl.dot(C_E, epsilon(u)) - sign*ufl.dot(e_T, E(phi))

def D(u,phi):
    return sign*ufl.dot(e, epsilon(u)) + ufl.dot(eps_S, E(phi))

res1 = ufl.inner(sigma(u_h,phi_h),epsilon(v)) * ufl.dx - ufl.dot(f,v) * ufl.dx - ufl.dot(T,v) * ds
res2 = ufl.inner(D(u_h,phi_h), ufl.grad(q)) * ufl.dx - ufl.dot(q_s,q) * ds
res = res1 + res2

petsc_options = {
    "snes_type": "newtonls",
    "snes_atol": 1e-8,
    "snes_rtol": 1e-8,
    "snes_error_if_not_converged": True,
    "ksp_error_if_not_converged": True,
    "ksp_type": "preonly",
    "pc_type": "lu",
}

problem = NonlinearProblem(
    res,
    W,
    bcs=bcs,
    petsc_options=petsc_options,
    petsc_options_prefix="electromechanical_",
)

sol = problem.solve()

u_out = W.sub(0).collapse()
u_out.name = "deformation"
phi_out = W.sub(1).collapse()
phi_out.name = "potential"

V_stress = fem.functionspace(domain, ("Lagrange", 1, (3,)))
stress_expr = fem.Expression(sigma(u_h,phi_h), V_stress.element.interpolation_points)
stresses = fem.Function(V_stress)
stresses.interpolate(stress_expr)

V_strain = fem.functionspace(domain, ("Lagrange", 1, (3,)))
strain_expr = fem.Expression(epsilon(u_h), V_strain.element.interpolation_points)
strains = fem.Function(V_stress)
strains.interpolate(strain_expr)

V_disp = fem.functionspace(domain, ("Lagrange", 1, (2,)))
disp_expr = fem.Expression(D(u_h,phi_h), V_disp.element.interpolation_points)
disp = fem.Function(V_disp)
disp.interpolate(disp_expr)

with io.XDMFFile(domain.comm,"results/deformation.xdmf","w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(u_out)

with io.XDMFFile(domain.comm,"results/potential.xdmf","w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(phi_out)

with io.XDMFFile(domain.comm,"results/stresses.xdmf","w") as xdmf:
    xdmf.write_mesh(domain)
    stresses.name = "stress"
    xdmf.write_function(stresses)

with io.XDMFFile(domain.comm,"results/strain.xdmf","w") as xdmf:
    xdmf.write_mesh(domain)
    strains.name = "strain"
    xdmf.write_function(strains)

with io.XDMFFile(domain.comm,"results/e_disp.xdmf","w") as xdmf:
    xdmf.write_mesh(domain)
    disp.name = "electric displacement"
    xdmf.write_function(disp)
    