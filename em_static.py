from dolfinx import mesh, fem, plot, io, default_scalar_type, geometry
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from basix.ufl import element, mixed_element
import numpy as np
import matplotlib.pyplot as plt

# Beam dimensions
L_0 = 0.2 # [m]
H_0 = 0.02 # [m]
W_0 = 1 # [m]

# Material parameters
#mu = 0.715 * 10**6 # [Pa]
#kappa = 3.25 * 10**6 # [Pa]
#lambda_ = kappa - (2/3)*mu
rho = 1000 # [kg/m^3]
g = 9.8 # [m/s^2]

# Convert piezoelectric strain coefficients into stress coefficients if needed
def d_to_e(d,c):
    s = np.linalg.inv(c)
    e = d*s
    return ufl.as_tensor(e)

# Piezeoelectric constants (alpha quartz)
C_E = ufl.as_tensor(([86.74, 6.99, 11.91, 17.91, 0, 0],
                     [6.99, 86.74, 11.91, -17.91, 0, 0],
                     [11.91, 11.91, 107.2, 0, 0, 0],
                     [17.91, -17.91, 0, 57.94, 0, 0],
                     [0, 0, 0, 0, 57.94, 35.82],
                     [0, 0, 0, 0, 35.82, 39.88])) * (10**9)

e = ufl.as_tensor(([17.1, -17.1, 0, -4.06, 0, 0],
                   [0, 0, 0, 0, 4.06, -34.2],
                   [0, 0, 0, 0, 0, 0])) * (10**(-2))

e_T = ufl.as_tensor(e.T)

eps_S = ufl.as_tensor(([39.21, 0, 0],
                       [0, 39.21, 0],
                       [0, 0, 41.03])) * (10**(-12))

# 3D Geometry
domain = mesh.create_box(
    MPI.COMM_WORLD,
    [np.array([0,0,0]),np.array([L_0,H_0,W_0])],
    [40,4,4],
    cell_type=mesh.CellType.hexahedron,
)

el_u = element("Lagrange", domain.basix_cell(), 1, shape=(3,))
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
clamped_dofs_z = fem.locate_dofs_topological(ME.sub(0).sub(2),fdim,clamped_facets)
top_dofs = fem.locate_dofs_topological(ME.sub(1),fdim,top_facets)
bottom_dofs = fem.locate_dofs_topological(ME.sub(1),fdim,bottom_facets)

u_dx = fem.dirichletbc(default_scalar_type(0), clamped_dofs_x, ME.sub(0).sub(0))
u_dy = fem.dirichletbc(default_scalar_type(0), clamped_dofs_y, ME.sub(0).sub(1))
u_dz = fem.dirichletbc(default_scalar_type(0), clamped_dofs_z, ME.sub(0).sub(2))
phi_top = fem.dirichletbc(default_scalar_type(-5), top_dofs, ME.sub(1))
phi_bot = fem.dirichletbc(default_scalar_type(5), bottom_dofs, ME.sub(1))
bcs = [u_dx, u_dy, u_dz, phi_top, phi_bot]

# Track cell in which top point (L_0, H_0) of beam tip is contained
bb_tree = geometry.bb_tree(domain, domain.topology.dim, padding=1e-10)
point = np.array([[L_0, H_0, 0.0]], dtype=domain.geometry.x.dtype)
potential_colliding_cells = geometry.compute_collisions_points(bb_tree, point)
colliding_cells = geometry.compute_colliding_cells(domain, potential_colliding_cells, point)

points_on_proc = []
cells = []
for i, point in enumerate(point):
    if len(colliding_cells.links(i)) > 0:
        points_on_proc.append(point)
        cells.append(colliding_cells.links(i)[0])

points_on_proc = np.array(points_on_proc, dtype=np.float64).reshape(-1, 3)
cells = np.array(cells, dtype=np.int32)

T = fem.Constant(domain,default_scalar_type((0,0,0))) # traction
ds = ufl.Measure("ds", domain=domain)
f = fem.Constant(domain,default_scalar_type((0,0,0))) # body force
q_s = fem.Constant(domain,default_scalar_type((0))) # surface charge

# Weak form
def epsilon(u):
    eps = 0.5*(ufl.grad(u) + ufl.grad(u).T)
    return ufl.as_vector([eps[0,0],eps[1,1],eps[2,2],2*eps[1,2],2*eps[0,2],2*eps[0,1]])

def E(phi):
    return -1 * ufl.grad(phi)

def sigma(u,phi):
    return ufl.dot(C_E, epsilon(u)) - ufl.dot(e_T, E(phi))

def D(u,phi):
    return ufl.dot(e, epsilon(u)) + ufl.dot(eps_S, E(phi))

res1 = ufl.inner(sigma(u_h,phi_h),epsilon(v)) * ufl.dx - ufl.dot(f,v) * ufl.dx - ufl.dot(T,v) * ds
res2 = ufl.inner(D(u_h,phi_h), ufl.grad(q)) * ufl.dx - ufl.dot(q_s,q) * ufl.ds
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

V_stress = fem.functionspace(domain, ("Lagrange", 1, (6,)))
stress_expr = fem.Expression(sigma(u_h,phi_h), V_stress.element.interpolation_points)
stresses = fem.Function(V_stress)
stresses.interpolate(stress_expr)

V_strain = fem.functionspace(domain, ("Lagrange", 1, (6,)))
strain_expr = fem.Expression(epsilon(u_h), V_strain.element.interpolation_points)
strains = fem.Function(V_stress)
strains.interpolate(strain_expr)

V_disp = fem.functionspace(domain, ("Lagrange", 1, (3,)))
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
    