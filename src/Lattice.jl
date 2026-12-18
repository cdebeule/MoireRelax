# The monolayer lattice: Lattice, Hexagonal and the constants a1, a2, b1, b2, Acell (reference, Conventions)

"""
    Lattice

The monolayer lattice: its lattice and reciprocal vectors (`lattice_vectors`, `reciprocal_vectors`), its cell area
(`cell_area`), the shells of its reciprocal vectors and its rotation symmetry. A workspace carries the lattice
(`ws.lattice`), and everything that depends on it asks the lattice; the rest of the package works per mode and per grid
point (reference, Conventions). `Hexagonal` is the lattice provided.
"""
abstract type Lattice end

"""
    Hexagonal()

The hexagonal (triangular) lattice of graphene, hBN and the transition-metal dichalcogenides, with zigzag along x:
``a_1 = (-1/2, \\sqrt3/2)``, ``a_2 = (-1, 0)`` in units of the lattice constant. The default lattice of the workspaces.
"""
struct Hexagonal <: Lattice end

"""
    lattice_vectors(lattice) -> (a1, a2)

The lattice vectors of `lattice` (units of the lattice constant), as `SVector{2}`.
"""
lattice_vectors(::Hexagonal) = (SA[-1/2, sqrt(3)/2], SA[-1, 0])

"""
    reciprocal_vectors(lattice) -> (b1, b2)

The reciprocal vectors of `lattice`, with ``b_i \\cdot a_j = 2\\pi \\delta_{ij}``.
"""
reciprocal_vectors(::Hexagonal) = (SA[0, 4π/sqrt(3)], SA[-2π, -2π/sqrt(3)])

"""
    cell_area(lattice)

The area of the cell of `lattice` (units of the lattice constant squared).
"""
cell_area(::Hexagonal) = sqrt(3) / 2

# the shell of the reciprocal vector n1 b1 + n2 b2: shell s of the hexagonal lattice has max(|n1|, |n2|, |n1 - n2|) = s
shell(::Hexagonal, n) = hexnorm(n)
hexnorm(n) = max(abs(n[1]), abs(n[2]), abs(n[1] - n[2]))

# the representative wavevectors (n1, n2) of N_shell shells, one of each ±g, ordered by shell (make_bvecs)
cell_wavevectors(::Hexagonal, N_shell) = make_bvecs(N_shell)

# the rotation by 2π/3 in the basis a1, a2 (R a1 = -a1 + a2, R a2 = -a1): the symmetry of WorkspaceC3
rotation(::Hexagonal) = SA[-1 -1; 1 0]

# the same rotation in the basis b1, b2: the inverse transpose, which is an integer matrix for a lattice symmetry
reciprocal_rotation(lat::Lattice) = round.(Int, inv(transpose(rotation(lat))))

"The lattice vectors of `Hexagonal()`: `a1` = (-1/2, √3/2), `a2` = (-1, 0), in units of the lattice constant."
const a1 = lattice_vectors(Hexagonal())[1]
@doc (@doc a1) const a2 = lattice_vectors(Hexagonal())[2]
"""
The reciprocal vectors of `Hexagonal()`: `b1` = (0, 4π/√3), `b2` = (-2π, -2π/√3), with
``b_i \\cdot a_j = 2\\pi \\delta_{ij}``.
"""
const b1 = reciprocal_vectors(Hexagonal())[1]
@doc (@doc b1) const b2 = reciprocal_vectors(Hexagonal())[2]
"The area √3/2 of the cell of `Hexagonal()`, in units of the lattice constant squared."
const Acell = cell_area(Hexagonal())
