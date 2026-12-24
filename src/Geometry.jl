# The moiré geometry: MoireGeometry, moire_matrix, twist_angle, cell coordinates (reference, Geometry and stacking
# potential)

"""
    MoireGeometry(M, ws)
    MoireGeometry(M, bvecs; lattice = Hexagonal())

The moiré of two layers with the relative deformation `M` (`moire_matrix`), on the modes of the workspace `ws`, or on
modes given by their reciprocal coordinates `bvecs` (e.g. those saved with a run). Its fields:

- `L`: the moiré length, the mean length of the moiré lattice vectors ``M^{-1} a_1`` and ``M^{-1} a_2`` (units a)
- `g`: the moiré reciprocal vectors ``g = L M^\\mathsf{T} b`` of the modes, as ``g_x + i g_y`` (units 1/L), and
  `invdotgg` ``= 1/|g|^2``
- `G`: the matrix whose columns are the moiré reciprocal lattice vectors ``g_i = L M^\\mathsf{T} b_i`` (units 1/L), so
  that ``g_i \\cdot r = b_i \\cdot \\phi_0`` at a point `r` (units L) with the rigid disregistry ``\\phi_0 = M r``
  (`cell_coordinates`)
- `lattice`: the monolayer lattice of the workspace

With `WorkspaceC3`, `M` must be a scaling times a rotation (a twist and an isotropic mismatch).
"""
struct MoireGeometry{T,LAT<:Lattice}
    L::T                    # mean length of the moiré lattice vectors M⁻¹a1, M⁻¹a2 (units a)
    g::Vector{Complex{T}}   # g_x + i g_y of the moiré reciprocal vectors (units 1/L)
    invdotgg::Vector{T}     # 1/|g|²
    G::SMatrix{2,2,T,4}     # columns: the moiré reciprocal lattice vectors g_i = L Mᵀ bᵢ (units 1/L)
    lattice::LAT            # the monolayer lattice
end

function MoireGeometry(M::AbstractMatrix, bvecs::AbstractMatrix{<:Real}; lattice::Lattice = Hexagonal())
    (a1, a2), (b1, b2) = lattice_vectors(lattice), reciprocal_vectors(lattice)
    L = (norm(M \ a1) + norm(M \ a2)) / 2
    G = L * SMatrix{2,2}(transpose(M)) * [b1 b2]
    g = [wavevector(G, x) for x in eachcol(bvecs)]
    return MoireGeometry(L, g, (@. 1 / abs2(g)), G, lattice)
end

# the wavevector g = x1 g1 + x2 g2 with the reciprocal coordinates x, as g_x + i g_y (g1, g2: the columns of G)
wavevector(G, x) = complex(G[1, 1] * x[1] + G[1, 2] * x[2], G[2, 1] * x[1] + G[2, 2] * x[2])

function MoireGeometry(M::AbstractMatrix, ws::AbstractWorkspace)
    ws isa WorkspaceC3 && !is_scaled_rotation(M) &&
        throw(ArgumentError("C3 symmetry requires M = scaling × rotation (twist and isotropic mismatch)"))
    return MoireGeometry(M, ws.bvecs; lattice = ws.lattice)
end

"""
    check_modes(moire, ws)

Throws a `DimensionMismatch` unless `moire` is on the modes of the workspace `ws`: its wavevectors must be ``g = G x``
for the reciprocal coordinates ``x`` of the modes of `ws` (`ws.bvecs`), in their order, as `MoireGeometry(M, ws)`
builds them. A geometry built for another workspace with as many modes, e.g. another supercell, would otherwise give
wrong energies without an error.
"""
function check_modes(moire::MoireGeometry, ws)
    (; g, G) = moire
    on_modes = length(g) == size(ws.bvecs, 2) &&
               all(abs(g[m] - wavevector(G, x)) <= 1e-9 * (1 + abs(wavevector(G, x)))
                   for (m, x) in enumerate(eachcol(ws.bvecs)))
    on_modes || throw(DimensionMismatch("the geometry ($(length(g)) modes) is not on the modes of the workspace " *
                                        "($(size(ws.bvecs, 2)), in their order): build it from the workspace, e.g. " *
                                        "with MoireGeometry(M, ws)"))
    return nothing
end

# whether M = s R(φ): equal diagonal and opposite off-diagonal entries, to rounding relative to the size of M
function is_scaled_rotation(M)
    tol = sqrt(eps(float(eltype(M)))) * norm(M)
    return abs(M[1, 1] - M[2, 2]) <= tol && abs(M[1, 2] + M[2, 1]) <= tol
end

Base.show(io::IO, moire::MoireGeometry) =
    print(io, "MoireGeometry(L = ", round(moire.L; sigdigits = 6), " a, ", length(moire.g), " modes)")

"""
    cell_coordinates(moire, r) -> s

The coordinates ``s = (s_1, s_2)`` in the moiré cell of the point `r` (units L): the rigid disregistry there is
``\\phi_0 = s_1 a_1 + s_2 a_2``, and the grid of a workspace holds the points ``s_i = (k - 1)/N_i``, ``k = 1, \\dots,
N_i`` (for a supercell, the grid coordinates are ``t = S^{-1} s``). Integer shifts of `s` are the same point of the
cell.
"""
cell_coordinates(moire::MoireGeometry, r) = transpose(moire.G) * SVector{2}(r) / 2π

"""
    rigid_disregistry(moire, r)

The rigid disregistry ``\\phi_0 = M r = s_1 a_1 + s_2 a_2`` (units a) at the point `r` (units L) of the moiré, with the
lattice vectors of `moire.lattice` (`cell_coordinates`).
"""
function rigid_disregistry(moire::MoireGeometry, r)
    s, (a1, a2) = cell_coordinates(moire, r), lattice_vectors(moire.lattice)
    return s[1] * a1 + s[2] * a2
end

# rotation by θ (degrees)
rot(θ) = [cosd(θ) -sind(θ); sind(θ) cosd(θ)]

"""
    moire_matrix(θ, ϵ0 = 0.0)

The relative deformation ``M = (1 + \\epsilon_0/2) R(\\theta/2) - (1 - \\epsilon_0/2) R(-\\theta/2)`` of two layers
twisted by `θ` (degrees) with the isotropic lattice mismatch `ϵ0`; the rigid disregistry is ``\\phi_0 = M r``.
"""
moire_matrix(θ, ϵ0 = 0.0) = (1 + ϵ0 / 2) * rot(θ / 2) - (1 - ϵ0 / 2) * rot(-θ / 2)

"""
    twist_angle(M)

The twist angle (degrees) of the relative deformation `M`, from its antisymmetric part.
"""
twist_angle(M) = 2asind((M[2, 1] - M[1, 2]) / 4)
