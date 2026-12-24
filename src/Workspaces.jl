# The workspaces: Workspace (no symmetry, also for supercells of the moiré cell) and WorkspaceC3 (C3 symmetry). A
# workspace holds the modes of the displacement fields (their Fourier components, one per pair ±g of reciprocal vectors
# of the cell), a real-space grid of the cell, and the buffers and plans of the FFTs between the two. On the grid,
# stacking_energy! evaluates the stacking energy and the forces, which from_grid! turns into the gradient per mode.

struct Workspace{LAT<:Lattice,T,B,PB,PF} <: AbstractWorkspace
    lattice::LAT                    # the monolayer lattice
    nf::Int                         # the number of displacement fields
    S::Matrix{Int}                  # the supercell vectors (columns) in units of the moiré lattice vectors; I: the cell
    bvecs::Matrix{B}                # the reciprocal coordinates (n1, n2) of the modes, one column per pair ±g
    N::NTuple{2,Int}                # the grid points per direction, (N1, N2)
    kp::Matrix{CartesianIndex{2}}   # the position of +g_m in the FFT arrays: kp[1, m]
    km::Matrix{CartesianIndex{2}}   # the position of -g_m: km[1, m]
    ϕ0::Matrix{SVector{2,T}}        # the rigid disregistry s1 a1 + s2 a2 at each grid point
    W::Array{Complex{T},3}          # the FFT input: u_x + i u_y of each field at ±g_m, zero elsewhere
    D::Array{Complex{T},3}          # u_x + i u_y of each field on the grid, then the forces, then their FFT
    pB::PB                          # the backward FFT W → D (out of place)
    pF::PF                          # the forward FFT of D (in place)
    fft_threads::Int                # the threads of the two FFTs
end

# With C3 symmetry, u(Rr) = R u(r) for the rotation R by 2π/3: the three modes g, Rg, R²g of a star share one
# amplitude, and the grid points come in C3 orbits {p, Rp, R²p}, of which only the first is evaluated
struct WorkspaceC3{LAT<:Lattice,T,PB,PF} <: AbstractWorkspace
    lattice::LAT                    # the monolayer lattice
    nf::Int                         # the number of displacement fields
    bvecs::Matrix{Int}              # the reciprocal coordinates (n1, n2) of the first mode g of each star {g, Rg, R²g}
    N::NTuple{2,Int}                # the grid points per direction, (N, N)
    kp::Matrix{CartesianIndex{2}}   # the position of +R^(r-1) g_m in the FFT arrays: kp[r, m], r = 1, 2, 3
    km::Matrix{CartesianIndex{2}}   # the position of -R^(r-1) g_m: km[r, m]
    ϕ0::Matrix{SVector{2,T}}        # the rigid disregistry s1 a1 + s2 a2 at each grid point
    W::Array{Complex{T},3}          # the FFT input: u_x + i u_y of each field at ±R^(r-1) g_m, zero elsewhere
    D::Array{Complex{T},3}          # u_x + i u_y of each field on the grid, then the forces, then their FFT
    pB::PB                          # the backward FFT W → D (out of place)
    pF::PF                          # the forward FFT of D (in place)
    orb::Matrix{Int}                # the C3 orbits of the grid (grid_orbits)
    fft_threads::Int                # the threads of the two FFTs
end

"""
The phases ``(1, \\omega, \\omega^2)``, ``\\omega = e^{2\\pi i/3}``, that ``u_x + i u_y`` of a C3-symmetric field picks
up at the modes ``g``, ``R g`` and ``R^2 g`` of a star, R being the rotation by 2π/3.
"""
const ω3 = (complex(1.0), cis(2π / 3), cis(4π / 3))

"""
    Workspace(N_shell, nf, N = 0; lattice = Hexagonal(), S = nothing, pad = 1, flags = FFTW.ESTIMATE,
              fft_threads = nothing)

A workspace for `nf` displacement fields without symmetry: the modes of `N_shell` shells of the reciprocal lattice of
the moiré cell, one of each pair ±g, and an N × N real-space grid of the cell, with the FFTs between them
(`to_grid!`, `from_grid!`).

- `N`: the grid size; by default the smallest size ≥ pad (2 N_shell + 1) that FFTW handles fast. A larger `pad`
  (1.5 to 2) reduces aliasing when the shells do not resolve the domain walls.
- `S`: a supercell of the moiré cell, the integer matrix whose columns are the supercell vectors in units of the moiré
  lattice vectors. The modes are then the reciprocal vectors of the supercell within `N_shell` shells of the moiré
  reciprocal lattice, ordered by shell, on an N1 × N2 grid of the supercell (reference, Supercells).
- `flags`: the planning flags of FFTW. `FFTW.MEASURE` gives faster FFTs, but its planning takes a while for each new
  grid size.
- `fft_threads`: the threads of the FFTs. By default, Julia's threads up to 8 on grids of at least 180 points per
  direction, and one thread on smaller grids, where threaded FFTs were slower.

Scripts may use the fields `lattice`, `nf`, `S`, `bvecs` (the reciprocal coordinates of the modes, one per column), `N`
(the grid points per direction, `(N1, N2)`), `ϕ0` (the rigid disregistry at each grid point) and `fft_threads`. The
workspace owns the FFT buffers `W` and `D`, which every evaluation overwrites: use one workspace per relaxation that
runs at the same time as others.
"""
function Workspace(N_shell::Integer, nf::Integer, N::Integer = 0; lattice::Lattice = Hexagonal(), S = nothing, kw...)
    w = workspace_fields(1, lattice, N_shell, nf, N, S; kw...)
    return Workspace(lattice, nf, w.S, w.bvecs, w.Ns, w.kp, w.km, w.ϕ0, w.W, w.D, w.pB, w.pF, w.fft_threads)
end

"""
    WorkspaceC3(N_shell, nf, N = 0; lattice = Hexagonal(), pad = 1, flags = FFTW.ESTIMATE, fft_threads = nothing)

As `Workspace`, for fields with C3 symmetry, u(Rr) = R u(r), on the moiré cell: one mode per star {g, Rg, R²g} (the
first of the three, `bvecs[:, 1:3:end]` of `Workspace`), and the stacking energy evaluated on one point of each C3
orbit of the grid (the field `orb`, from `grid_orbits`). This takes about three times fewer modes and grid points
(reference, C3 symmetry).
"""
function WorkspaceC3(N_shell::Integer, nf::Integer, N::Integer = 0; lattice::Lattice = Hexagonal(), S = nothing, kw...)
    # S is accepted only to say that a supercell needs a Workspace (workspace_fields throws)
    w = workspace_fields(3, lattice, N_shell, nf, N, S; kw...)
    return WorkspaceC3(lattice, nf, w.bvecs, w.Ns, w.kp, w.km, w.ϕ0, w.W, w.D, w.pB, w.pF,
                       grid_orbits(lattice, w.Ns[1]), w.fft_threads)
end

# The fields of both workspaces. nrot = 1 keeps every mode of the cell (Workspace); nrot = 3 keeps the first mode g of
# each star and records the positions of all three, g, Rg and R²g (WorkspaceC3): kp[r, m] and km[r, m] are the
# positions of +R^(r-1) g_m and -R^(r-1) g_m in the FFT arrays
function workspace_fields(nrot, lat, N_shell, nf, N, S; pad::Real = 1, flags = FFTW.ESTIMATE,
                          fft_threads::Union{Integer,Nothing} = nothing)
    N_shell >= 1 || throw(ArgumentError("N_shell must be at least 1, got $N_shell"))
    nf >= 1 || throw(ArgumentError("nf, the number of fields, must be at least 1, got $nf"))
    fft_threads === nothing || fft_threads >= 1 ||
        throw(ArgumentError("fft_threads must be at least 1, got $fft_threads"))
    S === nothing || nrot == 1 ||
        throw(ArgumentError("WorkspaceC3 is for the moiré cell only: use Workspace(N_shell, nf; S) for a supercell"))
    Smat = S === nothing ? [1 0; 0 1] : Matrix{Int}(S)
    m, bvecs, Ns = cell_modes(lat, N_shell, S, N, pad)
    m, bvecs = m[:, 1:nrot:end], bvecs[:, 1:nrot:end]
    R = reciprocal_rotation(lat)    # the rotation by 2π/3 of the reciprocal coordinates (n1, n2)
    kp = Matrix{CartesianIndex{2}}(undef, nrot, size(m, 2))
    km = similar(kp)
    for k in axes(m, 2)
        n = SA[m[1, k], m[2, k]]
        for r in 1:nrot
            kp[r, k], km[r, k] = grid_index(n[1], n[2], Ns), grid_index(-n[1], -n[2], Ns)
            n = R * n
        end
    end
    distinct_positions(Ns, kp, km) ||
        throw(ArgumentError("grid $Ns too small for the modes: N must exceed twice the largest grid index of a mode"))

    nt = something(fft_threads, default_fft_threads(Ns))
    W, D = zeros(ComplexF64, Ns..., nf), zeros(ComplexF64, Ns..., nf)
    pB = plan_bfft(W, (1, 2); flags, num_threads = nt)
    pF = plan_fft!(D, (1, 2); flags, num_threads = nt)
    fill!(W, 0) # planning may overwrite W
    return (; S = Smat, bvecs, Ns, kp, km, ϕ0 = cell_disregistry(lat, Smat, Ns), W, D, pB, pF, fft_threads = nt)
end

# whether the FFT positions of all the modes ±g are distinct, i.e. whether the grid is large enough for the modes
function distinct_positions(Ns, kp, km)
    taken = falses(Ns...)
    for p in Iterators.flatten((kp, km))
        taken[p] && return false
        taken[p] = true
    end
    return true
end

"""
    default_fft_threads(Ns)

The default threads of the FFTs on a grid of `Ns = (N1, N2)` points: Julia's threads, up to 8, on grids of at least 180
points per direction, and one thread on smaller grids, where threaded FFTs were often slower than serial ones; more
than 8 threads also made the FFTs slower (reference, Workspaces).
"""
default_fft_threads(Ns) = minimum(Ns) >= 180 ? min(Threads.nthreads(), 8) : 1

function Base.show(io::IO, ws::Workspace)
    print(io, "Workspace(", size(ws.bvecs, 2), " modes, ", join(ws.N, "×"), " grid, ", ws.nf,
          ws.nf == 1 ? " field" : " fields")
    ws.S == [1 0; 0 1] || print(io, ", supercell ", ws.S)
    print(io, ", ", ws.fft_threads, ws.fft_threads == 1 ? " FFT thread)" : " FFT threads)")
end

function Base.show(io::IO, ws::WorkspaceC3)
    print(io, "WorkspaceC3(", size(ws.bvecs, 2), " stars, ", join(ws.N, "×"), " grid, ", ws.nf,
          ws.nf == 1 ? " field, " : " fields, ", ws.fft_threads, ws.fft_threads == 1 ? " FFT thread)" : " FFT threads)")
end

"""
    make_bvecs(N_shell)

The representative reciprocal vectors (n1, n2) of `N_shell` shells of the hexagonal lattice, one of each pair ±g, as
the columns of a 2 × 3Σs matrix. For each (n1, n2) with 0 ≤ n2 < n1 ≤ N_shell, they hold the vector and its rotations
by 2π/3 and 4π/3, in turn: every third column starts a star, and the shells (max(|n1|, |n2|, |n1 - n2|) = s) come in
increasing order, so that the modes of fewer shells are the first columns.
"""
function make_bvecs(N_shell::Integer)
    bvecs = Int[]
    for n1 in 1:N_shell, n2 in 0:n1-1
        append!(bvecs, n1, n2, -n2, n1 - n2, n2 - n1, -n1)
    end
    return reshape(bvecs, 2, :)
end

"""
    multiplicity(ws)

The number of modes that share each stored amplitude: 1 for `Workspace`, 3 for `WorkspaceC3`.
"""
multiplicity(::Workspace) = 1
multiplicity(::WorkspaceC3) = 3

"""
    before_fft(fft_threads)

Call before an FFT whose plan runs on `fft_threads` threads (does nothing for one thread). Polyester's worker tasks,
which run the threaded loops (`@batch`), keep spinning on their threads for a while after a loop, and FFTW's threads
cannot start until they stop: without this, threaded FFTs were no faster than serial ones. `before_fft` puts the
workers to sleep at once (`ThreadingUtilities.sleep_all_tasks`). It must not do so while another loop (of a relaxation
running at the same time, or a threaded loop around this one) is handing a worker its part, which that worker would
then skip. So the workers are first reserved, as `@batch` reserves them, and put to sleep only if all of them could be
reserved; otherwise the FFT runs without that, correctly but more slowly.
"""
function before_fft(fft_threads::Integer)
    fft_threads > 1 || return nothing
    threads, torelease = request_threads(Threads.nthreads() - 1)
    sum(length, threads; init = 0) == Threads.nthreads() - 1 && sleep_all_tasks()
    free_threads!(torelease)
    return nothing
end

"""
    grid_orbits(lattice, N)

The C3 orbits of the N × N grid of the cell of `lattice`: `orb[r, k]` is the linear index of ``R^{r-1} p_k``, with
``p_k`` the first point of orbit k and R the rotation by 2π/3 of the grid points (`rotation(lattice)`, in the basis a1,
a2). A point that R leaves in place is an orbit of one point, whose index fills its column of `orb`.
"""
function grid_orbits(lat::Lattice, N::Integer)
    R = rotation(lat)   # the rotation by 2π/3 of the grid points (i1, i2)
    seen = falses(N, N)
    orb = Int[]
    for j2 in 0:N-1, j1 in 0:N-1
        seen[j1+1, j2+1] && continue
        i = SA[j1, j2]
        for _ in 1:3
            seen[i[1]+1, i[2]+1] = true
            push!(orb, i[1] + 1 + N * i[2])
            i = mod.(R * i, N)
        end
    end
    return reshape(orb, 3, :)
end

"""
    to_grid!(ws, u, moire) -> ws.D

The displacement fields on the grid of `ws` from their mode amplitudes `u` (columns u_para, u_perp of each field;
reference, Conventions), by one FFT: `ws.D[:, :, f]` holds ``u_x + i u_y`` of field f (units a) at each grid point.
Overwrites `ws.W` and `ws.D`.
"""
function to_grid!(ws::Union{Workspace,WorkspaceC3}, u::AbstractMatrix, moire::MoireGeometry)
    (; W, D, pB, nf, kp, km) = ws
    (; g, invdotgg) = moire
    mult = multiplicity(ws)
    @batch for m in eachindex(g)
        cu = -im * g[m] * invdotgg[m]   # at +g, u_x + i u_y = cu (u_para + i u_perp)
        for f in 1:nf
            cp, cm = cu * (u[m, 2f - 1] + im * u[m, 2f]), -cu * (conj(u[m, 2f - 1]) + im * conj(u[m, 2f]))
            for r in 1:mult             # the modes g, Rg, R²g of a star (C3) get the phases ω3
                p, q = kp[r, m], km[r, m]   # (W indexed with kp[r, m], km[r, m] directly was slower)
                W[p, f], W[q, f] = ω3[r] * cp, ω3[r] * cm
            end
        end
    end
    before_fft(ws.fft_threads)
    return mul!(D, pB, W)
end

"""
    scalar_to_grid!(ws, c, moire) -> Matrix

The real scalar field ``2\\,\\mathrm{Re} \\sum_g c_g e^{i g \\cdot r}`` on the grid of `ws`, from one coefficient per
stored mode (C3: one per star, the same for its three modes), by one FFT in the buffers of `ws`, which it overwrites.
With `c = u[:, 2f - 1] / L` it gives the dilation ``\\nabla \\cdot u_f`` of field f, and with `c = u[:, 2f] / L` its
rotation ``\\hat z \\cdot \\nabla \\times u_f`` (reference, Conventions). Returns a new array.
"""
function scalar_to_grid!(ws::Union{Workspace,WorkspaceC3}, c::AbstractVector, moire::MoireGeometry)
    (; W, D, pB, kp, km) = ws
    length(c) == length(moire.g) ||
        throw(DimensionMismatch("one coefficient per mode: got $(length(c)) for $(length(moire.g)) modes"))
    for m in eachindex(c), r in 1:multiplicity(ws)
        p, q = kp[r, m], km[r, m]
        W[p, 1], W[q, 1] = c[m], conj(c[m])
    end
    before_fft(ws.fft_threads)
    mul!(D, pB, W)
    return real.(view(D, :, :, 1))
end

"""
    grid_to_points(F, ws, moire, xs, ys) -> Matrix

The values at the Cartesian points `xs` × `ys` (units L) of a periodic field given on the grid of `ws` (an N × N or
N1 × N2 array `F`: a slice of `to_grid!` or `scalar_to_grid!`, or anything computed from them and from `ws.ϕ0`), by
bilinear interpolation between the grid points (`cell_coordinates`). On a grid fine enough for the field, e.g. a
workspace with the same modes on a grid several times larger than the smallest one, the error is a small fraction of a
percent: use it for plots and cuts, not for energies.
"""
function grid_to_points(F::AbstractMatrix, ws::AbstractWorkspace, moire::MoireGeometry, xs, ys)
    size(F) == (size(ws.ϕ0, 1), size(ws.ϕ0, 2)) ||
        throw(DimensionMismatch("F must be on the grid of ws, $(size(ws.ϕ0)), got $(size(F))"))
    Sinv = inv(SMatrix{2,2,Float64}(supercell_matrix(ws)))   # grid coordinates t = S⁻¹ s (the moiré cell: S = I)
    return [interpolate_periodic(F, Sinv * cell_coordinates(moire, SA[x, y])) for x in xs, y in ys]
end

# the supercell of a workspace, its vectors in units of the moiré lattice vectors (columns); WorkspaceC3: the moiré cell
supercell_matrix(ws::Workspace) = ws.S
supercell_matrix(::WorkspaceC3) = [1 0; 0 1]

# bilinear interpolation of the periodic grid array F at the point t, in units of the grid (F[i, j] is at
# t = ((i - 1)/N1, (j - 1)/N2))
function interpolate_periodic(F, t)
    N1, N2 = size(F)
    t1, t2 = mod(t[1], 1) * N1, mod(t[2], 1) * N2
    i, j = floor(Int, t1), floor(Int, t2)
    f1, f2 = t1 - i, t2 - j
    i0, i1, j0, j1 = mod(i, N1) + 1, mod(i + 1, N1) + 1, mod(j, N2) + 1, mod(j + 1, N2) + 1
    return (1 - f1) * ((1 - f2) * F[i0, j0] + f2 * F[i0, j1]) + f1 * ((1 - f2) * F[i1, j0] + f2 * F[i1, j1])
end

"""
    from_grid!(dVdu, ws, moire) -> dVdu

The gradient of ⟨V⟩ per mode, ``\\partial \\langle V \\rangle/\\partial (\\mathrm{Re}\\,u) + i\\,\\partial \\langle V
\\rangle/\\partial (\\mathrm{Im}\\,u)``, from the forces ``\\partial V/\\partial u_x + i\\,\\partial V/\\partial u_y`` of
each field on the grid in `ws.D`, by one FFT in place: the adjoint of `to_grid!`. With C3 symmetry, it is the
gradient with respect to the amplitude of the first mode of each star.
"""
function from_grid!(dVdu::AbstractMatrix, ws::Union{Workspace,WorkspaceC3}, moire::MoireGeometry)
    (; D, pF, nf, kp, km) = ws
    (; g, invdotgg) = moire
    N2 = length(ws.ϕ0) # the number of grid points
    before_fft(ws.fft_threads)
    pF * D
    @batch for m in eachindex(g)
        p, q = kp[1, m], km[1, m]
        for f in 1:nf
            Fp, Fm = conj(g[m]) * D[p, f], g[m] * conj(D[q, f])
            dVdu[m, 2f - 1] = im * (Fp + Fm) * invdotgg[m] / N2
            dVdu[m, 2f] = (Fp - Fm) * invdotgg[m] / N2
        end
    end
    return dVdu
end

### The stacking energy on the grid

"""
    stacking_energy!(f, dVdu, u, moire, ws) -> ⟨V⟩

The stacking energy ⟨V⟩, the mean of the local energy over the grid of `ws`, and, unless `dVdu === nothing`, its
gradient per mode, `dVdu` = ∂⟨V⟩/∂(Re u) + i ∂⟨V⟩/∂(Im u), for the mode amplitudes `u`. The model gives the local
energy `f(ϕ0, u_1, …, u_nf)`, which returns `(V, ∂V/∂u_1, …, ∂V/∂u_nf)` at one grid point; its arguments are the rigid
disregistry ϕ0 and the fields u_f there, and the derivatives are 2-vectors too. For a bilayer, `f` is `Interface(V)`.
The grid points are shared out between the threads, so `f` must not write to shared state. With `WorkspaceC3`, `f` is
evaluated on one point of each C3 orbit.
"""
function stacking_energy!(f::F, dVdu, u, moire, ws::Union{Workspace,WorkspaceC3}) where {F}
    D = to_grid!(ws, u, moire)
    E = grid_energy!(f, D, ws, Val(ws.nf))::Float64     # Val: the loop is compiled for the number of fields
    dVdu === nothing || from_grid!(dVdu, ws, moire)
    return E / length(ws.ϕ0)
end

# The grid loops run over chunks of consecutive grid points (or C3 orbits). Polyester's threads share out the chunks,
# and each chunk is a @simd loop, which the compiler vectorizes, computing several points at once, when the local
# energy has no branches (as VdV_fast has none). A chunk has at most CHUNK points, and there is at least one chunk per
# thread as long as the chunks keep 64 points or more.
const CHUNK = 512
nchunks(n) = max(cld(n, CHUNK), min(Threads.nthreads(), cld(n, 64)))
chunk(c, nc, n) = (l = cld(n, nc); (c - 1) * l + 1:min(c * l, n))      # the indices of chunk c of nc, out of 1:n

# Workspace: every grid point p (a linear index); field i is at D[p + (i - 1) N2], with N2 the number of grid points
function grid_energy!(f::F, D, ws::Workspace, nf::Val) where {F}
    N2, ϕ0 = length(ws.ϕ0), ws.ϕ0
    E, nc = 0.0, nchunks(N2)
    @batch reduction = ((+, E),) for c in 1:nc
        E += point_chunk!(f, D, ϕ0, chunk(c, nc, N2), N2, nf)
    end
    return E
end

# WorkspaceC3: the first point of each C3 orbit, whose forces are copied, rotated, to the other two points
function grid_energy!(f::F, D, ws::WorkspaceC3, nf::Val) where {F}
    N2, ϕ0, orb = length(ws.ϕ0), ws.ϕ0, ws.orb
    no = size(orb, 2)
    E, nc = 0.0, nchunks(no)
    @batch reduction = ((+, E),) for c in 1:nc
        E += orbit_chunk!(f, D, ϕ0, orb, chunk(c, nc, no), N2, nf)
    end
    return E
end

# The points of one chunk; the forces replace the fields in D. ivdep tells the compiler that the iterations are
# independent: each reads and writes D only at its own point p
@inline function point_chunk!(f::F, D, ϕ0, points, N2, nf) where {F}
    E = 0.0
    @inbounds @simd ivdep for p in points
        v, z = local_energy(f, ϕ0[p], D, p, N2, nf)
        for i in eachindex(z)
            D[p + (i - 1) * N2] = z[i]
        end
        E += v
    end
    return E
end

# The orbits of one chunk; each writes its forces on its three points, rotated by the phases ω3. ivdep: the orbits are
# disjoint, so the points that an iteration reads and writes belong to it alone
@inline function orbit_chunk!(f::F, D, ϕ0, orb, orbits, N2, nf) where {F}
    E = 0.0
    @inbounds @simd ivdep for k in orbits
        p = orb[1, k]
        v, z = local_energy(f, ϕ0[p], D, p, N2, nf)
        for r in 3:-1:1, i in eachindex(z)          # r = 1 last: a point that C3 leaves in place keeps its own force
            D[orb[r, k] + (i - 1) * N2] = ω3[r] * z[i]
        end
        E += ifelse(orb[2, k] == p, 1, 3) * v       # such a point is an orbit of one point
    end
    return E
end

# The local energy f at the grid point p: the fields go in as 2-vectors (u_x, u_y), and the energy V and the forces
# ∂V/∂u_f as complex numbers come out. The call of f is inlined (it is too large to be inlined by default), so that
# the compiler sees the whole loop body, as in a loop written by hand
@inline function local_energy(f::F, ϕ0, D, p, N2, nf::Val) where {F}
    u = ntuple(i -> (w = @inbounds D[p + (i - 1) * N2]; SA[real(w), imag(w)]), nf)
    VdV = @inline f(ϕ0, u...)
    return first(VdV), map(d -> complex(d[1], d[2]), Base.tail(VdV))
end
