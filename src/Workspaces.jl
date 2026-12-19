# Workspaces without symmetry (Workspace, also for supercells) and with C3 symmetry (WorkspaceC3): the modes, the
# real-space grid of the cell, the FFTs between them and the stacking energy on the grid (C3, supercells: reference)

struct Workspace{LAT<:Lattice,T,B,PB,PF} <: AbstractWorkspace
    lattice::LAT                    # the monolayer lattice
    nf::Int                         # number of displacement fields on the grid
    S::Matrix{Int}                  # supercell vectors (columns) in units of the moiré lattice vectors; I: moiré cell
    bvecs::Matrix{B}                # moiré reciprocal coordinates (n1, n2) of the representative wavevectors
    N::NTuple{2,Int}                # grid points per direction, (N1, N2)
    kp::Vector{CartesianIndex{2}}   # array position of +g_m
    km::Vector{CartesianIndex{2}}   # array position of -g_m
    ϕ0::Matrix{SVector{2,T}}        # rigid disregistry s1 a1 + s2 a2 on the grid
    W::Array{Complex{T},3}          # u_x + i u_y of each field at ±g; zero elsewhere
    D::Array{Complex{T},3}          # u_x + i u_y of each field on the grid, then the forces, then their FFT
    pB::PB                          # out-of-place backward FFT: W → D
    pF::PF                          # in-place forward FFT of D
    fft_threads::Int                # threads of the two FFT plans
end

# with C3 symmetry: one mode per star {g, Rg, R²g} and one grid point per C3 orbit (reference)
struct WorkspaceC3{LAT<:Lattice,T,PB,PF} <: AbstractWorkspace
    lattice::LAT                    # the monolayer lattice
    nf::Int                         # number of displacement fields on the grid
    bvecs::Matrix{Int}              # one representative (n1, n2) per star {g, Rg, R²g}
    N::NTuple{2,Int}                # grid points per direction, (N, N)
    kp::Matrix{CartesianIndex{2}}   # array position of +R^(r-1) g_m: kp[r, m]
    km::Matrix{CartesianIndex{2}}   # array position of -R^(r-1) g_m: km[r, m]
    ϕ0::Matrix{SVector{2,T}}        # rigid disregistry s1 a1 + s2 a2 on the grid
    W::Array{Complex{T},3}          # u_x + i u_y of each field at ±R^(r-1) g; zero elsewhere
    D::Array{Complex{T},3}          # u_x + i u_y of each field on the grid, then the forces, then their FFT
    pB::PB                          # out-of-place backward FFT: W → D
    pF::PF                          # in-place forward FFT of D
    orb::Matrix{Int}                # C3 orbits of the grid (grid_orbits)
    fft_threads::Int                # threads of the two FFT plans
end

"""
The phases ``(1, \\omega, \\omega^2)``, ``\\omega = e^{2\\pi i/3}``, of ``u_x + i u_y`` at ``R^{r-1} g``, r = 1, 2, 3,
of a C3-symmetric field.
"""
const ω3 = (complex(1.0), cis(2π / 3), cis(4π / 3))

"""
    Workspace(N_shell, nf, N = 0; lattice = Hexagonal(), S = nothing, pad = 1, flags = FFTW.ESTIMATE,
              fft_threads = nothing)

The modes of `N_shell` shells of the lattice, one of each pair ±g, and an N × N real-space grid of the moiré cell for
`nf` displacement fields, with the FFT plans between them (`to_grid!`, `from_grid!`); no symmetry is assumed. Without
`N`, the grid is the smallest FFT-friendly size ≥ pad (2N_shell + 1); pad = 1.5 to 2 reduces aliasing at small angles.
With a supercell `S` (columns: the supercell vectors in units of the moiré lattice vectors), the modes within `N_shell`
shells of the moiré reciprocal lattice, by shell, and an N1 × N2 grid of the supercell (reference, Supercells).
`flags` goes to the FFT plans (`FFTW.MEASURE`: faster FFTs, but planning takes a while for each new grid size).
`fft_threads` sets the threads of the FFTs; by default, Julia's threads up to 8 on grids of at least 180 points per
direction and one thread on smaller grids, where threads made the FFTs slower. The fields `lattice`, `nf`, `S`, `bvecs`
(the reciprocal coordinates of the modes, one per column), `N` (the grid points per direction, `(N1, N2)`), `ϕ0` (the
rigid disregistry on the grid) and `fft_threads` are part of the interface; the FFT buffers `W` and `D` are owned by the
workspace, so use one workspace per concurrent relaxation.
"""
function Workspace(N_shell::Integer, nf::Integer, N::Integer = 0; lattice::Lattice = Hexagonal(), S = nothing, kw...)
    w = workspace_fields(1, lattice, N_shell, nf, N, S; kw...)
    return Workspace(lattice, nf, w.S, w.bvecs, w.Ns, vec(w.kp), vec(w.km), w.ϕ0, w.W, w.D, w.pB, w.pF, w.fft_threads)
end

"""
    WorkspaceC3(N_shell, nf, N = 0; lattice = Hexagonal(), pad = 1, flags = FFTW.ESTIMATE, fft_threads = nothing)

As `Workspace`, for fields with C3 symmetry, u(Rr) = R u(r): one mode per star {g, Rg, R²g} (the first of each star of
`Workspace`, `bvecs[:, 1:3:end]`), and the stacking energy evaluated on one point of each C3 orbit of the grid (`orb`,
from `grid_orbits`). About three times fewer modes and grid points; for the moiré cell only (reference, C3 symmetry).
"""
function WorkspaceC3(N_shell::Integer, nf::Integer, N::Integer = 0; lattice::Lattice = Hexagonal(), S = nothing, kw...)
    # S only to say clearly that a supercell needs Workspace (workspace_fields throws for it)
    w = workspace_fields(3, lattice, N_shell, nf, N, S; kw...)
    return WorkspaceC3(lattice, nf, w.bvecs, w.Ns, w.kp, w.km, w.ϕ0, w.W, w.D, w.pB, w.pF,
                       grid_orbits(lattice, w.Ns[1]), w.fft_threads)
end

# fields of both workspaces: the modes and grid of the cell (Supercells.jl), one mode in nrot (1 or 3) of
# cell_wavevectors, with the array positions kp[r, m], km[r, m] of ±R^(r-1) g_m for r = 1, …, nrot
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
    R = reciprocal_rotation(lat)    # the rotation by 2π/3 of the wavevectors (n1, n2)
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

# whether the array positions of ±g are distinct for all modes (the grid is large enough for the modes)
function distinct_positions(Ns, kp, km)
    taken = falses(Ns...)
    for p in Iterators.flatten((kp, km))
        taken[p] && return false
        taken[p] = true
    end
    return true
end

# the threads of the FFT plans: Julia's threads up to 8 on grids of at least 180 points per direction, else 1. On
# smaller grids, threaded FFTs were often slower than serial ones, and more than 8 FFT threads were much slower on the
# test machine (reference, Workspaces); pass fft_threads to choose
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

The representative reciprocal vectors (n1, n2) of `N_shell` hexagonal shells, one of each pair ±g, as the columns of a
2 × 3Σs matrix: for each (n1, n2) with 0 ≤ n2 < n1 ≤ N_shell, its rotations by 0, 2π/3 and 4π/3 in turn, so that the
shells (max(|n1|, |n2|, |n1 - n2|) = s) come in increasing order and every third column starts a star.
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

# array positions of +R^(r-1) g_m and -R^(r-1) g_m: one per mode (Workspace), or one per rotation and mode (C3)
mode_positions(kp::AbstractVector, km::AbstractVector, r, m) = kp[m], km[m]
mode_positions(kp::AbstractMatrix, km::AbstractMatrix, r, m) = kp[r, m], km[r, m]

# the threads of a workspace's FFT plans; other workspaces (of packages that build on MoireRelax) do their own FFTs
fft_thread_count(ws::Union{Workspace,WorkspaceC3}) = ws.fft_threads
fft_thread_count(::AbstractWorkspace) = 1

# Polyester's tasks keep their threads busy for a while after a loop: before an FFT on several threads, put them to
# sleep so that FFTW's tasks get the threads (as ThreadingUtilities advises; without it, threaded FFTs were no faster).
# sleep_all_tasks must not meet a loop that is handing a task its part, which the task would then skip: with relaxations
# running at the same time, most evaluations came out wrong. So the tasks are first reserved, as @batch reserves them,
# and put to sleep only if all of them were free; if some are taken (by another relaxation running at the same time, or
# by a loop around this one), this FFT runs without the gain
function before_fft(ws::AbstractWorkspace)
    fft_thread_count(ws) > 1 || return nothing
    threads, torelease = request_threads(Threads.nthreads() - 1)
    sum(length, threads; init = 0) == Threads.nthreads() - 1 && sleep_all_tasks()
    free_threads!(torelease)
    return nothing
end

"""
    grid_orbits(lattice, N)

The C3 orbits of the N × N grid of the cell of `lattice`: `orb[r, k]` is the linear index of ``R^{r-1} p_k``, with
``p_k`` the first point of orbit k and R the rotation by 2π/3 (`rotation(lattice)`, in the basis a1, a2). A point that R
leaves fixed is an orbit of one point, whose index appears three times in its column (reference, C3 symmetry).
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

The displacement fields on the grid of `ws`, ``u_x + i u_y`` (units a) of each field in `ws.D` (N × N × nf), from the
mode amplitudes `u` (columns u_para, u_perp of each field; reference, Conventions), by one FFT. Overwrites `ws.W` and
`ws.D`.
"""
function to_grid!(ws::Union{Workspace,WorkspaceC3}, u::AbstractMatrix, moire::MoireGeometry)
    (; W, D, pB, nf, kp, km) = ws
    (; g, invdotgg) = moire
    mult = multiplicity(ws)
    @batch for m in eachindex(g)
        cu = -im * g[m] * invdotgg[m] # at +g: u_x + i u_y = cu (u_para + i u_perp)
        for f in 1:nf
            cp, cm = cu * (u[m, 2f - 1] + im * u[m, 2f]), -cu * (conj(u[m, 2f - 1]) + im * conj(u[m, 2f]))
            for r in 1:mult
                p, q = mode_positions(kp, km, r, m)
                W[p, f], W[q, f] = ω3[r] * cp, ω3[r] * cm
            end
        end
    end
    before_fft(ws)
    return mul!(D, pB, W)
end

"""
    scalar_to_grid!(ws, c, moire) -> Matrix

The real scalar field ``2\\,\\mathrm{Re} \\sum_g c_g e^{i g \\cdot r}`` on the grid of `ws`, from one coefficient per
stored mode (C3: per star, the same coefficient on its three modes), by one FFT in the buffers of `ws` (which it
overwrites). For the dilation and the rotation of a field with the amplitudes `u`, use `u[:, 2f - 1] / L` and
`u[:, 2f] / L` (reference, Conventions). Returns a new array.
"""
function scalar_to_grid!(ws::Union{Workspace,WorkspaceC3}, c::AbstractVector, moire::MoireGeometry)
    (; W, D, pB, kp, km) = ws
    length(c) == length(moire.g) ||
        throw(DimensionMismatch("one coefficient per mode: got $(length(c)) for $(length(moire.g)) modes"))
    for m in eachindex(c), r in 1:multiplicity(ws)
        p, q = mode_positions(kp, km, r, m)
        W[p, 1], W[q, 1] = c[m], conj(c[m])
    end
    before_fft(ws)
    mul!(D, pB, W)
    return real.(view(D, :, :, 1))
end

"""
    grid_to_points(F, ws, moire, xs, ys) -> Matrix

The values at the Cartesian points `xs` × `ys` (units L) of a periodic field given by its values `F` on the grid of `ws`
(an N × N or N1 × N2 array, e.g. a slice of `to_grid!`, `scalar_to_grid!`, or a function of them and of `ws.ϕ0`), by
bilinear interpolation between the grid points (`cell_coordinates`). For a grid fine enough for the field, e.g. a
workspace with the same modes on a grid several times larger than the minimal one, the interpolation error is a small
fraction of a percent; use it for plots and cuts, not for energies.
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

# bilinear interpolation at the point t (periodic, in units of the grid: F[i, j] at t = ((i - 1)/N1, (j - 1)/N2))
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

The gradient ``\\partial_{\\mathrm{Re}\\,u}\\langle V\\rangle + i\\,\\partial_{\\mathrm{Im}\\,u}\\langle V\\rangle`` per
mode (C3: per star, the gradient of one of its modes) from the forces ``\\partial V/\\partial u_x + i\\,\\partial
V/\\partial u_y`` on each field in `ws.D`, by one FFT in place. The adjoint of `to_grid!`.
"""
function from_grid!(dVdu::AbstractMatrix, ws::Union{Workspace,WorkspaceC3}, moire::MoireGeometry)
    (; D, pF, nf, kp, km) = ws
    (; g, invdotgg) = moire
    N2 = length(ws.ϕ0) # number of grid points
    before_fft(ws)
    pF * D
    @batch for m in eachindex(g)
        p, q = mode_positions(kp, km, 1, m)
        for f in 1:nf
            Fp, Fm = conj(g[m]) * D[p, f], g[m] * conj(D[q, f])
            dVdu[m, 2f - 1] = im * (Fp + Fm) * invdotgg[m] / N2
            dVdu[m, 2f] = (Fp - Fm) * invdotgg[m] / N2
        end
    end
    return dVdu
end

### Stacking energy on the grid

"""
    stacking_energy!(f, dVdu, u, moire, ws) -> ⟨V⟩

Stacking energy ⟨V⟩ on the grid and, unless `dVdu === nothing`, its gradient `dVdu` = ∂⟨V⟩/∂(Re u) + i ∂⟨V⟩/∂(Im u)
per mode, from the local energy `f(ϕ0, u_1, …, u_nf) -> (V, ∂V/∂u_1, …, ∂V/∂u_nf)` at each grid point (2-vectors:
the rigid disregistry ϕ0 and the fields u_f), e.g. `Interface(V)` for a bilayer. The grid points are shared out between
the threads, so `f` must not write to shared state. WorkspaceC3 evaluates f on one point per C3 orbit (reference).
"""
function stacking_energy!(f::F, dVdu, u, moire, ws::Union{Workspace,WorkspaceC3}) where {F}
    D = to_grid!(ws, u, moire)
    E = _stacking_energy!(f, D, ws, Val(ws.nf))::Float64   # Val: the number of fields is known when compiling the loop
    dVdu === nothing || from_grid!(dVdu, ws, moire)
    return E / length(ws.ϕ0)
end

# The grid loops run over nchunks(n) chunks of consecutive points (or C3 orbits), shared out between the threads; each
# is a @simd ivdep loop, which the compiler vectorizes when the local energy has no branches (reference, Stacking energy)
const CHUNK = 512                                       # the most points of a chunk
nchunks(n) = max(cld(n, CHUNK), min(Threads.nthreads(), cld(n, 64)))   # also one per thread, while chunks have ≥ 64
chunk(c, nc, n) = (l = cld(n, nc); (c - 1) * l + 1:min(c * l, n))      # the points of chunk c of nc

# every grid point p (linear index), with the field i at D[p + (i - 1) N²]
function _stacking_energy!(f::F, D, ws::Workspace, nf::Val) where {F}
    N2, ϕ0 = length(ws.ϕ0), ws.ϕ0
    E, nc = 0.0, nchunks(N2)
    @batch reduction = ((+, E),) for c in 1:nc
        E += point_chunk!(f, D, ϕ0, chunk(c, nc, N2), N2, nf)
    end
    return E
end

# one point of each C3 orbit, and the forces on the other points as rotated copies
function _stacking_energy!(f::F, D, ws::WorkspaceC3, nf::Val) where {F}
    N2, ϕ0, orb = length(ws.ϕ0), ws.ϕ0, ws.orb
    no = size(orb, 2)
    E, nc = 0.0, nchunks(no)
    @batch reduction = ((+, E),) for c in 1:nc
        E += orbit_chunk!(f, D, ϕ0, orb, chunk(c, nc, no), N2, nf)
    end
    return E
end

# ivdep: an iteration reads and writes the fields only at its own point p (D[p + (i - 1) N²], p ≤ N²)
@inline function point_chunk!(f::F, D, ϕ0, r, N2, nf) where {F}
    E = 0.0
    @inbounds @simd ivdep for p in r
        E += point_energy!(f, D, ϕ0, p, N2, nf)
    end
    return E
end

# ivdep: the orbits are disjoint, so the points one iteration reads and writes are touched by no other
@inline function orbit_chunk!(f::F, D, ϕ0, orb, r, N2, nf) where {F}
    E = 0.0
    @inbounds @simd ivdep for k in r
        E += orbit_energy!(f, D, ϕ0, orb, k, N2, nf)
    end
    return E
end

# V at the grid point p, with its forces written back at p (in bounds in the chunk loops)
Base.@propagate_inbounds function point_energy!(f::F, D, ϕ0, p, N2, nf) where {F}
    v, z = local_energy(f, ϕ0[p], D, p, N2, nf)
    for i in eachindex(z)
        D[p + (i - 1) * N2] = z[i]
    end
    return v
end

# V of the C3 orbit k, from its first point p, with the rotated forces written on all its points
Base.@propagate_inbounds function orbit_energy!(f::F, D, ϕ0, orb, k, N2, nf) where {F}
    p = orb[1, k]
    v, z = local_energy(f, ϕ0[p], D, p, N2, nf)
    for r in 3:-1:1, i in eachindex(z)                  # r = 1 last, for a C3-invariant point
        D[orb[r, k] + (i - 1) * N2] = ω3[r] * z[i]
    end
    return ifelse(orb[2, k] == p, 1, 3) * v             # a C3-invariant point is an orbit of its own
end

# f at the grid point p, with the fields u_f as 2-vectors -> (V, the forces ∂V/∂u_f as complex numbers). @inbounds
# (p ≤ N², i ≤ nf): with the bounds check, the threaded loops are slower
@inline function local_energy(f::F, ϕ0, D, p, N2, nf::Val) where {F}
    u = ntuple(i -> (w = @inbounds D[p + (i - 1) * N2]; SA[real(w), imag(w)]), nf)
    VdV = @inline f(ϕ0, u...)   # @inline: as fast as a hand-written loop (f is too large to be inlined by default)
    return first(VdV), map(d -> complex(d[1], d[2]), Base.tail(VdV))
end
