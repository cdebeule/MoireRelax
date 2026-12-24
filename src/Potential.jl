# The stacking potential of an interface in the D3 form: the Fourier series of the first three stars of the hexagonal
# reciprocal lattice (VdV_fast, StackingPotential, Interface), and its curvature at the minimum (hessian, curvature,
# minimum_stacking, stiffness), which preconditions the solvers. The series is written in x1 = b1⋅ϕ and x2 = b2⋅ϕ:
#
#   V(ϕ) = 2c1 [cos x1 + cos x2 + cos(x1 + x2)] - 2p1 [sin x1 + sin x2 - sin(x1 + x2)]
#        + 2c2 [cos(x1 + 2x2) + cos(2x1 + x2) + cos(x1 - x2)]
#        + 2c3 [cos 2x1 + cos 2x2 + cos(2x1 + 2x2)] - 2p3 [sin 2x1 + sin 2x2 - sin(2x1 + 2x2)]

"""
    sincos2pi(s) -> (sin(2πs), cos(2πs))

The sine and cosine of ``2\\pi s``, without branches for `Float64` (other numbers: `sincos(2π * s)`). Base's `sincos`
branches on the size of its argument, which keeps a loop that calls it from being vectorized; this one reduces `s` to
the nearest quarter turn and a remainder, which is exact, and evaluates Base's own polynomial kernels on the
remainder. The result is within 2 ulp of the exact values (tests). `harmonics` uses it, so that the grid loops of
`stacking_energy!` are vectorized.
"""
@inline function sincos2pi(s::Float64)
    r = s - round(s)                        # s modulo 1, in [-1/2, 1/2] (exact)
    q = round(4r)                           # the nearest number of quarter turns, -2, …, 2
    x = 2π * (r - q / 4)                    # the remaining angle, in [-π/4, π/4] (r - q/4 is exact)
    sx, cx = Base.Math.sin_kernel(x), Base.Math.cos_kernel(x)
    sq, cq = ifelse(abs(q) == 1, q, 0.0), ifelse(q == 0, 1.0, ifelse(abs(q) == 2, -1.0, 0.0))   # sin, cos of qπ/2
    return sx * cq + cx * sq, cx * cq - sx * sq                                 # the angle x + qπ/2
end
sincos2pi(s::Real) = sincos(2π * s)

# b1/2π and b2/2π of the hexagonal lattice: for ϕ = s1 a1 + s2 a2, bi⋅ϕ = 2π si, so dot(bi_2π, ϕ) = si
const b1_2π, b2_2π = SA[0.0, 2 / sqrt(3)], SA[-1.0, -1 / sqrt(3)]

# The sines and cosines of the nine wavevectors of the series at ϕ (one of each pair ±G), from those of x1 and x2 by
# the addition theorems. Several series at the same ϕ can share them (series, series_value)
@inline function harmonics(ϕ)
    sa, ca = sincos2pi(dot(b1_2π, ϕ))                       # sin, cos of x1
    sb, cb = sincos2pi(dot(b2_2π, ϕ))                       # x2
    sab, cab = sa * cb + ca * sb, ca * cb - sa * sb         # x1 + x2
    s2a, c2a = 2sa * ca, ca^2 - sa^2                        # 2x1
    s2b, c2b = 2sb * cb, cb^2 - sb^2                        # 2x2
    s2ab, c2ab = 2sab * cab, cab^2 - sab^2                  # 2x1 + 2x2
    sa2b, ca2b = sa * c2b + ca * s2b, ca * c2b - sa * s2b   # x1 + 2x2
    sb2a, cb2a = sb * c2a + cb * s2a, cb * c2a - sb * s2a   # 2x1 + x2
    samb, camb = sa * cb - ca * sb, ca * cb + sa * sb       # x1 - x2
    return sa, ca, sb, cb, sab, cab, s2a, c2a, s2b, c2b, s2ab, c2ab, sa2b, ca2b, sb2a, cb2a, samb, camb
end

# the series V from the harmonics H, with the coefficients c1 = Re V1, c2 = V2, c3 = Re V3, p1 = Im V1, p3 = Im V3
@inline function series_value(H, c1, c2, c3, p1, p3)
    sa, ca, sb, cb, sab, cab, s2a, c2a, s2b, c2b, s2ab, c2ab, sa2b, ca2b, sb2a, cb2a, samb, camb = H
    return 2c1 * (ca + cb + cab) - 2p1 * (sa + sb - sab) + 2c2 * (ca2b + cb2a + camb) +
           2c3 * (c2a + c2b + c2ab) - 2p3 * (s2a + s2b - s2ab)
end

# V and its gradient ∂V/∂ϕ = A b1 + B b2, with A = ∂V/∂x1 and B = ∂V/∂x2
@inline function series(H, c1, c2, c3, p1, p3)
    sa, ca, sb, cb, sab, cab, s2a, c2a, s2b, c2b, s2ab, c2ab, sa2b, ca2b, sb2a, cb2a, samb, camb = H
    A = -2c1 * (sa + sab) - 2p1 * (ca - cab) - 2c2 * (sa2b + 2sb2a + samb) - 4c3 * (s2a + s2ab) - 4p3 * (c2a - c2ab)
    B = -2c1 * (sb + sab) - 2p1 * (cb - cab) - 2c2 * (2sa2b + sb2a - samb) - 4c3 * (s2b + s2ab) - 4p3 * (c2b - c2ab)
    return series_value(H, c1, c2, c3, p1, p3), A * b1 + B * b2
end

# The Hessian of V, -Σ_G 2 Re(V_G e^{iG⋅ϕ}) G Gᵀ over one wavevector G of each pair, in the three stars
# {b1, b2, -b1 - b2} (V1 = c1 + i p1), {b1 + 2b2, -2b1 - b2, b1 - b2} (V2 = c2) and {2b1, 2b2, -2b1 - 2b2} (V3 = c3 + i p3)
@inline function series_hessian(H, c1, c2, c3, p1, p3)
    sa, ca, sb, cb, sab, cab, s2a, c2a, s2b, c2b, s2ab, c2ab, sa2b, ca2b, sb2a, cb2a, samb, camb = H
    B1, B2, B12 = b1 * b1', b2 * b2', (b1 + b2) * (b1 + b2)'
    B1p2, B2p1, B1m2 = (b1 + 2b2) * (b1 + 2b2)', (2b1 + b2) * (2b1 + b2)', (b1 - b2) * (b1 - b2)'
    return -2 * ((c1 * ca - p1 * sa) * B1 + (c1 * cb - p1 * sb) * B2 + (c1 * cab + p1 * sab) * B12 +
                 c2 * (ca2b * B1p2 + cb2a * B2p1 + camb * B1m2) +
                 4 * ((c3 * c2a - p3 * s2a) * B1 + (c3 * c2b - p3 * s2b) * B2 + (c3 * c2ab + p3 * s2ab) * B12))
end

"""
    VdV_fast(ϕ, c1, c2, c3, p1, p3) -> (V, ∇V)

The stacking potential in the D3 form and its gradient (an `SVector{2}`) at the disregistry `ϕ` (units a): the Fourier
series ``V(\\phi) = \\sum_G V_G e^{i G \\cdot \\phi}`` over the first three stars of the hexagonal reciprocal lattice,
with ``V_G = V_1`` on ``b_1, b_2, -b_1 - b_2``, ``V_2`` on ``b_1 + 2b_2, -2b_1 - b_2, b_1 - b_2`` and ``V_3`` on
``2b_1, 2b_2, -2b_1 - 2b_2``, and ``V_{-G} = V_G^*``. The arguments are the real coefficients ``c_1 = \\mathrm{Re}
V_1``, ``c_2 = V_2`` (real), ``c_3 = \\mathrm{Re} V_3``, ``p_1 = \\mathrm{Im} V_1`` and ``p_3 = \\mathrm{Im} V_3``
(meV/cell). To splat a vector of them, `VdV_fast(ϕ, P...)`, make it a static vector, `P = SVector{5}(Vg)`, so that the
call is type stable; or use a `StackingPotential`.
"""
@inline VdV_fast(ϕ::AbstractVector{<:Real}, c1::Real, c2::Real, c3::Real, p1::Real, p3::Real) =
    series(harmonics(ϕ), c1, c2, c3, p1, p3)

"""
    StackingPotential(c1, c2, c3, p1, p3)
    StackingPotential(Vg)

The stacking potential of an interface in the D3 form, with the coefficients `Vg = [c1, c2, c3, p1, p3]` (meV/cell) of
`VdV_fast`, as a callable: `V(ϕ)` returns `(V, ∇V)`. It holds the coefficients as a tuple of numbers, so that `V(ϕ)`
is type stable wherever it is called, also at the top level of a script. `hessian`, `curvature`, `minimum_stacking`
and `stiffness` take it in place of `Vg`.
"""
struct StackingPotential
    c::NTuple{5,Float64}
end
StackingPotential(c1::Real, c2::Real, c3::Real, p1::Real, p3::Real) = StackingPotential(Float64.((c1, c2, c3, p1, p3)))
function StackingPotential(Vg::AbstractVector{<:Real})
    length(Vg) == 5 ||
        throw(ArgumentError("the D3 form has the five coefficients [c1, c2, c3, p1, p3], got $(length(Vg))"))
    return StackingPotential(Vg...)
end
@inline (V::StackingPotential)(ϕ) = VdV_fast(ϕ, V.c...)

"""
    Interface(V)

The local energy of one interface, for `stacking_energy!`, when the field is the relative displacement u = u1 - u2 of
its two layers: `Interface(V)(ϕ0, u)` returns `V(ϕ0 + u)`, the stacking potential and its gradient at the local
disregistry. `V` is a `StackingPotential`, its coefficients `Vg`, or any callable `V(ϕ) -> (V, ∇V)`. It reaches the
grid loop as an argument, not as a global variable inside a closure, so the loop is type stable even when `V` is a
global variable of a script. Models with more layers or fields write their own local energy (see `stacking_energy!`).
"""
struct Interface{TV}
    V::TV
end
Interface(Vg::AbstractVector{<:Real}) = Interface(StackingPotential(Vg))
@inline (f::Interface)(ϕ0, u) = f.V(ϕ0 + u)

# the stacking potential as a callable ϕ -> (V, ∇V), from the coefficients Vg of the D3 form or from such a callable
as_potential(Vg::AbstractVector) = StackingPotential(Vg)
as_potential(V) = V

"""
    hessian(Vg, ϕ)
    hessian(V, ϕ; h = 1e-4)

The Hessian ``\\nabla\\nabla V`` of the stacking potential at `ϕ`: analytic for the coefficients `Vg` of the D3 form or
a `StackingPotential` (a step `h` is accepted and ignored), and from central differences of the gradient (step `h`)
for any other callable `V(ϕ) -> (V, ∇V)`.
"""
hessian(Vg::AbstractVector, ϕ; h = nothing) = hessian(StackingPotential(Vg), ϕ)
hessian(V::StackingPotential, ϕ; h = nothing) = series_hessian(harmonics(ϕ), V.c...)
function hessian(V, ϕ; h = 1e-4)
    dV(ϕ) = last(V(ϕ))
    return hcat(dV(ϕ + SA[h, 0]) - dV(ϕ - SA[h, 0]), dV(ϕ + SA[0, h]) - dV(ϕ - SA[0, h])) / 2h
end

"""
    curvature(V, ϕ)

The interface stiffness ``k = \\mathrm{tr}(\\nabla\\nabla V)/2`` (meV/cell/a²) of the stacking potential `V` (the
coefficients `Vg` of the D3 form, a `StackingPotential`, or a callable `V(ϕ) -> (V, ∇V)`) at `ϕ`, the mean curvature of
`V` there; warns if `V` is not convex at `ϕ`.
"""
function curvature(V, ϕ)
    H = hessian(V, ϕ)
    minimum(eigvals(Symmetric((H + H') / 2))) > 0 || @warn "stacking potential is not convex at ϕ = $ϕ"
    return tr(H) / 2
end

"""
    minimum_stacking(V, ws; tol = 1e-12)
    minimum_stacking(V, ϕ0 = cell_grid(60); tol = 1e-12)

The lowest stacking of the potential `V` (the coefficients `Vg` of the D3 form, a `StackingPotential`, or a callable
`V(ϕ) -> (V, ∇V)`): the lowest of the points `ϕ0` (the grid of the workspace `ws`, or by default a 60 × 60 grid of the
hexagonal cell), refined by Newton steps until they are shorter than `tol`; warns if they do not converge. The default
grid is enough to find the lowest basin of the D3 form; the grid of a large workspace only takes longer.
"""
minimum_stacking(V, ws::AbstractWorkspace; kw...) = minimum_stacking(V, ws.ϕ0; kw...)
function minimum_stacking(V, ϕ0::AbstractArray = cell_grid(60); tol = 1e-12)
    f = as_potential(V)
    values = [first(f(ϕ)) for ϕ in ϕ0]
    ϕ = ϕ0[argmin(values)]
    for _ in 1:20
        step = hessian(f, ϕ) \ last(f(ϕ))
        ϕ -= step
        norm(step) < tol && break
    end
    norm(last(f(ϕ))) <= 1e-8 * (1 + maximum(abs, values)) || @warn "minimum_stacking: Newton did not converge (ϕ = $ϕ)"
    return SVector{2,Float64}(ϕ)
end

"""
    stiffness(V, ws = cell_grid(60))

The interface stiffness `curvature(V, ϕ)` at the lowest stacking `minimum_stacking(V, ws)` of the potential `V`.
`stiffness(V)` is enough for the D3 form: the grid of a workspace gives the same value, more slowly on a large grid.
"""
stiffness(V, ws = cell_grid(60)) = curvature(V, minimum_stacking(V, ws))

# the stackings s1 a1 + s2 a2 of an N × N grid of the hexagonal cell
cell_grid(N::Integer) = cell_disregistry(Hexagonal(), [1 0; 0 1], (N, N))
