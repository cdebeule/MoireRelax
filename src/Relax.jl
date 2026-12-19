# relax_moire: minimization of the elastic plus stacking energy by LBFGS or DIIS (solvers: reference)

"""
    elastic_energy(u, K, L, mult = 1)

The elastic energy ``\\mathrm{mult} \\sum |u|^2 / (K L^2)`` (meV per monolayer cell) of the mode amplitudes `u`, with
the compliances `K` as one row for all modes (1 × 2nf) or one row per mode (n × 2nf), the moiré length `L` and `mult`
the number of modes that share each amplitude (`multiplicity(ws)`).
"""
function elastic_energy(u, K, L, mult = 1)
    E = 0.0
    for j in axes(u, 2), i in axes(u, 1)
        E += abs2(u[i, j]) / K[mode_row(K, i), j]
    end
    return mult * E / L^2
end

"""
    layer_compliances(λ, μ) -> 1 × 2 matrix

The compliances `[1/(λ + 2μ)  1/μ]` of a monolayer with the Lamé constants `λ`, `μ` (meV/cell), for its dilation and
rotation amplitudes: a row of `K` for `relax_moire`. Compliances in series add, so the relative displacement u1 - u2
of two layers has `layer_compliances(λ1, μ1) + layer_compliances(λ2, μ2)` (two equal layers:
`2layer_compliances(λ, μ)`), and the fields of a stack of layers repeat the row (`repeat(layer_compliances(λ, μ), 1, 3)`
for three equal layers).
"""
layer_compliances(λ, μ) = [1 / (λ + 2μ)  1 / μ]

# the energy returned by potential! as a Float64, with a clear error for anything else
energy_value(E::Real) = Float64(E)
energy_value(E) = throw(ArgumentError("potential! must return the energy as a real number, got $(typeof(E))"))

"""
    relax_moire(potential!, K, C, moire, ws; solver = :lbfgs, u0 = ComplexF64[], label = "", verbose = true, kwargs...)
        -> (; u, E_el, E_V, converged, iterations)

Minimizes E = E_el + E_V over the mode amplitudes `u` (n × 2nf, columns u_para, u_perp of each field), with E_el = mult
Σ |u|²/(K L²) and E_V = potential!(dVdu, u), the model's stacking energy ⟨V⟩, which also fills dVdu = ∂⟨V⟩/∂(Re u) + i
∂⟨V⟩/∂(Im u) per mode unless dVdu === nothing. C is the Hessian of the harmonic interlayer energy with respect to the
fields, used to precondition both solvers. The starting point is `u0` (zero if empty; it may come from fewer shells),
taken row by row: a solution of a workspace of the other kind (with or without C3) or of another supercell goes through
`transfer_modes` first. `moire` must be on the modes of `ws` (`MoireGeometry(M, ws)`). With `verbose`, each call prints
one line with `label`, the solver, the iterations and the energies. The result is a named tuple:
`u, E_el, E_V, converged = relax_moire(...)` also works.

  - solver = :lbfgs: rtol = 1e-6, atol = nothing, max_iter = 300, m = 5; further keywords go to `Optim.Options`
  - solver = :diis: rtol = 1e-6, atol = 1e-14, max_iter = 300, max_iter_relax = 10, rtol_relax = 1e-2,
    atol_relax = 1e-14, β_simplemix = 1, restart = 20, maxdim = 20, show_trace = false

The keywords are explained in the reference (Solvers).
"""
Base.@nospecializeinfer function relax_moire(@nospecialize(potential!), K, C, moire, ws; solver::Symbol = :lbfgs,
                                             u0 = ComplexF64[], label = "", verbose::Bool = true, kwargs...)
    n, nf = length(moire.g), size(C, 1)
    size(C, 2) == nf || throw(DimensionMismatch("C must be square (nf × nf), got $(size(C))"))
    size(K, 2) == 2nf && size(K, 1) in (1, n) ||
        throw(DimensionMismatch("K must be 1 × 2nf or n × 2nf = $((n, 2nf)), got $(size(K))"))
    isempty(u0) || size(u0, 2) == 2nf ||
        throw(DimensionMismatch("u0 must have 2nf = $(2nf) columns, got $(size(u0, 2))"))
    on_modes(moire, ws) ||
        throw(DimensionMismatch("moire is not on the modes of ws ($n modes, ws $(size(ws.bvecs, 2)), or another " *
                                "order): build it with MoireGeometry(M, ws)"))
    solver in (:lbfgs, :diis) || throw(ArgumentError("unknown solver $solver: use :lbfgs or :diis"))
    u = zeros(ComplexF64, n, 2nf)
    n0 = min(n, size(u0, 1))
    n0 > 0 && (u[1:n0, :] .= u0[1:n0, :])
    mult = multiplicity(ws)
    # invokelatest: a call that inference does not follow, so that only the solver in use is compiled
    if solver === :lbfgs
        E_el, E_V, converged, iterations = invokelatest(_relax_lbfgs!, u, potential!, K, C, moire, mult; kwargs...)::
                                           Tuple{Float64,Float64,Bool,Int}
    else
        E_el, E_V, converged, iterations = invokelatest(_relax_diis!, u, potential!, K, C, moire, mult; label,
                                                        kwargs...)::Tuple{Float64,Float64,Bool,Int}
    end
    converged || @warn "relax_moire did not converge" solver label
    if verbose
        @printf("%s   %-5s %4d iterations   E_el = %.6f   E_V = %.6f   E = %.6f\n",
                label, solver, iterations, E_el, E_V, E_el + E_V)
        flush(stdout)
    end
    return (; u, E_el, E_V, converged, iterations)
end

### LBFGS

# LBFGS in the variables x of precond, u = S x; converged is Optim's gradient criterion
Base.@nospecializeinfer function _relax_lbfgs!(u, @nospecialize(potential!), K, C, moire, mult; rtol = 1e-6,
                                               atol = nothing, max_iter = 300, m = 5, kwargs...)
    n, ncol, L = size(u, 1), size(u, 2), moire.L
    S, Sinv = precond(K, C, L, moire; mult)
    x0 = zeros(2n * ncol)
    transform!(cplx(x0, n, ncol), Sinv, u)
    fg! = LBFGSObjective(potential!, u, similar(u), S, K, L, mult)
    res = minimize_lbfgs(fg!, x0; rtol, atol, max_iter, m, kwargs...)
    transform!(u, S, cplx(Optim.minimizer(res), n, ncol))
    E_el = elastic_energy(u, K, L, mult)
    return E_el, Optim.minimum(res) - E_el, Optim.g_converged(res), Optim.iterations(res)
end

cplx(x, n, ncol) = reshape(reinterpret(ComplexF64, x), n, ncol)  # x for Optim: real and imaginary parts

# the energy E(x) of _relax_lbfgs! and its gradient G = ∂E/∂x, as fg!(F, G, x) for Optim (only_fg!); the change of
# variables, the elastic energy and the gradient each take one threaded pass over the modes (Harmonic.jl)
struct LBFGSObjective{TU,TS,TK}
    potential!::Any # Any, so that the solver is compiled once for all models (reference, Precompilation)
    u::TU
    dVdu::TU
    S::TS
    K::TK
    L::Float64
    mult::Int
end

function (o::LBFGSObjective)(F, G, x)
    (; u, dVdu, S, K, L, mult) = o
    E_el = sx_energy!(u, S, x, K, L, mult)                      # u = S x and its elastic energy
    E_V = energy_value(o.potential!(G === nothing ? nothing : dVdu, u))
    G === nothing || gradient_x!(G, S, u, dVdu, K, L, mult)     # ∂E/∂x = Sᵀ ∂E/∂u
    return E_el + E_V
end

"""
    minimize_lbfgs(fg!, x0; rtol = 1e-6, atol = nothing, max_iter = 300, m = 5, kwargs...)

LBFGS on `fg!(F, G, x)` (Optim's `only_fg!` convention) in variables `x` scaled such that the Hessian is ≈ 1, from
`x0`. The gradient tolerance is `rtol` times the size of the solution, estimated from the first evaluation as
``x_0 - \\partial E/\\partial x(x_0)`` (a Newton step for a unit Hessian), or `atol` if given; `m` is the history.
The iterations are those of `Optim.LBFGS(; m)` with its defaults (HagerZhang's line search of LineSearches), run by a
lean loop of this package (`LBFGSResult`, on which Optim's accessors `Optim.minimizer`, `Optim.minimum`,
`Optim.iterations`, `Optim.f_calls`, `Optim.converged`, `Optim.g_converged` work). Further keywords go to
`Optim.Options` (e.g. `show_trace = true`), and then Optim itself runs LBFGS and returns its result.
"""
function minimize_lbfgs(fg!, x0; rtol = 1e-6, atol = nothing, max_iter = 300, m = 5, kwargs...)
    G0 = similar(x0)
    F0 = fg!(0.0, G0, x0)
    g_tol = something(atol, rtol * max(maximum(abs, x0 .- G0), eps()))
    isempty(kwargs) && return lbfgs_hz(fg!, x0, F0, G0; g_tol, m, max_iter)
    fresh = Ref(true) # the first call of optimize, at x0, is answered from F0, G0
    fg0!(F, G, x) = fresh[] && (fresh[] = false; x == x0) ? (G === nothing || copyto!(G, G0); F0) : fg!(F, G, x)
    d = OnceDifferentiable(only_fg!(fg0!), x0, 0.0)
    return optimize(d, x0, LBFGS(; m), Optim.Options(; g_tol, iterations = max_iter, kwargs...))
end

"""
    LBFGSResult

The result of `minimize_lbfgs`: the fields `minimizer`, `minimum`, `iterations`, `f_calls` (evaluations, the first one
included), `g_converged` (max |∂E/∂x| ≤ the gradient tolerance), `x_converged`, `f_converged` (no change of x or of E
in the last step, as Optim), `g_residual` (max |∂E/∂x|) and `ls_success` (false if the line search failed); Optim's
accessors (`Optim.minimizer(res)`, …, `Optim.converged(res)`: any of the three criteria) work on it.
"""
struct LBFGSResult
    minimizer::Vector{Float64}
    minimum::Float64
    iterations::Int
    f_calls::Int
    x_converged::Bool
    f_converged::Bool
    g_converged::Bool
    g_residual::Float64
    ls_success::Bool
end
Optim.minimizer(r::LBFGSResult) = r.minimizer
Optim.minimum(r::LBFGSResult) = r.minimum
Optim.iterations(r::LBFGSResult) = r.iterations
Optim.f_calls(r::LBFGSResult) = r.f_calls
Optim.g_calls(r::LBFGSResult) = r.f_calls
Optim.converged(r::LBFGSResult) = r.x_converged || r.f_converged || r.g_converged
Optim.g_converged(r::LBFGSResult) = r.g_converged
Optim.x_converged(r::LBFGSResult) = r.x_converged
Optim.f_converged(r::LBFGSResult) = r.f_converged
Base.show(io::IO, r::LBFGSResult) =
    print(io, "LBFGSResult: E = $(r.minimum) after $(r.iterations) iterations ($(r.f_calls) evaluations); ",
          r.g_converged ? "converged" : "not converged", ", max |∇E| = $(r.g_residual)")

# the line x + a s of an LBFGS iteration, for the line search: each evaluation of fg! at xn = muladd(a, s, x) (as
# LineSearches computes it) is kept with its step `a`, so that the accepted step is not evaluated again
mutable struct LBFGSLine{F}
    fg!::F
    x::Vector{Float64}
    s::Vector{Float64}
    xn::Vector{Float64}
    gn::Vector{Float64}
    a::Float64              # step of the last evaluation with the gradient (NaN: none on this line)
    fn::Float64             # value of the last evaluation
    nf::Int                 # evaluations so far, the one at x0 included
end
function evaluate!(L::LBFGSLine, a, gradient::Bool)
    L.xn .= muladd.(a, L.s, L.x)
    L.fn = Float64(L.fg!(0.0, gradient ? L.gn : nothing, L.xn))
    L.a = gradient ? a : NaN
    L.nf += 1
    return L.fn
end
(L::LBFGSLine)(a) = evaluate!(L, a, false)                                          # the value along the line
line_slope(L::LBFGSLine, a) = (evaluate!(L, a, true); real(dot(L.gn, L.s)))          # its derivative
line_value_slope(L::LBFGSLine, a) = (evaluate!(L, a, true); (L.fn, real(dot(L.gn, L.s))))

# LBFGS as Optim.LBFGS(; m) with its defaults: the two-loop recursion with the scaled initial inverse Hessian (Nocedal
# & Wright 7.20), HagerZhang's line search from the step 1 (LineSearches), the restart along -∇E when the direction is
# not a descent or the line search fails (once), the history dropped when sᵀy = 0, and Optim's stopping rules
# (max |∇E| ≤ g_tol; no change of x; no change of E in two steps); the same iterates, without Optim's copies and checks
# of every vector (reference, Solvers). F0, G0: the value and gradient at x0
function lbfgs_hz(fg!::F, x0, F0, G0; g_tol, m, max_iter) where {F}
    x, g, f = Vector{Float64}(x0), Vector{Float64}(G0), Float64(F0)
    s = similar(x)                                                  # search direction
    S, Y = [fill(NaN, length(x)) for _ in 1:m], [fill(NaN, length(x)) for _ in 1:m]   # steps and gradient changes
    ρ, α = fill(NaN, m), fill(NaN, m)
    L = LBFGSLine(fg!, x, s, similar(x), similar(x), NaN, NaN, 1)
    ls = LineSearches.HagerZhang()
    gres = maximum(abs, g)
    g_conv, x_conv, f_conv = gres <= g_tol, false, false
    stopped = !isfinite(f) || !isfinite(gres)
    k, iteration, counter_f, ls_success = 0, 0, 0, true             # k: Optim's pseudo_iteration
    while !(g_conv || x_conv || counter_f > 1) && !stopped && iteration < max_iter
        iteration += 1
        k += 1
        twoloop!(s, g, ρ, S, Y, m, k, α)
        dϕ0 = real(dot(g, s))
        if dϕ0 >= 0                                                 # not a descent direction: restart
            k = 1
            s .= .-g
            dϕ0 = real(dot(g, s))
        end
        L.x, L.a = x, NaN
        a, ok = line_search(ls, L, f, dϕ0)
        if !ok                                                      # failed: restart along -∇E, once
            k = 1
            s .= .-g
            dϕ0 = real(dot(g, s))
            L.a = NaN
            a, ok = line_search(ls, L, f, dϕ0)
        end
        ok || (ls_success = false; break)
        if a != L.a                     # the accepted step is not the last evaluation with the gradient: its point
            xa = muladd.(a, s, x)
            if !(xa == L.xn && !isnan(L.a))
                L.xn .= xa
                L.fn = Float64(fg!(0.0, L.gn, L.xn))
                L.nf += 1
            end
        end
        # the step and the change of the gradient into the history slot of this iteration (unused after a reset), and
        # in the same pass the largest step and gradient component (NaN or Inf if any is: then stop, as Optim)
        xn, gn, fn = L.xn, L.gn, L.fn
        i = mod1(k, m)
        Δx, gres = step_history!(S[i], Y[i], xn, x, gn, g)
        if !(isfinite(fn) && isfinite(gres) && isfinite(Δx))
            @warn "Terminated early: trial iterate had non-finite values."   # as Optim
            ls_success = false
            break
        end
        r = 1 / real(dot(S[i], Y[i]))
        isinf(r) ? (k = 0) : (ρ[i] = r)
        fp = f
        x, L.xn = xn, x                                             # swap the buffers: the old x is free now
        g, L.gn = gn, g
        f = fn
        x_conv = Δx <= 0
        f_conv = abs(f - fp) <= 0
        g_conv = gres <= g_tol
        counter_f = f_conv ? counter_f + 1 : 0
    end
    return LBFGSResult(x, f, iteration, L.nf, x_conv, f_conv, g_conv, gres, ls_success)
end

# HagerZhang along L from the step 1 (Optim's InitialStatic); false if it fails or returns a step that is not positive
function line_search(ls, L::LBFGSLine, ϕ0, dϕ0)
    a = try
        first(ls(L, a -> line_slope(L, a), a -> line_value_slope(L, a), 1.0, ϕ0, dϕ0))
    catch err
        err isa LineSearches.LineSearchException || rethrow()
        return 0.0, false
    end
    return a, a > 0
end

# Sᵢ = xn - x, Yᵢ = gn - g, and max |Sᵢ|, max |gn| (NaN if any element is), in one pass
function step_history!(Si, Yi, xn, x, gn, g)
    Δx, gres = 0.0, 0.0
    @inbounds @simd ivdep for j in eachindex(Si, Yi, xn, x, gn, g)
        Si[j] = xn[j] - x[j]
        Yi[j] = gn[j] - g[j]
        Δx = max(Δx, abs(Si[j]))
        gres = max(gres, abs(gn[j]))
    end
    return Δx, gres
end

# the LBFGS direction s = -H g from the history: Optim's twoloop! with scaleinvH0 = true and no preconditioner, the
# same arithmetic in s itself (no second buffer)
function twoloop!(s, g, ρ, S, Y, m, k, α)
    lower, upper = k - m, k - 1
    copyto!(s, g)
    for index in upper:-1:lower
        index < 1 && continue
        i = mod1(index, m)
        α[i] = ρ[i] * real(dot(S[i], s))
        s .-= α[i] .* Y[i]
    end
    if k > 1
        i = mod1(upper, m)
        γ = real(dot(S[i], Y[i])) / sum(abs2, Y[i])
        s .*= γ
    end
    for index in lower:upper
        index < 1 && continue
        i = mod1(index, m)
        β = ρ[i] * real(dot(Y[i], s))
        s .+= S[i] .* (α[i] - β)
    end
    rmul!(s, -1.0)
    return s
end

### DIIS

# damped fixed-point iteration u ← u + P (u_next - u), u_next = -(K L²/2) dVdu: simple mixing first, DIIS after
Base.@nospecializeinfer function _relax_diis!(u, @nospecialize(potential!), K, C, moire, mult; rtol = 1e-6,
                                              atol = 1e-14, max_iter = 300, max_iter_relax = 10, rtol_relax = 1e-2,
                                              atol_relax = 1e-14, β_simplemix = 1.0, restart = 20, maxdim = 20,
                                              show_trace = false, label = "")
    n, nf, L = size(u, 1), size(C, 1), moire.L
    P = damping!(zeros(nf, nf, n, 2), K, C, L, moire)
    mixer = MixerDIIS(length(u); maxdim)
    u_next, dVdu = similar(u), similar(u)
    E_V, converged, diis, k, iters = 0.0, false, false, 0, 0
    for iter in 1:(max_iter_relax + max_iter)
        iters = iter
        E_V = energy_value(potential!(dVdu, u))
        @. u_next = -K * L^2 / 2 * dVdu                     # fixed point u = u_next ⟺ ∂E/∂u = 0
        max_atol, max_rtol = get_error(u, u_next)
        isfinite(max_atol) || error("DIIS diverged at iteration $iter ($label)")
        show_trace && @printf("    iteration %4d   atol = %.4e   rtol = %.4e\n", iter, max_atol, max_rtol)
        converged = max_atol <= atol || max_rtol <= rtol
        converged && break
        diis = diis || iter > max_iter_relax || max_atol <= atol_relax || max_rtol <= rtol_relax
        if diis
            # DIIS (Pulay) mixing of the damped update
            k += 1
            damped_step!(u_next, u, u_next, P, 1)
            mix!(mod1(k, restart), vec(u), vec(u_next), mixer; β = β_simplemix)
        else
            # simple mixing of the damped update (brings a poor starting point close enough for DIIS)
            damped_step!(u, u, u_next, P, β_simplemix)
        end
    end
    converged || (E_V = energy_value(potential!(nothing, u)))   # the last evaluation was before the last update
    return elastic_energy(u, K, L, mult), E_V, converged, iters
end

### Checks

"""
    check_gradient(fg!, x; h = 1e-6, n = 5) -> largest relative error

Compares the gradient of `fg!(F, G, x)` (Optim's only_fg! convention) with central differences along `n` random unit
directions. Errors ≲ 1e-6 indicate a correct gradient; use a point `x` away from the minimum (reference).
"""
function check_gradient(fg!, x; h = 1e-6, n = 5)
    G = similar(x)
    fg!(1.0, G, x)
    err = 0.0
    for _ in 1:n
        d = normalize(randn(length(x)))
        fd = (fg!(1.0, nothing, x .+ h .* d) - fg!(1.0, nothing, x .- h .* d)) / 2h
        ad = dot(G, d)
        err = max(err, abs(fd - ad) / max(abs(fd), abs(ad), eps()))
    end
    return err
end
