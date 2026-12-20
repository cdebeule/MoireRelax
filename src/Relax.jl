# relax_moire minimizes the elastic plus stacking energy over the mode amplitudes, by LBFGS (minimize_lbfgs) or by a
# damped fixed-point iteration with DIIS; both solvers are preconditioned by the harmonic model (Harmonic.jl)

"""
    elastic_energy(u, K, L, mult = 1)

The elastic energy ``\\mathrm{mult} \\sum |u|^2 / (K L^2)`` (meV per monolayer cell) of the mode amplitudes `u`: `K`
holds the compliances of the columns, as one row for all modes (1 × 2nf) or one row per mode (n × 2nf), `L` is the
moiré length and `mult` the number of modes that share each amplitude (`multiplicity(ws)`).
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

Minimizes the energy E = E_el + E_V over the mode amplitudes `u` (n × 2nf, the columns u_para and u_perp of each
field), where

- E_el = mult Σ |u|²/(K L²) is the elastic energy (`elastic_energy`), with the compliances `K` of the columns;
- E_V = `potential!(dVdu, u)` is the model's stacking energy ⟨V⟩, usually from `stacking_energy!`; unless
  `dVdu === nothing`, `potential!` also fills `dVdu` with its gradient, ∂⟨V⟩/∂(Re u) + i ∂⟨V⟩/∂(Im u), per mode.

`C` is the Hessian of the harmonic interlayer energy with respect to the fields (nf × nf), which preconditions both
solvers. `moire` must be on the modes of `ws` (`MoireGeometry(M, ws)`). The relaxation starts from `u0`, or from zero
if it is empty; `u0` may come from fewer shells, since its rows are taken in order, so a solution of a workspace of the
other kind (with or without C3) or of another supercell goes through `transfer_modes` first. With `verbose`, each call
prints one line with `label`, the solver, the iterations and the energies. The result is a named tuple, which also
unpacks as `u, E_el, E_V, converged = relax_moire(...)`.

The keywords of the solvers and their defaults (reference, Solvers):

  - `solver = :lbfgs`: `rtol = 1e-6`, `atol = nothing`, `max_iter = 300`, `m = 5`; further keywords go to
    `Optim.Options` (`minimize_lbfgs`)
  - `solver = :diis`: `rtol = 1e-6`, `atol = 1e-14`, `max_iter = 300`, `max_iter_relax = 10`, `rtol_relax = 1e-2`,
    `atol_relax = 1e-14`, `β_simplemix = 1`, `restart = 20`, `maxdim = 20`, `show_trace = false`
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
    # The solvers are called through invokelatest, a call that the compiler does not follow when it compiles
    # relax_moire, so that only the solver in use is compiled (reference, Precompilation)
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

# LBFGS in the variables x of the harmonic model (precond), u = S x, in which the Hessian is close to the identity;
# converged means that the gradient met the tolerance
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

# The real vector x of the solver as the complex n × ncol matrix of the variables: x holds their real and imaginary
# parts in turn, so that x[2k - 1] and x[2k] are element k of the matrix
cplx(x, n, ncol) = reshape(reinterpret(ComplexF64, x), n, ncol)

# The energy of _relax_lbfgs! as a function of x, E(x) = E_el + E_V at u = S x, with its gradient G = ∂E/∂x, as
# fg!(F, G, x) (Optim's only_fg! convention: returns E, and fills G unless G === nothing)
struct LBFGSObjective{TU,TS,TK}
    potential!::Any # of type Any, so that the solver is compiled once for all models (reference, Precompilation)
    u::TU
    dVdu::TU
    S::TS
    K::TK
    L::Float64
    mult::Int
end

function (o::LBFGSObjective)(F, G, x)
    (; u, dVdu, S, K, L, mult) = o
    n, ncol = size(u)
    E_el = sx_energy!(u, S, cplx(x, n, ncol), K, L, mult)          # u = S x and its elastic energy
    E_V = energy_value(o.potential!(G === nothing ? nothing : dVdu, u))
    G === nothing || gradient_x!(cplx(G, n, ncol), S, u, dVdu, K, L, mult)   # ∂E/∂x = Sᵀ ∂E/∂u
    return E_el + E_V
end

"""
    minimize_lbfgs(fg!, x0; rtol = 1e-6, atol = nothing, max_iter = 300, m = 5, kwargs...) -> LBFGSResult

Minimizes the function given by `fg!(F, G, x)` by LBFGS, from `x0`. `fg!` returns the value at `x` and, unless
`G === nothing`, writes the gradient into `G` (Optim's `only_fg!` convention). The variables should be scaled such that
the Hessian is close to the identity, as those of `precond` are. The iterations stop when the largest component of
the gradient is at most `atol`, or, by default, `rtol` times the size of the solution, estimated from the first
evaluation as the largest component of ``x_0 - \\partial E/\\partial x(x_0)`` (the Newton step for a unit Hessian).
`m` is the number of past steps that LBFGS keeps.

The iterations are those of Optim's `LBFGS(; m)` with its default settings, the same to the last bit, but run by a
loop of this package, which is faster because it does not copy and compare the vectors as often as Optim does. It
returns an `LBFGSResult`. Further keywords go to `Optim.Options` (e.g. `show_trace = true`): Optim then runs the
iterations itself and returns its own result, which Optim's accessors (`Optim.minimizer(res)`, …) read as they read an
`LBFGSResult`.
"""
function minimize_lbfgs(fg!, x0; rtol = 1e-6, atol = nothing, max_iter = 300, m = 5, kwargs...)
    G0 = similar(x0)
    F0 = fg!(0.0, G0, x0)
    g_tol = something(atol, rtol * max(maximum(abs, x0 .- G0), eps()))
    isempty(kwargs) || return optimize(only_fg!(fg!), x0, LBFGS(; m), Optim.Options(; g_tol, iterations = max_iter,
                                                                                   kwargs...))
    return lbfgs(fg!, x0, F0, G0; g_tol, m, max_iter)
end

"""
    LBFGSResult

The result of `minimize_lbfgs`, with the fields

- `minimizer`, `minimum`: the last point and the value there
- `iterations`, `f_calls`: the iterations, and the evaluations of `fg!` (the one at `x0` included)
- `g_converged`: whether the largest component of the gradient met the tolerance; `g_residual`: that component
- `x_converged`, `f_converged`: whether the last step left the point or the value unchanged
- `ls_success`: false if the line search failed (or the function was not finite at a new point)

Optim's accessors work on it: `Optim.minimizer(res)`, `Optim.minimum(res)`, `Optim.iterations(res)`,
`Optim.f_calls(res)`, `Optim.g_converged(res)`, and `Optim.converged(res)`, which is true if any of the three tests
passed.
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

# LBFGS from x0, where fg! has the value F0 and the gradient G0, with the steps and rules of Optim's LBFGS(; m)
# (Nocedal & Wright, Numerical Optimization, Algorithm 7.5). Each iteration takes the direction d = -H g from the
# history of the last m steps and changes of the gradient (twoloop!), then the step along d from Hager and Zhang's line
# search, which starts from the step 1, and stores the new step in the history. The history starts again (k = 1, the
# step along -g) when d does not go downhill or the line search fails, and after a step with sᵀy = 0. The iterations
# stop when max |g| ≤ g_tol (converged), when a step leaves x unchanged or two steps in a row leave f unchanged, when
# the line search fails twice in one iteration, or after max_iter iterations.
function lbfgs(fg!::F, x0, F0, G0; g_tol, m, max_iter) where {F}
    x, g, f = Vector{Float64}(x0), Vector{Float64}(G0), Float64(F0)
    d = similar(x)                                          # the search direction
    S, Y = [zeros(length(x)) for _ in 1:m], [zeros(length(x)) for _ in 1:m]   # past steps, changes of the gradient
    ρ, α = zeros(m), zeros(m)                               # 1/(sᵀy) of each pair, and the two-loop's coefficients
    line = LBFGSLine(fg!, x, d, similar(x), similar(x), NaN, NaN, 1)
    ls = LineSearches.HagerZhang()
    gmax = maximum(abs, g)                                  # the largest component of the gradient
    converged, x_same, f_same = gmax <= g_tol, false, 0     # f_same: the steps in a row that left f unchanged
    finite, ls_success = isfinite(f) && isfinite(gmax), true
    k, iterations = 0, 0    # k: the pairs stored since the history last started, plus one (Optim's pseudo-iteration)
    while !(converged || x_same || f_same > 1) && finite && iterations < max_iter
        iterations += 1
        k += 1
        twoloop!(d, g, ρ, S, Y, m, k, α)
        slope = dot(g, d)
        if slope >= 0                                       # d does not go downhill: start again along -g
            k = 1
            @. d = -g
            slope = dot(g, d)
        end
        a, ls_success = line_search!(ls, line, x, f, slope)
        if !ls_success                                      # the line search failed: start again along -g, once
            k = 1
            @. d = -g
            a, ls_success = line_search!(ls, line, x, f, dot(g, d))
        end
        ls_success || break
        line.a == a || evaluate!(line, a, true)             # the new point x + a d, with its value and gradient
        # the new pair of the history, in the slot of this iteration, and the largest step and gradient component
        i = mod1(k, m)
        Δx, gmax = step_history!(S[i], Y[i], line.xn, x, line.gn, g)
        finite = isfinite(line.fn) && isfinite(gmax) && isfinite(Δx)
        if !finite
            @warn "minimize_lbfgs stopped: the function or its gradient is not finite at the new point"
            ls_success = false
            break
        end
        r = 1 / dot(S[i], Y[i])
        isinf(r) ? (k = 0) : (ρ[i] = r)                     # sᵀy = 0: the history starts again
        f_same = line.fn == f ? f_same + 1 : 0
        x, line.xn = line.xn, x                             # the new point becomes x (the buffers are swapped)
        g, line.gn = line.gn, g
        f = line.fn
        x_same = Δx == 0
        converged = gmax <= g_tol
    end
    return LBFGSResult(x, f, iterations, line.calls, x_same, f_same > 0, converged, gmax, ls_success)
end

# fg! along the line x + a d of one iteration, for the line search. It keeps its last evaluation: the point
# xn = x + a d, computed as LineSearches computes it, the value fn and, when it was computed, the gradient gn, with its
# step a (NaN when the last evaluation had no gradient). The step that the line search accepts is usually the last one
# it tried, which then need not be evaluated again
mutable struct LBFGSLine{F}
    fg!::F
    x::Vector{Float64}
    d::Vector{Float64}
    xn::Vector{Float64}
    gn::Vector{Float64}
    a::Float64
    fn::Float64
    calls::Int              # the evaluations of fg!, the one at x0 included
end

function evaluate!(line::LBFGSLine, a, gradient::Bool)
    line.xn .= muladd.(a, line.d, line.x)
    line.fn = Float64(line.fg!(0.0, gradient ? line.gn : nothing, line.xn))
    line.a = gradient ? a : NaN
    line.calls += 1
    return line.fn
end

# Hager and Zhang's line search along d from x, where the value is f and the derivative along d is slope, from the
# step 1, as in Optim's LBFGS; returns the step and whether the search succeeded (no error, and a positive step)
function line_search!(ls, line::LBFGSLine, x, f, slope)
    line.x, line.a = x, NaN
    value(a) = evaluate!(line, a, false)
    derivative(a) = (evaluate!(line, a, true); dot(line.gn, line.d))
    value_derivative(a) = (evaluate!(line, a, true); (line.fn, dot(line.gn, line.d)))
    a = try
        first(ls(value, derivative, value_derivative, 1.0, f, slope))
    catch err
        err isa LineSearches.LineSearchException || rethrow()
        return 0.0, false
    end
    return a, a > 0
end

# the new pair of the history, the step Si = xn - x and the change of the gradient Yi = gn - g, and in the same pass
# the largest component of the step and of the new gradient (NaN if any component is NaN)
function step_history!(Si, Yi, xn, x, gn, g)
    Δx, gmax = 0.0, 0.0
    @inbounds @simd ivdep for j in eachindex(Si, Yi, xn, x, gn, g)
        Si[j] = xn[j] - x[j]
        Yi[j] = gn[j] - g[j]
        Δx = max(Δx, abs(Si[j]))
        gmax = max(gmax, abs(gn[j]))
    end
    return Δx, gmax
end

# The LBFGS direction d = -H g, by the two-loop recursion over the pairs (S, Y) stored since the history last started,
# with the initial inverse Hessian sᵀy/yᵀy I of the newest pair (Nocedal & Wright, Eq. 7.20); the pairs are in the slots
# mod1(j, m) for j in max(1, k - m):k-1. The same arithmetic as Optim's twoloop!
function twoloop!(d, g, ρ, S, Y, m, k, α)
    copyto!(d, g)
    pairs = max(1, k - m):k-1
    for j in reverse(pairs)
        i = mod1(j, m)
        α[i] = ρ[i] * dot(S[i], d)
        d .-= α[i] .* Y[i]
    end
    if k > 1
        i = mod1(k - 1, m)
        d .*= dot(S[i], Y[i]) / sum(abs2, Y[i])
    end
    for j in pairs
        i = mod1(j, m)
        β = ρ[i] * dot(Y[i], d)
        d .+= S[i] .* (α[i] - β)
    end
    d .*= -1
    return d
end

### DIIS

# The damped fixed-point iteration u ← u + P (u_next - u), with u_next = -(K L²/2) dVdu, whose fixed point is the
# minimum, and P the damping of the harmonic model (damping!): simple mixing first, to bring a poor starting point close
# to the solution, then DIIS (Pulay) mixing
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
        @. u_next = -K * L^2 / 2 * dVdu                     # u = u_next ⟺ ∂E/∂u = 0
        max_atol, max_rtol = get_error(u, u_next)
        isfinite(max_atol) || error("DIIS diverged at iteration $iter ($label)")
        show_trace && @printf("    iteration %4d   atol = %.4e   rtol = %.4e\n", iter, max_atol, max_rtol)
        converged = max_atol <= atol || max_rtol <= rtol
        converged && break
        diis = diis || iter > max_iter_relax || max_atol <= atol_relax || max_rtol <= rtol_relax
        if diis
            k += 1
            damped_step!(u_next, u, u_next, P, 1)
            mix!(mod1(k, restart), vec(u), vec(u_next), mixer; β = β_simplemix)
        else
            damped_step!(u, u, u_next, P, β_simplemix)
        end
    end
    converged || (E_V = energy_value(potential!(nothing, u)))   # the last evaluation was before the last update
    return elastic_energy(u, K, L, mult), E_V, converged, iters
end

### Checks

"""
    check_gradient(fg!, x; h = 1e-6, n = 5) -> largest relative error

Compares the gradient of `fg!(F, G, x)` (Optim's `only_fg!` convention: returns the value, and fills `G` unless
`G === nothing`) with central differences along `n` random unit directions, and returns the largest relative error.
Errors of about 1e-6 or less indicate a correct gradient. Use a point `x` away from the minimum, where the gradient
is not close to zero.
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
