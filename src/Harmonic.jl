# The harmonic model of the interlayer coupling, which preconditions both solvers. Near its minimum, the stacking energy
# of the interface between the layers i and j is V ≈ V_min + k |u_i - u_j|²/2, so the interlayer energy is quadratic
# in the fields, with the Hessian C (coupling_laplacian). Together with the elastic energy, which is diagonal in the
# modes, it splits into a small nf × nf problem for each mode m and column type t (dilation or rotation):
# E = Σ u_mt† A_mt u_mt, with A_mt = diag(1/(K_t L²)) + C/|g_m|². The DIIS solver steps with the inverse of A (damping!),
# and LBFGS works in variables x in which A is the identity (precond). Derivation: reference, Harmonic model.

"""
    coupling_laplacian(nlayers, couplings)

The Hessian `C` of the harmonic interlayer energy with respect to the layer displacements, the weighted Laplacian of
the graph of layers: each coupling `(i, j, k)` adds k |u_i - u_j|²/2 to the energy, i.e. k to `C[i, i]` and `C[j, j]`
and -k to `C[i, j]` and `C[j, i]` (reference, Harmonic model).
"""
function coupling_laplacian(nlayers::Integer, couplings)
    C = zeros(nlayers, nlayers)
    for (i, j, k) in couplings
        C[i, i] += k
        C[j, j] += k
        C[i, j] -= k
        C[j, i] -= k
    end
    return C
end

"""
    chain_laplacian(k_nn, k_nnn = Float64[]; nnn_start)

`coupling_laplacian` of a stack of `length(k_nn) + 1` layers: `k_nn[l]` couples the layers l and l + 1, and `k_nnn[j]`
the next-nearest pair (s + j - 1, s + j + 1) with s = `nnn_start`, the lower layer of the first such pair (required
when `k_nnn` is not empty).
"""
function chain_laplacian(k_nn, k_nnn = Float64[]; nnn_start = nothing)
    nlayers = length(k_nn) + 1
    isempty(k_nnn) || nnn_start !== nothing ||
        throw(ArgumentError("chain_laplacian: give nnn_start, the lower layer of the first next-nearest pair"))
    s = something(nnn_start, 1)
    isempty(k_nnn) || s + length(k_nnn) + 1 <= nlayers ||
        throw(ArgumentError("chain_laplacian: next-nearest pairs beyond layer $nlayers"))
    pairs = [[(l, l + 1, k) for (l, k) in enumerate(k_nn)]; [(s + j - 1, s + j + 1, k) for (j, k) in enumerate(k_nnn)]]
    return coupling_laplacian(nlayers, pairs)
end

"""
    coupling_modes(K, C, t) -> (sK, Λ, Q)

The coupling modes of the column type `t` (1: dilation, 2: rotation): `sK` = √K_t, the square roots of the compliances
of the fields in the row `K`, and the eigendecomposition `sK .* C .* sK'` = Q Λ Qᵀ of the harmonic Hessian `C` in the
scaled variables (reference, Harmonic model).
"""
function coupling_modes(K, C, t)
    sK = sqrt.(K[t:2:end])
    Λ, Q = eigen(Symmetric(sK .* C .* sK'))
    return sK, Λ, Q
end

# the row of the mode m in an array that holds either one row for all modes (as K: 1 × 2nf) or one row per mode
# (n × 2nf); also used for the lists of decompositions built from K
@inline mode_row(A, m) = size(A, 1) == 1 ? 1 : m

# the coupling modes of the column type t: one decomposition if K is one row for all modes, else one per mode
coupling_modes_per_g(K, C, t, n) =
    size(K, 1) == 1 ? [coupling_modes(vec(K), C, t)] : [coupling_modes(K[m, :], C, t) for m in 1:n]

"""
    damping!(P, K, C, L, moire) -> P

Fills the damping matrices `P[:, :, m, t]` = (I + L²/|g_m|² diag(K_t) C)⁻¹ (nf × nf × n × 2) of the DIIS solver, for
which the damped step u + P (u_next - u) of the fixed point u_next = -(K L²/2) dVdu is the Newton step for harmonic
interfaces (reference, Harmonic model).
"""
function damping!(P, K, C, L, moire)
    nf = size(C, 1)
    for t in 1:2
        # V = √K_t Q and its inverse, once per decomposition (one for all modes when K is one row)
        modes = [(sK .* Q, Q' ./ sK', Λ) for (sK, Λ, Q) in coupling_modes_per_g(K, C, t, length(moire.invdotgg))]
        for m in eachindex(moire.invdotgg)
            V, Vinv, Λ = modes[mode_row(modes, m)]
            for b in 1:nf, a in 1:nf
                P[a, b, m, t] = sum(V[a, i] * Vinv[i, b] / (1 + L^2 * moire.invdotgg[m] * Λ[i]) for i in 1:nf)
            end
        end
    end
    return P
end

"""
    damped_step!(out, u, G, P, β) -> out

The damped step `out` = u + β P (G - u) for each mode and column type, with the damping matrices `P` of `damping!`;
`out` may be `u` or `G`.
"""
function damped_step!(out, u, G, P, β)
    nf = size(P, 1)
    r = zeros(eltype(u), nf)
    for t in 1:2, m in axes(u, 1)
        for b in 1:nf
            r[b] = G[m, 2b - 2 + t] - u[m, 2b - 2 + t]
        end
        for a in 1:nf
            out[m, 2a - 2 + t] = u[m, 2a - 2 + t] + β * sum(P[a, b, m, t] * r[b] for b in 1:nf)
        end
    end
    return out
end

"""
    precond(K, C, L, moire; mult = 1) -> (S, Sinv)

The change of variables u = S x of the LBFGS solver, such that the Hessian in x is the identity for harmonic
interfaces: `S[f, i, m, t]` for each mode m and column type t, and its inverse `Sinv[i, f, m, t]`; `mult` is the number
of modes that share each amplitude (reference, Harmonic model).
"""
function precond(K, C, L, moire; mult = 1)
    nf, n = size(C, 1), length(moire.invdotgg)
    S, Sinv = zeros(nf, nf, n, 2), zeros(nf, nf, n, 2)
    for t in 1:2
        modes = coupling_modes_per_g(K, C, t, n)
        for m in 1:n, i in 1:nf
            sK, Λ, Q = modes[mode_row(modes, m)]
            d = sqrt(mult * (2 / L^2 + 2Λ[i] * moire.invdotgg[m]))
            for f in 1:nf
                S[f, i, m, t] = sK[f] * Q[f, i] / d
                Sinv[i, f, m, t] = d * Q[f, i] / sK[f]
            end
        end
    end
    return S, Sinv
end

"""
    transform!(out, S, x; transpose = false) -> out

`out[m, 2f - 2 + t]` = Σ_i `S[f, i, m, t] x[m, 2i - 2 + t]` for the matrices `S` of `precond`, or with Sᵀ for
`transpose = true` (gradients: ∂E/∂x = Sᵀ ∂E/∂u); `out` must not alias `x`.
"""
transform!(out, S, x; transpose::Bool = false) = _transform!(out, S, x, Val(transpose))

function _transform!(out, S, x, ::Val{tr}) where {tr} # Val(transpose) makes the choice at compile time
    nf = size(S, 1)
    @inbounds for t in 1:2, m in axes(x, 1), f in 1:nf
        acc = zero(eltype(out))
        for i in 1:nf
            acc += (tr ? S[i, f, m, t] : S[f, i, m, t]) * x[m, 2i - 2 + t]
        end
        out[m, 2f - 2 + t] = acc
    end
    return out
end

# The change of variables and the elastic energy of the LBFGS objective (LBFGSObjective), each in one threaded pass
# over the modes. X is the solver's real vector x seen as the complex n × 2nf matrix of the variables (cplx).

# u = S x (as transform!), and the elastic energy mult Σ |u|²/(K L²) of u (as elastic_energy)
function sx_energy!(u, S, X, K, L, mult)
    nf = size(S, 1)
    E = 0.0
    @batch reduction = ((+, E),) for m in axes(u, 1)
        Em = 0.0
        @inbounds for t in 1:2, f in 1:nf
            acc = zero(eltype(u))
            for i in 1:nf
                acc += S[f, i, m, t] * X[m, 2i - 2 + t]
            end
            u[m, 2f - 2 + t] = acc
            Em += abs2(acc) / K[mode_row(K, m), 2f - 2 + t]
        end
        E += Em
    end
    return mult * E / L^2
end

# the gradient ∂E/∂x = Sᵀ ∂E/∂u, with ∂E/∂u = mult (2u/(K L²) + dVdu), into GX (the gradient seen as X is)
function gradient_x!(GX, S, u, dVdu, K, L, mult)
    nf = size(S, 1)
    @batch for m in axes(u, 1)
        @inbounds for t in 1:2, f in 1:nf
            acc = zero(eltype(u))
            for i in 1:nf
                c = 2i - 2 + t
                acc += S[i, f, m, t] * mult * (2u[m, c] / (K[mode_row(K, m), c] * L^2) + dVdu[m, c])
            end
            GX[m, 2f - 2 + t] = acc
        end
    end
    return GX
end
