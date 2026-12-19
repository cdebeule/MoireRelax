# A model of your own: the alternating-twist trilayer of trilayer.jl, written with two fields of your choice in place of
# the three layer displacements. The center of mass u1 + u2 + u3 does not move, and the fields
#     p = u1 - u3   and   m = u1 - 2u2 + u3
# make both the elastic energy and the harmonic model of the interfaces diagonal:
#     |u1|² + |u2|² + |u3|² = |p|²/2 + |m|²/6           (compliances 2 and 6 times those of one layer),
#     k |u1 - u2|² + k |u2 - u3|² = k (|p|² + |m|²)/2   (C = diagonal(k/2, k/2) for the interface stiffness k),
# while the disregistries are ϕ0 + (p + m)/2 at the lower interface and -ϕ0 + (p - m)/2 at the upper one. The script
# checks the gradient of the stacking energy, relaxes with both solvers, and compares with the three-field model.
# Run from the repository root with `julia -t auto --project=examples examples/custom_model.jl`.

using MoireRelax, Printf, Random

# graphene (Carr et al., Phys. Rev. B 98, 224102 (2018)), in meV per monolayer cell: the Lamé constants (λ + μ is the
# 2D bulk modulus, μ the shear modulus) and the stacking potential (Carr's coefficients halved, see the README)
const μ, λ = 47352.0, 69518.0 - 47352.0
const V = StackingPotential(4.064 / 2, -0.374 / 2, -0.095 / 2, 0, 0)

# the stacking energy of the two interfaces at the rigid disregistry ϕ0, and its gradients with respect to p and m
function V_pm(ϕ0, p, m)
    v12, d12 = V(ϕ0 + (p + m) / 2)
    v23, d23 = V(-ϕ0 + (p - m) / 2)
    return v12 + v23, (d12 + d23) / 2, (d12 - d23) / 2
end

# the same with the layer displacements u1, u2, u3 (trilayer.jl)
function V_123(ϕ0, u1, u2, u3)
    v12, d12 = V(ϕ0 + u1 - u2)
    v23, d23 = V(-ϕ0 + u2 - u3)
    return v12 + v23, d12, d23 - d12, -d23
end

# the largest relative error of the gradient of potential! against central differences (check_gradient, in Optim's
# fg!(F, G, x) convention): x holds the real and imaginary parts of the n × 2nf amplitudes, and each amplitude of a
# WorkspaceC3 stands for the three modes of its star (multiplicity)
function gradient_error(potential!, ws, n)
    ncol = 2ws.nf
    dVdu = zeros(ComplexF64, n, ncol)
    function fg!(F, G, x)
        u = reshape(reinterpret(ComplexF64, x), n, ncol)
        E = potential!(G === nothing ? nothing : dVdu, u)
        G === nothing || (G .= multiplicity(ws) .* reinterpret(Float64, vec(dVdu)))
        return E
    end
    return check_gradient(fg!, 1e-2 .* randn(Xoshiro(1), 2n * ncol))
end

function compare_models(θ; N_shell = 30)
    k = stiffness(V)
    # two fields: p and m
    ws = WorkspaceC3(N_shell, 2)
    moire = MoireGeometry(moire_matrix(θ), ws)
    K = [2layer_compliances(λ, μ) 6layer_compliances(λ, μ)]   # (dilation, rotation) of p, then of m
    C = [k/2 0; 0 k/2]
    potential!(dVdu, u) = stacking_energy!(V_pm, dVdu, u, moire, ws)
    @printf("largest relative error of the gradient: %.1e\n", gradient_error(potential!, ws, length(moire.g)))
    two = relax_moire(potential!, K, C, moire, ws; label = "p, m        LBFGS")
    diis = relax_moire(potential!, K, C, moire, ws; solver = :diis, label = "p, m        DIIS ")
    # three fields: u1, u2 and u3
    ws3 = WorkspaceC3(N_shell, 3)
    moire3 = MoireGeometry(moire_matrix(θ), ws3)
    potential3!(dVdu, u) = stacking_energy!(V_123, dVdu, u, moire3, ws3)
    three = relax_moire(potential3!, repeat(layer_compliances(λ, μ), 1, 3), chain_laplacian([k, k]), moire3, ws3;
                        label = "u1, u2, u3  LBFGS")
    E2, E3 = two.E_el + two.E_V, three.E_el + three.E_V
    @printf("E(p, m) - E(u1, u2, u3) = %.1e and E(DIIS) - E(LBFGS) = %.1e meV per monolayer cell\n", E2 - E3,
            diis.E_el + diis.E_V - E2)
end

compare_models(1.0)
