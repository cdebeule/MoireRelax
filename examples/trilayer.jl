# Alternating-twist trilayer graphene (layers at +θ/2, -θ/2, +θ/2): relaxation of the three layer displacements.
# Run from the repository root with `julia -t auto --project=examples examples/trilayer.jl`. The energies and the
# largest displacement of each layer are printed and written to output/trilayer.txt, and a map of the displacements of
# the three layers to output/trilayer_<θ>.png.

using MoireRelax, Printf, CairoMakie

# graphene (Carr et al., Phys. Rev. B 98, 224102 (2018)), in meV per monolayer cell: the Lamé constants (λ + μ is the
# 2D bulk modulus, μ the shear modulus) and the stacking potential (Carr's coefficients halved, see the README)
const μ, λ = 47352.0, 69518.0 - 47352.0
const V = StackingPotential(4.064 / 2, -0.374 / 2, -0.095 / 2, 0, 0)

function relax_trilayer(θ; N_shell = 30, solver = :lbfgs)
    nf = 3                                              # the fields are the layer displacements u1, u2, u3
    ws = WorkspaceC3(N_shell, nf)
    moire = MoireGeometry(moire_matrix(θ), ws)
    K = repeat(layer_compliances(λ, μ), 1, nf)          # compliances (dilation, rotation) of each layer
    k = stiffness(V)                                    # interface stiffness at the minimum of V
    C = chain_laplacian([k, k])                         # harmonic coupling of the two interfaces (1, 2) and (2, 3)
    # local stacking energy: the disregistry is ϕ0 + u1 - u2 at the lower interface and -ϕ0 + u2 - u3 at the upper one
    function V3(ϕ0, u1, u2, u3)
        v12, d12 = V(ϕ0 + u1 - u2)
        v23, d23 = V(-ϕ0 + u2 - u3)
        return v12 + v23, d12, d23 - d12, -d23          # V, ∂V/∂u1, ∂V/∂u2, ∂V/∂u3
    end
    potential!(dVdu, u) = stacking_energy!(V3, dVdu, u, moire, ws)
    u, E_el, E_V, converged = relax_moire(potential!, K, C, moire, ws; solver, label = @sprintf("θ = %.2f°", θ))
    D = to_grid!(ws, u, moire)                          # u_x + i u_y of each layer on the grid (units of a)
    return u, E_el, E_V, [maximum(abs, view(D, :, :, f)) for f in 1:nf]
end

# the displacement u_x + i u_y (units a) of each layer of the solution u at the angle θ, at the Cartesian points
# xs × ys (units of the moiré period L)
function layer_fields(θ, u, xs, ys; N_shell = 30)
    ws = WorkspaceC3(N_shell, 3, 192)                   # the same modes on a finer grid, for smooth maps
    moire = MoireGeometry(moire_matrix(θ), ws)
    D = to_grid!(ws, u, moire)
    return [grid_to_points(D[:, :, f], ws, moire, xs, ys) for f in 1:3]
end

θ = 1.0
u, E_el, E_V, umax = relax_trilayer(θ)
@printf("    largest displacement of each layer: %.4f, %.4f, %.4f a\n", umax...)
@printf("    the outer layers move alike, the middle one %.2f times as far (the center of mass stays put)\n",
        umax[2] / umax[1])
file = joinpath(mkpath("output"), "trilayer.txt")
open(file, "w") do io
    println(io, "# theta = 1 deg: E_el E_V (meV per monolayer cell), largest displacement of layers 1 2 3 (a)")
    println(io, join((E_el, E_V, umax...), " "))
end
println("data saved as ", file)

### Figure: the displacement of each layer, on one color scale

xs = ys = range(-1.1, 1.1, 221)
uxy = layer_fields(θ, u, xs, ys)
umax_all = maximum(maximum(abs, f) for f in uxy)
fig = Figure(size = (1500, 520), fontsize = 16)
lim = (-1.1, 1.1, -1.1, 1.1)
labels = (xlabelsize = 21, ylabelsize = 21, xticklabelsize = 17, yticklabelsize = 17, titlesize = 20)
sub = 5:8:length(xs)                                    # arrows on a coarse subgrid, the longest 0.07 L
for f in 1:3
    ax = Axis(fig[1, f]; title = L"layer %$f, $\mathbf{u}_%$f$", xlabel = L"x / L", ylabel = L"y / L", limits = lim,
              ylabelvisible = f == 1, yticklabelsvisible = f == 1, labels...)
    heatmap!(ax, xs, ys, abs.(uxy[f]); colormap = :magma, colorrange = (0, umax_all))
    arrows2d!(ax, xs[sub], ys[sub], real.(uxy[f][sub, sub]), imag.(uxy[f][sub, sub]); align = :center,
              lengthscale = 0.07 / umax_all, minshaftlength = 0, shaftwidth = 1.5, tipwidth = 5, tiplength = 6,
              color = :black)
end
Colorbar(fig[1, 4]; colormap = :magma, limits = (0, umax_all), label = L"$|\mathbf{u}_l|$ ($a$)", labelsize = 21,
         ticklabelsize = 17)
for c in 1:3
    colsize!(fig.layout, c, Aspect(1, 1.0))
end
θstr = @sprintf("%g", θ)
Label(fig[0, 1:4], L"alternating-twist trilayer graphene, $\theta = %$θstr^\circ$"; fontsize = 22, tellwidth = false)
resize_to_layout!(fig)
file = joinpath("output", @sprintf("trilayer_%.2f.png", θ))
save(file, fig; px_per_unit = 2)
println("figure saved as ", file)
