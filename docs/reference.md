# MoireRelax: reference

MoireRelax relaxes the in-plane displacements of the layers of a moiré of monolayers with hexagonal symmetry
(graphene, hBN, transition-metal dichalcogenides, …): it minimizes their elastic energy plus the stacking energy of
the interfaces, by LBFGS or DIIS. The relaxation is computed on one moiré cell with periodic boundary conditions, or
on a supercell of several moiré cells ([Supercells](#supercells)), in which the relaxation can break the moiré
translations: the displacements are expanded in the reciprocal vectors of the cell, and the stacking energy is
evaluated on a real-space grid of the cell (FFTs). It handles any number of layers and interfaces (bilayers,
trilayers, stacks), with or without C3 symmetry. The method is described in
[Refs. 1 and 2](../README.md#references).

This document is the reference of the package: its conventions, the method behind each part and every function. The
comments in the code are kept to one line; the longer explanations are collected here. The equations are LaTeX, which
GitHub typesets. For the installation and a first example, see the [README](../README.md).

**Contents:** [Usage](#usage) · [Files](#files) · [Conventions](#conventions) ·
[Geometry and stacking potential](#geometry-and-stacking-potential) · [Workspaces](#workspaces) ·
[Supercells](#supercells) · [Harmonic model](#harmonic-model-of-the-interlayer-coupling) · [Solvers](#solvers) ·
[Precompilation](#precompilation) · [Building on MoireRelax](#building-on-moirerelax)

## Usage

Scripts load the package with `using MoireRelax`. Start Julia with threads (`julia -t auto`, or `-t 8`): the threads
share out the grid points of the stacking energy and the modes of the transforms (`stacking_energy!`), and the FFTs of
grids of at least 180 points per direction use up to 8 of them ([Workspaces](#workspaces)). In a container or a
sandbox that lets a process use fewer CPUs than the computer has, start Julia with that many threads: more threads than
CPUs slow the evaluation down.

The times in this document were measured on one desktop computer, the test computer: an AMD Ryzen 9 9950X3D (16 cores,
32 hardware threads) under Linux, with Julia 1.13.4 and 8 threads unless stated otherwise.

Put the work of a script in functions, as the examples do: Julia compiles a function for the types of its arguments,
while code at the top level of a script works with global variables of unknown type. The stacking energy of the README
example is evaluated as fast at the top level as in a function with `Interface(V)` of a `StackingPotential`, which
stores its coefficients with a concrete type, but took 5.7 times as long (on one thread) with a closure over a global
vector of coefficients, `(ϕ0, w) -> VdV_fast(ϕ0 + w, P...)`.

At the first `using MoireRelax` (and again after a change of its files), Julia compiles the package, about 7 s on the
test computer, with a workload that runs the solvers ([Precompilation](#precompilation)). Later runs load the
compiled code: `using MoireRelax` takes about 0.3 s, and the first call of the README example about 0.1 s, nearly all
of it compiling the script's own function, since the workload has compiled the solvers and the stacking energy of an
`Interface`; a `potential!` of another form is compiled at its first
call in each run, which takes a few tenths of a second. In an interactive session, `using Revise` before `using
MoireRelax` applies changes of the files without restarting Julia.

### Example

A twisted bilayer, relaxed with C3 symmetry, as in the README; `examples/bilayer.jl` relaxes a few angles with one
workspace and draws the relaxed moiré, and `examples/trilayer.jl` relaxes the three layers of an alternating-twist
trilayer:

```julia
using MoireRelax

# relaxation of a twisted bilayer of two equal layers at the angle θ (degrees), with C3 symmetry
function relax_bilayer(θ, μ, λ, V; N_shell = 30, solver = :lbfgs)
    ws = WorkspaceC3(N_shell, 1)                    # one field: the relative displacement u = u1 - u2
    moire = MoireGeometry(moire_matrix(θ), ws)
    K = 2layer_compliances(λ, μ)                    # compliances of u1 - u2 (the two layers in series)
    C = fill(stiffness(V), 1, 1)                    # Hessian of the harmonic interlayer energy
    potential!(dVdu, u) = stacking_energy!(Interface(V), dVdu, u, moire, ws)
    return relax_moire(potential!, K, C, moire, ws; solver)
end

# graphene (Carr et al., Phys. Rev. B 98, 224102 (2018)): Lamé constants μ, λ and stacking potential (meV/cell)
V = StackingPotential(4.064 / 2, -0.374 / 2, -0.095 / 2, 0, 0)
u, E_el, E_V, converged = relax_bilayer(1.0, 47352, 69518 - 47352, V)
```

`u` holds the mode amplitudes ([Conventions](#conventions)); `to_grid!(ws, u, moire)` gives the displacement field on
the grid of the moiré cell, and `grid_to_points` brings it, or anything computed from it, to Cartesian points for plots
([Real-space fields](#real-space-fields)).

## Files

| File | Contents |
|---|---|
| `src/MoireRelax.jl` | the module: its dependencies and exports, the internals declared public ([Building on MoireRelax](#building-on-moirerelax)), and the files below, in this order |
| `src/Lattice.jl` | the lattice (`Lattice`, `Hexagonal`, `lattice_vectors`, `reciprocal_vectors`, `cell_area`, shells of reciprocal vectors) |
| `src/Geometry.jl` | the moiré geometry (`MoireGeometry`, `moire_matrix`, `twist_angle`, `cell_coordinates`, `rigid_disregistry`) |
| `src/Potential.jl` | the D3 stacking potential (`VdV_fast`, `StackingPotential`, `Interface`, `hessian`, `curvature`, `minimum_stacking`, `stiffness`) |
| `src/Supercells.jl` | the modes, grid and rigid disregistry of a cell of the lattice (`supercell_wavevectors`, `cell_modes`, `grid_index`, `cell_disregistry`), on which both workspaces are built; `transfer_modes`, `moire_periodic`, `supercell_fraction` |
| `src/Workspaces.jl` | `Workspace` (also for supercells) and `WorkspaceC3`: the modes, the real-space grid of the cell and the FFTs between them (`to_grid!`, `from_grid!`, `scalar_to_grid!`); C3 orbits (`grid_orbits`); the stacking energy on the grid (`stacking_energy!`); interpolation of grid fields to points (`grid_to_points`) |
| `src/Harmonic.jl` | the harmonic model of the interlayer coupling: coupling matrices (`coupling_laplacian`, `chain_laplacian`), DIIS damping (`damping!`, `damped_step!`), LBFGS change of variables (`precond`, `transform!`) |
| `src/DIIS.jl` | DIIS (Pulay) mixing: `MixerDIIS`, `mix!`, `get_error` |
| `src/Relax.jl` | `relax_moire`: minimization of the elastic plus stacking energy by LBFGS or DIIS; `elastic_energy`, `layer_compliances`, `minimize_lbfgs` (and its result `LBFGSResult`), `check_gradient` |
| `src/Utilities.jl` | utilities for scripts (`extrapolate`, `print_params`, `coef_rows`, `field_synthesizer`) |
| `src/Precompile.jl` | the workload run while the package is precompiled |
| `Project.toml` | name, identifier (UUID) and dependencies of the package |
| `CHANGELOG.md` | the changes of each version |
| `CITATION.cff` | how to cite the package (GitHub shows it as BibTeX under "Cite this repository") |
| `.github/workflows/` | `CI.yml`: the tests on Julia 1.10 and the current release, on Linux, macOS and Windows; `Examples.yml`: the examples |
| `examples/*.jl` | `readme.jl`: the example of the README; `bilayer.jl`: a twisted bilayer at a few angles with a figure of the relaxed moiré (CairoMakie); `bilayer_sweep.jl`: the same swept from 2° to 0.01°, with the shells following the angle, and the Fourier components of the relaxation and the energies against the angle; `trilayer.jl`: an alternating-twist trilayer relaxed layer by layer; `custom_model.jl`: the same trilayer in two fields of one's own choice, with a check of the gradient and both solvers; `supercell.jl`: the stability of the relaxed moiré on a supercell of three moiré cells; `heterobilayer.jl`: graphene on hBN, with a lattice mismatch, from 2° down to no twist; `trilayer_field.jl`: a twisted trilayer (θ, −nθ) of R-stacked MoS2 in a perpendicular field, with its polarization and the sliding of the outer layers, and figures of its local energies and polarization, of the net polarization against the field and of the sliding (`examples/README.md` describes it). `examples/Project.toml` is their environment (CairoMakie, and JLD2 for `trilayer_field.jl`), and they write their figures and data to `output/` |
| `docs/reference.md` | this document |
| `test/runtests.jl` | the tests: the invariants of the method (gradients against finite differences, C3 against no symmetry, LBFGS against DIIS, a supercell against the moiré cell, the D3 potential against its Fourier series and analytic Hessian, `sincos2pi` against BigFloat, the chunked grid loops against a plain loop, the LBFGS of `minimize_lbfgs` against Optim's), the argument checks, reference energies, and the code-quality checks of Aqua.jl; run by `Pkg.test()` and, on GitHub, by the CI workflow on Linux, macOS and Windows |

## Conventions

- lengths in $a$ (the lattice constant, or the mean one of two materials), energies in meV per monolayer cell
- the cell: the relaxation is periodic with the moiré cell (or with a supercell of it), so the displacement fields are
  Fourier series in the reciprocal vectors of the cell, cut off at `N_shell` shells, and all averages
  $\langle \cdot \rangle$ are over the cell; energies are given per monolayer cell, so they compare between cells
- the lattice: the monolayer lattice is a type (`Lattice`) that the workspace carries (`ws.lattice`), and everything
  that depends on it, the lattice and reciprocal vectors (`lattice_vectors`, `reciprocal_vectors`), the cell area
  (`cell_area`), the shells of the reciprocal vectors and the rotation of `WorkspaceC3`, asks the lattice; the rest of
  the package works per mode and per grid point. `Hexagonal()`, the default, is the lattice of graphene, hBN and the
  transition-metal dichalcogenides, and the only one provided; the D3 stacking potential below is written in its
  reciprocal vectors
- displacements and moiré wavevectors in complex notation $v = v_x + i v_y$, with $g$ in units $1/L$; the lattice
  vectors and the disregistry $\phi$ are real 2-vectors (`SVector{2}`)
- fields: the $n_f$ displacement fields $u_f$ ($f = 1, \dots, n_f$) that the solver relaxes: the layer displacements of
  a stack, or the combinations of them that the stacking energy depends on, e.g. $u = u_1 - u_2$ (bilayer) or
  $u_1 - u_3$ and $u_1 - 2u_2 + u_3$ (trilayer of identical layers). The fields are Eulerian: $r$ is the position after
  the relaxation, because the stacking energy compares the layers at the same position. As functions of the position
  before the relaxation (Lagrangian fields), the layer displacements differ at second order, and $u_1 - u_2$ of two
  identical layers only at third order. The elastic energy must be diagonal in the fields:
  $E_\mathrm{el} = \sum |u|^2/(K L^2)$ with one compliance $K$ per column (a layer: $1/(\lambda + 2\mu)$ and $1/\mu$;
  $u_1 - u_2$: the sum of the two layers' compliances)
- compliances `K`: one row for all modes ($1 \times 2n_f$), or one row per mode ($n \times 2n_f$, e.g. for an
  effective bilayer)
- amplitudes: $u_\parallel$ and $u_\perp$ (`u_para`, `u_perp` in the code) are the dilation and the rotation,

  $$u_f(r) = \sum_g u_{f,g} e^{i g \cdot r}, \qquad u_{f,g} = -i \frac{g}{|g|^2} (u_\parallel + i u_\perp),$$

  such that $u_\parallel = L (\nabla \cdot u_f)_g$ and $u_\perp = L (\hat z \cdot \nabla \times u_f)_g$
- columns $2f - 1$ and $2f$ of `u` hold $u_\parallel$ and $u_\perp$ of field $f$, one row per mode
- one representative $g_m$ per pair $\pm g$; the amplitudes at $-g_m$ are the complex conjugates (real fields)

## Geometry and stacking potential

The lattice vectors of `Hexagonal()` are $a_1 = (-1/2, \sqrt{3}/2)$ and $a_2 = (-1, 0)$ (zigzag along $x$), and its
reciprocal vectors $b_1 = (0, 4\pi/\sqrt{3})$ and $b_2 = (-2\pi, -2\pi/\sqrt{3})$, with
$b_i \cdot a_j = 2\pi \delta_{ij}$ (`lattice_vectors`, `reciprocal_vectors`; also the constants `a1`, `a2`, `b1`, `b2`);
the area of the cell is $A_\mathrm{cell} = \sqrt{3}/2$ (`cell_area`, `Acell`). The lattice also defines the shells of
its reciprocal vectors, shell $s$ having $\max(|n_1|, |n_2|, |n_1 - n_2|) = s$ (`shell`), their list by shell
(`cell_wavevectors`), and the rotation by $2\pi/3$ in the basis $a_1, a_2$ (`rotation`; `reciprocal_rotation` in the
basis $b_1, b_2$).

The moiré follows from the relative deformation $M$ of two layers: the rigid disregistry is $\phi_0 = M r$. For a twist
$\theta$ and an isotropic lattice mismatch $\epsilon_0$ (`moire_matrix(θ, ϵ0)`, angles in degrees),

$$M = \Big(1 + \frac{\epsilon_0}{2}\Big) R(\theta/2) - \Big(1 - \frac{\epsilon_0}{2}\Big) R(-\theta/2),$$

and `twist_angle(M)` reads $\theta$ from the antisymmetric part of $M$. `MoireGeometry(M, ws)` holds the moiré length
$L$, the mean length of the moiré lattice vectors $M^{-1} a_1$ and $M^{-1} a_2$, the moiré reciprocal vectors
$g = L M^\mathsf{T} b$ of the modes of `ws` (units $1/L$), such that $g \cdot r = b \cdot \phi_0$ for $r$ in units $L$,
and the matrix `G` of the moiré reciprocal lattice vectors $g_i = L M^\mathsf{T} b_i$ (columns), so that the mode
$(n_1, n_2)$ has $g = n_1 g_1 + n_2 g_2$, and the `lattice` of the workspace. From them,
`cell_coordinates(moire, r)` gives the coordinates $s = G^\mathsf{T} r / 2\pi$ of a point $r$ (units $L$) in the moiré
cell, with $\phi_0 = s_1 a_1 + s_2 a_2$ (the grid of a workspace is at $s_i = (k - 1)/N_i$), and
`rigid_disregistry(moire, r)` the disregistry $\phi_0$ itself.

The stacking potential of an interface has the D3 form, with $x_i = b_i \cdot \phi$:

$$\begin{aligned} V(\phi) = {} & 2 c_1 \big[\cos x_1 + \cos x_2 + \cos(x_1 + x_2)\big] - 2 p_1 \big[\sin x_1 + \sin x_2 - \sin(x_1 + x_2)\big] \\ & + 2 c_2 \big[\cos(x_1 + 2 x_2) + \cos(2 x_1 + x_2) + \cos(x_1 - x_2)\big] \\ & + 2 c_3 \big[\cos 2 x_1 + \cos 2 x_2 + \cos(2 x_1 + 2 x_2)\big] - 2 p_3 \big[\sin 2 x_1 + \sin 2 x_2 - \sin(2 x_1 + 2 x_2)\big], \end{aligned}$$

with the coefficients `Vg = [c1, c2, c3, p1, p3]`: $c_1 = \operatorname{Re} V_1$, $c_2 = V_2$,
$c_3 = \operatorname{Re} V_3$, $p_1 = \operatorname{Im} V_1$, $p_3 = \operatorname{Im} V_3$ (meV/cell).

- `VdV_fast(ϕ, c1, c2, c3, p1, p3)`: $V$ and its gradient at $\phi$; pass the coefficients as a static vector `P`
  (`VdV_fast(ϕ, P...)`). It is `series(harmonics(ϕ), c...)`: `harmonics` gives the sines and cosines of the three
  stars once, which several series at the same $\phi$ can share ([Building on MoireRelax](#building-on-moirerelax)). The
  two that are computed, $\sin$ and $\cos$ of $b_i \cdot \phi = 2\pi s_i$ with $s$ the cell coordinates of $\phi$, come
  from `sincos2pi(s)`, which reduces $s$ exactly and has no branches (within 2 ulp of the exact values), so that a grid
  loop that calls `VdV_fast` is vectorized; the other harmonics follow by the addition theorems
- `StackingPotential(c1, c2, c3, p1, p3)` or `StackingPotential(Vg)`: the potential as a callable, `V(ϕ)` $\to$
  $(V, \nabla V)$, which holds its coefficients as a tuple, so that the call is type stable wherever it is made, also
  at the top level of a script; the functions below take it in place of `Vg`. `Interface(V)` is the stacking energy
  of an interface at the local stacking, `(ϕ0, u) -> V(ϕ0 + u)`, the function `f` of `stacking_energy!` for a bilayer
  ([Stacking energy on the grid](#stacking-energy-on-the-grid))
- `hessian(Vg, ϕ)`: the Hessian of $V$ at $\phi$, analytic,
  $-\sum_G 2\operatorname{Re}(V_G e^{iG\cdot\phi})\,GG^\mathsf{T}$ over the three stars (a step `h` of finite
  differences is accepted and ignored)
- `curvature(Vg, ϕ)`: the interface stiffness $k = \operatorname{tr}(\nabla \nabla V)/2$ (meV/cell/$a^2$), the mean
  curvature of $V$ at $\phi$ (warns if $V$ is not convex there)
- `minimum_stacking(Vg, ws)`: the lowest stacking, from the lowest grid point refined by Newton steps;
  `stiffness(Vg, ws)` is the curvature there. Without a workspace (`stiffness(Vg)`), a 60 × 60 grid of the cell
  (`cell_grid(60)`) serves as the starting points
- the same four functions take, in place of the coefficients `Vg`, any callable `V(ϕ) -> (V, ∇V)` as the potential,
  e.g. `ϕ -> VdV_fast(ϕ, P...)` or a function of another form; its Hessian is then taken by central differences of the
  gradient (`hessian(V, ϕ; h = 1e-4)`, relative accuracy about $10^{-7}$)
- utilities: `extrapolate(x, xn, un)` extrapolates (Lagrange) the solutions `un` at the points `xn` to the next point
  `x` of a sweep, as its starting point; `print_params(title, rows)` prints a parameter box, and `coef_rows(Vg, tag)`
  gives its rows for the coefficients of a stacking potential

## Workspaces

`Workspace(N_shell, nf, N = 0; lattice = Hexagonal(), S = nothing, pad = 1, flags = FFTW.ESTIMATE,
fft_threads = nothing)`
holds the modes of `N_shell` shells of the lattice and an $N \times N$ grid for `nf` fields (with a supercell `S`:
[Supercells](#supercells)). Without `N`, the grid is the smallest FFT-friendly size
$\ge \mathrm{pad} (2 N_\mathrm{shell} + 1)$: `pad = 1` is the minimal grid. It is enough when the shells resolve the
domain walls, $N_\mathrm{shell}\,\theta \gtrsim 4$ ($\theta$ in degrees): for twisted bilayer graphene from 1° to 0.02°,
the energies then agree with those of 2.5 times as many shells on a doubled grid to $2 \times 10^{-7}$ meV/cell, and
`pad = 1.5` does not bring them closer. A larger `pad` reduces the aliasing of the nonlinear forces onto the
modes, which can help when the walls are not resolved. `WorkspaceC3` takes the same arguments.

`flags` goes to the FFT plans. `FFTW.ESTIMATE` (the default) plans in about a millisecond, and two runs give the same
results. `FFTW.MEASURE` lets FFTW choose its algorithm by timing: planning then takes 35 to 360 ms for each new grid
size (of 63 to 810 points), and the FFTs are 1.3 to 2 times faster, which pays for many relaxations on one grid,
especially with few threads; two runs can then differ at the level of $10^{-16}$. `fft_threads` sets the threads of the
two FFT plans: by default, Julia's threads up to 8 on grids of at least 180 points per direction, and one thread on
smaller grids, where threaded FFTs were often slower than serial ones. On the test computer, FFTs with 16 threads were
much slower than with 8, also with 16 Julia threads: 9 times for FFTW alone on an 810² grid, and an evaluation 5 to 33
times at 200 and 400 shells. Polyester's worker tasks, which run the threaded loops, keep
spinning for a while after a loop and hold the threads that FFTW's tasks need, so the workspace puts them to sleep
(`ThreadingUtilities.sleep_all_tasks()`) before each threaded FFT; without it, threaded FFTs gave no speedup. It does so
only when it can first reserve all of these tasks, as a threaded loop reserves them: a task put to sleep while another
relaxation running at the same time hands it part of a loop would skip that part. When some are taken, by another
relaxation or by a threaded loop around this one, the FFT runs without putting them to sleep, correctly but more slowly.

Scripts use the fields `ws.lattice`, `ws.N`, `ws.nf`, `ws.bvecs`, `ws.ϕ0` (the rigid disregistry $s_1 a_1 + s_2 a_2$ on
the grid), `ws.fft_threads` and, with C3, `ws.orb`. A workspace owns its FFT buffers (`ws.W`, `ws.D`), which every
`to_grid!`, `from_grid!` and `stacking_energy!` overwrites: use one workspace per concurrent relaxation, and read `ws.D`
right after `to_grid!`. The arguments are checked (`N_shell` and `nf` at least 1, a grid large enough for the modes, a
supercell only without symmetry), with an `ArgumentError` otherwise.

`to_grid!(ws, u, moire)` returns $u_x + i u_y$ of each field on the grid (the array `ws.D`, $N \times N \times n_f$),
and `from_grid!(dVdu, ws, moire)` turns the forces in `ws.D` into the gradient per mode.

### Real-space fields

The package computes the fields; the plots are the user's (the examples show how). Everything is available on the
grid of a workspace and can be brought to any points:

- `to_grid!(ws, u, moire)` gives the displacements, and any local quantity follows on the grid from them and from the
  rigid disregistry `ws.ϕ0`, e.g. the stacking energy `V(ϕ0 + u)` at each point.
- `scalar_to_grid!(ws, c, moire)` gives the real field $2\,\mathrm{Re} \sum_g c_g e^{i g \cdot r}$ of one coefficient
  per stored mode (C3: per star): with `c = u[:, 2f - 1] / L` the dilation $\nabla \cdot u_f$ and with
  `c = u[:, 2f] / L` the rotation $\hat z \cdot \nabla \times u_f$ of a field, so that $\theta + \tfrac12 \hat z
  \cdot \nabla \times u$ is the local twist angle of a bilayer with $u = u_1 - u_2$.
- `grid_to_points(F, ws, moire, xs, ys)` interpolates any such grid array `F` (bilinear, periodic) to the Cartesian
  points `xs` × `ys` (units $L$), using `cell_coordinates`; a supercell grid is handled through `ws.S`. For smooth
  maps, use a workspace with the same modes on a finer grid, e.g. `WorkspaceC3(N_shell, nf, 192)`: with 4 to 6 grid
  points per shell, the interpolation is accurate to a few $10^{-4}$ of the field's range.
- `field_synthesizer(moire, xs, ys)` sums the modes directly at the points, exact but slower for many modes; it takes
  one coefficient per mode of `moire`, so a C3 solution must first be expanded to its stars.

`examples/bilayer.jl` uses these for the stacking energy, the displacement with its direction and the local twist angle
of a relaxed bilayer, and `examples/trilayer_field.jl` for the local stacking, elastic and electric energies and the
polarization of a trilayer (its strains by differences on the grid).

`make_bvecs(N_shell)` lists the representative b vectors: $(n_1, n_2)$ rotated by $0$, $2\pi/3$, $4\pi/3$; the $6s$
vectors $\pm g$ of shell $s$ have $\max(|n_1|, |n_2|, |n_1 - n_2|) = s$. The shells come in increasing order, so the
modes of fewer shells are the first rows of `u`, which is how `relax_moire` starts from a `u0` of fewer shells.

### C3 symmetry

With C3 symmetry, $u(Rr) = R u(r)$ for the rotation $R$ by $2\pi/3$, so the amplitudes $u_\parallel$, $u_\perp$ at
$g$, $Rg$ and $R^2 g$ are equal: one mode per star $\lbrace g, Rg, R^2 g \rbrace$, at which $u_x + i u_y$ picks up the
phases $\omega_3 = (1, \omega, \omega^2)$, $\omega = e^{2\pi i/3}$. On the grid, $\phi(Rr) = R \phi(r)$, so the
stacking energy and its force need only be evaluated on one point of each C3 orbit; the forces on the other points are
rotated copies.

C3 symmetry requires $M$ = scaling × rotation (twist and isotropic mismatch), which `MoireGeometry` checks. Each stored
amplitude is shared by the three modes of its star (`multiplicity(ws) = 3`): the elastic energy counts it three times,
and the derivative of $\langle V \rangle$ with respect to it is 3 times the per-mode gradient from `from_grid!`.

`grid_orbits(lattice, N)` returns the C3 orbits of the $N \times N$ grid: `orb[r, k]` is the linear index of
$R^{r-1} p_k$, with $p_k$ the first point of orbit $k$ and $R: (i_1, i_2) \mapsto (-i_1 - i_2, i_1) \bmod N$ the
rotation by $2\pi/3$ of $s_1 a_1 + s_2 a_2$ (`rotation(lattice)`). The points that $R$ leaves fixed (the origin, and
$(N/3, N/3)$ and $(2N/3, 2N/3)$ when 3 divides $N$) are orbits of one point, whose index appears three times in their
column of `orb`. `stacking_energy!` counts them once and keeps their unrotated force.

### Stacking energy on the grid

```julia
stacking_energy!(f, dVdu, u, moire, ws) -> ⟨V⟩
```

computes the stacking energy $\langle V \rangle = \frac{1}{N^2} \sum_r V(r)$ on the grid and, unless
`dVdu === nothing`, its gradient per mode,

$$\texttt{dVdu} = \frac{\partial \langle V \rangle}{\partial (\mathrm{Re}\ u)} + i \frac{\partial \langle V \rangle}{\partial (\mathrm{Im}\ u)}.$$

The model gives only the local energy at a grid point,

$$f(\phi_0, u_1, \dots, u_{n_f}) \to \Big(V,\ \frac{\partial V}{\partial u_1},\ \dots,\ \frac{\partial V}{\partial u_{n_f}}\Big),$$

with the rigid disregistry $\phi_0$, the fields $u_f$ and the forces $\partial V / \partial u_f$ as 2-vectors
(`SVector{2}`). `stacking_energy!` does the rest: the FFTs (`to_grid!`, `from_grid!`), the threads (Polyester's
`@batch`, over chunks of at most 512 points, at least one per thread while a chunk keeps 64 points, each chunk a
`@simd ivdep` loop) and, with `WorkspaceC3`, the evaluation on one point per orbit, the rotated forces and the
invariant points.
So one `potential!` serves both workspaces. Two examples:

```julia
# bilayer: one field, u = u1 - u2
potential!(dVdu, u, moire, ws, P) = stacking_energy!((ϕ0, w) -> VdV_fast(ϕ0 + w, P...), dVdu, u, moire, ws)

# trilayer of identical layers (examples/trilayer_field.jl): the twist θ between the layers 1 and 2 (ϕ0) and -nθ
# between 2 and 3 (n = 1: the alternating twist, n = -1: the helical one), the next-nearest interface (1, 3) with its
# own potential P2, a fixed shift δ of the outer layers, and two fields, u_a = u1 - u3 and u_s = u1 - 2u2 + u3 (V does
# not depend on u1 + u2 + u3)
function potential!(dVdu, u, moire, ws, P1, P2, δ, n::Integer)
    return stacking_energy!(dVdu, u, moire, ws) do ϕ0, ua, us
        ua += δ
        v12, d12 = VdV_fast(ϕ0 + (ua + us) / 2, P1...)
        v23, d23 = VdV_fast(-n * ϕ0 + (ua - us) / 2, P1...)
        v13, d13 = VdV_fast((1 - n) * ϕ0 + ua, P2...)
        return v12 + v23 + v13, (d12 + d23) / 2 + d13, (d12 - d23) / 2   # V, ∂V/∂u_a, ∂V/∂u_s
    end
end
```

A layer-by-layer loop over a variable number of fields takes them as `ϕ0, ul...`. The local energy is inlined into
the grid loop, so it runs as fast as a hand-written loop, and when it has no branches (as `VdV_fast`) the compiler
vectorizes the loop across points, 8 at a time on the test computer (AVX-512). The grid loop of a bilayer at 400 shells
took 1.75 ms on one thread and 0.23 ms on 8, against 4.25 and 0.59 ms with Base's `sincos`, which branches. A branch
(`if`, `? :`, a call that is not inlined) keeps the loop scalar, which is correct but slower; in a scalar loop,
`sincos2pi` gains nothing (on one thread it was 7% slower than Base's `sincos`). The parameters the local energy
captures are best static vectors, numbers or tuples (a tuple of the stacking vectors was up to 15% faster than a
`Vector`). It must not write to shared state, since the grid points are shared out between the threads.

## Supercells

A supercell of the moiré cell lets the relaxation break the moiré translations, e.g. stripes of doubled period.
`Workspace(N_shell, nf, N = 0; S)` takes it as the integer matrix $S$ whose columns are the supercell vectors in units
of the moiré lattice vectors $L_1 = M^{-1} a_1$, $L_2 = M^{-1} a_2$ (60° apart): $A_j = S_{1j} L_1 + S_{2j} L_2$, and
$\det S$ is the number of moiré cells. `S = nothing` (the default) is the moiré cell as before.

- Modes: the reciprocal vectors of the supercell are $x_1 g_1 + x_2 g_2$, with $g_i = M^\mathsf{T} b_i$ the moiré
  reciprocal vectors and $x = S^{-\mathsf{T}} m$ for integers $m$: the moiré reciprocal vectors ($x$ integer) and the
  fractional ones between them. `ws.bvecs` holds $x$ (floats), one of each $\pm g$, all those within `N_shell` shells of
  the moiré reciprocal lattice (the resolution of the moiré cell), ordered by shell
  (`supercell_wavevectors(lattice, S, N_shell)` returns $m$ and $x$).
- Grid: $N_1 \times N_2$ points of the supercell, $N_i$ the smallest FFT-friendly size
  $\ge \mathrm{pad}(2 \max |m_i| + 1)$ (`ws.N = (N1, N2)`, as for every workspace; one `N` gives $N \times N$). At the
  grid point $t$ (supercell coordinates), the moiré coordinates are $s = S t$ and the rigid disregistry
  $\phi_0 = s_1 a_1 + s_2 a_2$; with $g \cdot r = 2\pi\, m \cdot t$, the FFT index of a mode is $m \bmod N$.
- Everything else (`MoireGeometry`, `stacking_energy!`, `relax_moire` with both solvers, the harmonic model) works per
  mode and per grid point, so it takes a supercell workspace as it is. Energies stay per monolayer cell, so they compare
  directly between cells. `WorkspaceC3` is for the moiré cell only.
- Symmetry breaking: the gradient of a moiré-periodic state is moiré-periodic, so a relaxation from a periodic start
  (e.g. zero) stays periodic and ends at the energy of the moiré cell (within $10^{-15}$ meV/cell for
  $2 \times 2$, $1 \times \sqrt 3$ and $\sqrt 3 \times \sqrt 3$). To find a state of lower symmetry, start from a
  perturbed one.

Common supercells: the hexagonal $A_1 = m L_1 + k L_2$, $A_2$ = $A_1$ rotated by 60° ($S = [m\ {-k};\ k\ \ m{+}k]$,
$\det S = m^2 + mk + k^2$), e.g. $\sqrt 3 \times \sqrt 3$ `[1 -1; 1 2]` (the K points of the moiré Brillouin zone),
$2 \times 2$ `[2 0; 0 2]` (the M points), $3 \times 3$ `[3 0; 0 3]`; and the rectangular $p \times q\sqrt 3$ for stripes
along $L_1$ ($S = [p\ {-q};\ 0\ \ 2q]$, $\det S = 2pq$), e.g. $1 \times \sqrt 3$ `[1 -1; 0 2]` (one M point).

- `transfer_modes(X, wsa, wsb; c3 = wsa isa WorkspaceC3)`: amplitudes (one row per mode, any columns) of the workspace
  `wsa` on the modes of `wsb`, matched by their reciprocal coordinates (the amplitudes at $-g$ are the complex
  conjugates), zero on the modes that `wsa` lacks; e.g. a moiré-cell solution as the start of a supercell run. With
  `c3`, each amplitude of `wsa` stands for the three modes of its star ($u_\parallel$, $u_\perp$ are scalar fields,
  which C3 leaves unchanged), so a C3 solution transfers to a `Workspace` or a supercell; a `Workspace` solution
  transfers to a `WorkspaceC3` by the first mode of each star. `wsa` may be anything with the field `bvecs`, e.g.
  `(; bvecs = params["bvecs"])` of a saved run (pass `c3 = true` for a C3 run).
- `moire_periodic(ws)`: which modes are moiré-periodic (integer $x$); `supercell_fraction(c, ws)`: the fraction of
  $\sum |c|^2$ in the other modes, i.e. how much a state breaks the moiré translations
- `MoireGeometry(M, bvecs)`: the geometry of modes given by their reciprocal coordinates, e.g. those saved with a run
- `field_synthesizer(moire, xs, ys)`: the function $c \mapsto 2 \operatorname{Re} \sum_g c_g e^{i g \cdot r}$ of real
  fields from their coefficients, on the grid `xs` × `ys` (units $L$), for plots
- internal, shared by the workspaces (and by packages that build on MoireRelax): `cell_modes` (the modes and grid size
  of a cell, the moiré cell included), `grid_index` (the FFT position of a mode), `cell_disregistry` (the rigid
  disregistry on the grid of a cell), `shell` (the shell of a reciprocal vector of the lattice)

## Harmonic model of the interlayer coupling

The harmonic model preconditions both solvers.

**1. Interface stiffness.** Near its minimum, the stacking energy of the interface between the layers $i$ and $j$ is

$$V \approx V_\mathrm{min} + \frac{k}{2} |u_i - u_j|^2,$$

with $k$ (meV/cell/$a^2$) the curvature of $V$ at its minimum (`curvature`, `stiffness`). At a C3-symmetric stacking
the Hessian of $V$ is $k$ times the identity, so $k$ does not depend on the direction of $u_i - u_j$.

**2. Layer fields.** When the fields are the layer displacements, the layers are the nodes of a graph, and each pair of
coupled layers $(i, j)$ is an edge with weight $k_{ij}$: the interfaces $(l, l + 1)$ and, if present, the next-nearest
pairs $(l, l + 2)$. Summed over the edges, the harmonic interlayer energy is

$$E_\mathrm{int} = \sum_\mathrm{edges} \frac{k_{ij}}{2} |u_i - u_j|^2 = \frac{1}{2} u^\dagger C u, \qquad C_{ij} = \frac{\partial^2 E_\mathrm{int}}{\partial u_i \partial u_j},$$

i.e. $C$ is the Hessian of $E_\mathrm{int}$ with respect to the layer displacements. Since the interfaces are isotropic,
$C$ acts on the $x$ and $y$ components separately and in the same way:
$\partial^2 E_\mathrm{int} / \partial u_{i,\alpha} \partial u_{j,\beta} = C_{ij} \delta_{\alpha\beta}$
($\alpha, \beta = x, y$).

In terms of the graph, $C_{ii}$ is the sum of the weights of the edges at layer $i$ and $C_{ij} = -k_{ij}$ for an edge
$(i, j)$: $C$ is the weighted Laplacian of the graph, which for a stack is a discrete Laplacian along the layer index.
Examples: 2 layers with the interface $k$, and 3 layers with the interfaces $k_1$ $(1, 2)$ and $k_2$ $(2, 3)$ and the
next-nearest pair $k_3$ $(1, 3)$:

$$C = \begin{pmatrix} k & -k \\ -k & k \end{pmatrix}, \qquad C = \begin{pmatrix} k_1 + k_3 & -k_1 & -k_3 \\ -k_1 & k_1 + k_2 & -k_2 \\ -k_3 & -k_2 & k_2 + k_3 \end{pmatrix}.$$

$C$ is symmetric and positive semidefinite for $k \ge 0$, and its rows sum to zero: a common translation of all layers
costs no interlayer energy.

**3. Other fields.** In general, $C$ is the Hessian of $E_\mathrm{int}$ with respect to the fields. When the layer
displacements are linear in the fields, $u_\mathrm{layers} = T u_\mathrm{fields}$, it is
$C = T^\mathsf{T} C_\mathrm{layers} T$, with $C_\mathrm{layers}$ the Laplacian above, and the compliances of the
fields follow from $T^\mathsf{T} \operatorname{diag}(1/K_\mathrm{layers}) T = \operatorname{diag}(1/K_\mathrm{fields})$,
which must be diagonal. Such a $C$ need not be a Laplacian: its rows need not sum to zero. Examples: the 2 layers above
with the field $u_1 - u_2$, and the 3 layers above with $k_1 = k_2 = k$ and the fields $u_1 - u_3$, $u_1 - 2u_2 + u_3$:

$$C = (k), \qquad C = \operatorname{diag}(k/2 + k_3,\ k/2).$$

**4. Modes.** For each mode $g_m$ and column type $t$ ($t = 1$: dilation, $t = 2$: rotation), collect the amplitudes
and the compliances of the $n_f$ fields in vectors (a layer: $K_t = 1/(\lambda + 2\mu)$, $1/\mu$):

$$u_{m,t} = \big(u[m, t],\ u[m, t + 2],\ \dots,\ u[m, 2n_f - 2 + t]\big), \qquad K_t = \big(K[t],\ K[t + 2],\ \dots,\ K[2n_f - 2 + t]\big).$$

In these variables, the elastic energy of field $f$ and the harmonic interlayer energy are

$$\sum_{m,t} \frac{|u_{m,t}^{(f)}|^2}{K_t^{(f)} L^2} \qquad \text{and} \qquad \sum_{m,t} \frac{u_{m,t}^\dagger C u_{m,t}}{|g_m|^2},$$

where $1/|g_m|^2$ appears because the amplitudes are dilations and rotations (the displacement is
amplitude$/|g_m|$). Modes and column types do not mix, so the harmonic energy splits into small $n_f \times n_f$
problems:

$$E = \sum_{m,t} u_{m,t}^\dagger A_{m,t} u_{m,t}, \qquad A_{m,t} = \operatorname{diag}\Big(\frac{1}{K_t L^2}\Big) + \frac{C}{|g_m|^2},$$

with the gradient $\partial E / \partial(\mathrm{Re}\ u) + i \partial E / \partial(\mathrm{Im}\ u) = 2Au$. Short
wavelengths (large $|g_m|$): the elastic term dominates and the fields relax independently. Long wavelengths:
$C/|g_m|^2$ dominates and holds the layers together.

**5. Eigendecomposition.** With $D_t = \operatorname{diag}(K_t)$ and
$D_t^{1/2} C D_t^{1/2} = Q \Lambda Q^\mathsf{T}$ (`coupling_modes`),

$$A_{m,t} = D_t^{-1/2} Q \Big(\frac{1}{L^2} + \frac{\Lambda}{|g_m|^2}\Big) Q^\mathsf{T} D_t^{-1/2}.$$

$Q$ does not depend on $g_m$, so one eigendecomposition per column type serves all modes.

### Functions

- `coupling_laplacian(nlayers, couplings)`: the weighted Laplacian of the graph of layers. Each coupling `(i, j, k)`
  adds $k |u_i - u_j|^2 / 2$ to the harmonic energy, i.e. $k$ to $C_{ii}$ and $C_{jj}$, and $-k$ to $C_{ij}$ and
  $C_{ji}$.
- `chain_laplacian(k_nn, k_nnn = Float64[]; nnn_start)`: the Laplacian of a stack of layers
  $1, \dots, n_\mathrm{layers}$, with $n_\mathrm{layers}$ = `length(k_nn) + 1`:
  - `k_nn[l]` is the stiffness of the interface between the neighboring layers $l$ and $l + 1$
  - `k_nnn[j]` is the stiffness of the $j$-th next-nearest pair: the pairs are $(s, s + 2)$, $(s + 1, s + 3)$, … with
    $s$ = `nnn_start`, the lower layer of the first pair. `nnn_start` must be given when `k_nnn` is not empty. Example:
    5 layers, `nnn_start = 2` and `k_nnn = [ka, kb]` couple the layers 2 and 4 (`ka`) and 3 and 5 (`kb`), e.g. when
    layer 1 is a different material and the next-nearest coupling exists only among the layers 2, …, 5
- `coupling_modes(K, C, t)`: `sK` $= \sqrt{K_t}$ (square roots of the compliances of the fields) and
  `sK .* C .* sK'` $= Q \Lambda Q^\mathsf{T}$, i.e. $D_t^{1/2} C D_t^{1/2} = Q \Lambda Q^\mathsf{T}$. With $K$ one row
  per mode, `damping!` and `precond` decompose once per mode.
- `damping!(P, K, C, L, moire)`: the damping matrices `P[:, :, m, t]`,

  $$P_{m,t} = \Big(I + \frac{L^2}{|g_m|^2} \operatorname{diag}(K_t) C\Big)^{-1} = \big(L^2 \operatorname{diag}(K_t) A_{m,t}\big)^{-1},$$

  for the DIIS fixed point $u = -\frac{K L^2}{2}$ `dVdu`: the damped step $u + P (u_\mathrm{next} - u)$ is the Newton
  step for harmonic interfaces. With $V = D_t^{1/2} Q$, $\operatorname{diag}(K_t) C = V \Lambda V^{-1}$ and
  $P = V \big(I + L^2 \Lambda / |g_m|^2\big)^{-1} V^{-1}$.
- `damped_step!(out, u, G, P, β)`: $u + \beta P (G - u)$ for each mode and column type; `out` may be `u` or `G`
- `precond(K, C, L, moire; mult = 1)`: the change of variables $u = S x$ for LBFGS, such that the Hessian in $x$ is the
  identity for harmonic interfaces. With respect to the real and imaginary parts, the Hessian in $u$ is $2A$, and

  $$S = D_t^{1/2} Q \Big(\frac{2}{L^2} + \frac{2\Lambda}{|g_m|^2}\Big)^{-1/2}$$

  gives $S^\mathsf{T} 2A S = I$, i.e. $S S^\mathsf{T} = (2A)^{-1}$; `Sinv[i, f, m, t]` is its inverse. For a single
  field ($n_f = 1$) with $C = (k)$, e.g. the relative displacement of a bilayer, $S$ is the scalar
  $\sqrt{(K L^2/2) / (1 + L^2 K k / |g_m|^2)}$. When `mult` modes share each amplitude (C3: `mult = 3`), the energy and
  its Hessian are `mult` times larger and $S$ is divided by $\sqrt{\mathrm{mult}}$.
- `transform!(out, S, x; transpose = false)`: `out[m, 2f - 2 + t] = Σ_i S[f, i, m, t] x[m, 2i - 2 + t]`, or with
  $S^\mathsf{T}$ for `transpose = true` (gradients: $\partial E / \partial x = S^\mathsf{T} \partial E / \partial u$)

## Solvers

```julia
relax_moire(potential!, K, C, moire, ws; solver = :lbfgs, u0 = ComplexF64[], label = "", verbose = true, kwargs...)
    -> (; u, E_el, E_V, converged, iterations)
```

minimizes $E = E_\mathrm{el} + E_V$ over the mode amplitudes `u` ($n \times 2n_f$, columns $u_\parallel$, $u_\perp$ of
each field), with

- $E_\mathrm{el} = \mathrm{mult} \sum |u|^2 / (K L^2)$ (`elastic_energy`), with `K` the compliances of the columns and
  mult = `multiplicity(ws)` the number of modes that share each amplitude (3 for `WorkspaceC3`)
- $E_V$ = `potential!(dVdu, u)`, the model's stacking energy $\langle V \rangle$, usually from `stacking_energy!`,
  which also fills its gradient `dVdu` per mode (Stacking energy on the grid) unless `dVdu === nothing`

$C$ is the Hessian of the harmonic interlayer energy with respect to the fields (e.g. $(k)$ for the relative
displacement of a bilayer, `chain_laplacian(…)` for the layers of a stack), used to precondition both solvers. The
starting point is `u0` (zero if empty; it may come from fewer shells, whose modes are the first rows; rows beyond the
modes of the workspace are dropped). Its rows are taken by position, so a solution of a workspace of the other kind
(with or without C3) or of another supercell goes through `transfer_modes` first. The result is a named tuple, so
`res.u`, `res.iterations`, … as well as `u, E_el, E_V, converged = relax_moire(…)` work. With `verbose` (the default),
each call prints one line with `label`, the solver, the number of iterations and the energies; it warns if the solver
did not converge. The sizes of `K`, `C` and `u0` are checked (`DimensionMismatch`), and so is the geometry: it must be
on the modes of `ws`, as `MoireGeometry(M, ws)` builds it (a geometry of another workspace with as many modes in
another order, e.g. another supercell, would give wrong energies). `potential!` must return the energy as a real number
(`ArgumentError` otherwise).

### LBFGS (solver = :lbfgs)

LBFGS in $u = S x$ (`precond`). Keywords: `rtol = 1e-6` (gradient tolerance, relative to the size of the solution),
`max_iter = 300`, `m = 5` (history) and `atol = nothing` (absolute gradient tolerance in the variables $x$; if given,
it replaces `rtol`). `converged` is the gradient criterion (`Optim.g_converged`): the solver also stops, as Optim's,
when the energy stops changing, which then counts as not converged and gives the warning. Further keywords go to
`Optim.Options` (e.g. `show_trace = true` prints the iterations), and Optim then runs the solver. On the tested
relaxations (bilayers and trilayers, moiré cells and supercells, 20 to 400 shells), a history of 5 took the same number
of iterations as 10 or 20, within one, at a lower cost per iteration; the energies agreed to
$2 \times 10^{-10}$ meV/cell.

`minimize_lbfgs(fg!, x0; rtol, atol, max_iter, m, kwargs...)` is LBFGS in variables $x$ scaled such that the Hessian
is $\approx 1$. The gradient tolerance is relative to the size of the solution, estimated by
$x_0 - \partial E / \partial x (x_0)$ (a Newton step for a unit Hessian), whose evaluation the solver reuses. With
`atol`, the gradient tolerance is `atol` instead (absolute, in the variables $x$).

The iterations are those of Optim's `LBFGS(; m)` with its defaults, run by a loop of this package (`lbfgs_hz` in
`src/Relax.jl`): the two-loop recursion with the scaled initial inverse Hessian (Nocedal & Wright, eq. 7.20), the line
search of Hager and Zhang from the step 1 (LineSearches, as Optim), the restart along $-\nabla E$ when the direction
is not a descent or the line search fails (once), the history dropped when $s^\mathsf{T} y = 0$, and Optim's stopping
rules (the largest gradient component, no change of $x$, no change of $E$ in two steps). It gives the same iterates
as Optim 2.3, identical to the last bit in 12 relaxations at 1 and 8 threads (small angles, `rtol` down to
$10^{-14}$, `atol`, `max_iter = 4`, `m = 10`, a supercell, trilayers), at less cost per iteration, since Optim copies
and compares the vectors several times per evaluation: relaxations at 100 to 400 shells ran 9-11% faster on one
thread and 27-32% faster on 8, and allocated about 40% less memory. It returns an
`LBFGSResult` with the fields `minimizer`, `minimum`, `iterations`, `f_calls` (the evaluation at $x_0$ included),
`g_converged`, `x_converged`, `f_converged`, `g_residual` and `ls_success`, on which Optim's accessors work
(`Optim.minimizer(res)`, `Optim.minimum(res)`, `Optim.iterations(res)`, `Optim.f_calls(res)`, `Optim.converged(res)`,
`Optim.g_converged(res)`). With further keywords for `Optim.Options` (e.g. `show_trace = true`), Optim runs LBFGS and
returns its own result.

### DIIS (solver = :diis)

The damped fixed-point update $u \leftarrow u + P (u_\mathrm{next} - u)$ (`damping!`), with
$u_\mathrm{next} = -\frac{K L^2}{2}$ `dVdu`, by simple mixing first and DIIS after. Keywords: `rtol = 1e-6` and
`atol = 1e-14` (largest change of $u$ per iteration, relative and absolute), `max_iter_relax = 10`, `rtol_relax = 1e-2`,
`atol_relax = 1e-14` (switch to DIIS after `max_iter_relax` iterations of simple mixing, or earlier once the change is
below these), `max_iter = 300` (DIIS iterations after that),
`β_simplemix = 1`, `restart = 20`, `maxdim = 20`, `show_trace = false` (print the changes per iteration).

The matrix products of the DIIS mixer run on BLAS threads, so two runs can differ at the level of $10^{-14}$; with
`OPENBLAS_NUM_THREADS=1` they are reproducible.

### DIIS mixing

Pulay mixing (direct inversion in the iterative subspace: P. Pulay,
[Chem. Phys. Lett. **73**, 393 (1980)](https://doi.org/10.1016/0009-2614(80)80396-4) and
[J. Comput. Chem. **3**, 556 (1982)](https://doi.org/10.1002/jcc.540030413); a
[tutorial](https://www.chem.fsu.edu/~deprince/programming_projects/diis/)) for a fixed-point problem $x = F(x)$, in
`src/DIIS.jl`, which also works on its own. `MixerDIIS(n; maxdim = 20, S = ComplexF64)` stores up to `maxdim` outputs
$F(x_i)$ and residuals $r_i = F(x_i) - x_i$ of vectors of length `n` with elements of type `S`, and their overlaps. For
complex vectors, the overlaps are $\mathrm{Re} \langle r_i, r_j \rangle$: the real and imaginary parts are independent
real unknowns.

`mix!(k, x_in, x_out, mixer; β = 1, β_diis = 1, ridge = 1e-12)`, given `x_out` $= F(x_\mathrm{in})$, overwrites `x_in`
with the next input:

- History: `k` = 1, 2, … counts the calls since the last restart, and the history holds `min(k, maxdim)` pairs; once it
  is full, a new pair replaces the one with the largest residual. A restart (`k = 1`) keeps only the new pair.
- DIIS step: the coefficients $c_i$ minimize $|\sum_i c_i r_i|^2$ with $\sum_i c_i = 1$, i.e.

  $$\begin{pmatrix} G & 1 \\ 1^\mathsf{T} & 0 \end{pmatrix} \begin{pmatrix} c \\ \lambda \end{pmatrix} = \begin{pmatrix} 0 \\ 1 \end{pmatrix}, \qquad G_{ij} = \mathrm{Re} \langle r_i, r_j \rangle,$$

  and the next input is $\sum_i c_i (x_i + \beta_\mathrm{diis} r_i)$; for $\beta_\mathrm{diis} = 1$ this is
  $\sum_i c_i F(x_i)$.
- Conditioning: the overlaps are scaled by the largest $|r_i|^2$, and `ridge` is added to their diagonal, which keeps
  the system solvable when the residuals are nearly linearly dependent.
- Fallback: with a single pair or a failed DIIS system, this is simple mixing
  $x_\mathrm{in} \leftarrow \beta x_\mathrm{out} + (1 - \beta) x_\mathrm{in}$.

`get_error(A, B)` returns the largest change $|a_i - b_i|$, absolute and relative to the largest $|b_i|$ ($B = 0$ gives
a large relative change, not NaN); the DIIS solver of `relax_moire` stops on it.

### Gradient check

`check_gradient(fg!, x; h = 1e-6, n = 5)` compares the gradient of `fg!(F, G, x)` (Optim's `only_fg!` convention:
returns the energy, fills `G` unless `G === nothing`) with central differences along `n` random unit directions, and
returns the largest relative error. Errors $\lesssim 10^{-6}$ indicate a correct gradient. Use a point $x$ away from
the minimum: there the gradient is $\approx 0$ and the relative error is dominated by noise.

## Precompilation

While the package is precompiled ([Usage](#usage)), the workload in `src/Precompile.jl` runs both solvers on
both workspaces, with the usual keyword sets, and on a supercell, and the utilities, so that their compiled
code is cached with the package. A model's `potential!` is still compiled at its first call in each script, and so are
supercells with more than one field.

- The workload runs in PrecompileTools' `@compile_workload`: only while the package is precompiled (loading it without
  precompilation, e.g. `julia --compiled-modules=no`, does not run it), and it caches all the code compiled meanwhile,
  also that of other packages reached by runtime dispatch (LineSearches' line search, inside the solvers), which a
  plain call of the workload does not cache. That takes the first call of the README example to about 0.1 s.
  Optim's own LBFGS, which runs only with keywords for `Optim.Options` (e.g. `show_trace = true`), is compiled at its
  first use.
- `relax_moire` calls the solvers through `invokelatest`, a call that inference does not follow, so that only the
  solver in use is compiled.
- The LBFGS objective `LBFGSObjective` holds the model's `potential!` as a field of type `Any`, so that the solver is
  compiled once for all models, which lets the package precompile it.
- `Base.@nospecializeinfer` with `@nospecialize(potential!)` on `relax_moire` and its solvers: neither compilation nor
  inference specialize on the model, so that the precompiled code serves any `potential!` without being compiled again.
- Julia compiles the package again after a change of any of its files, since `include` records each included file as a
  dependency; no `include_dependency` is needed. A change of MoireRelax also recompiles the packages that depend on
  it, at their next `using`.
- During heavy editing, the workload can be switched off with the preference `precompile_workload = false` of
  PrecompileTools (e.g. in `LocalPreferences.toml`, under `[MoireRelax]`): compiling the package then takes a few
  seconds, and the solvers compile at their first calls instead.

## Building on MoireRelax

Packages that extend MoireRelax, e.g. with out-of-plane displacements or another kind of workspace, use its exported
functions and these internals, which are declared `public` (Julia 1.11 and later): `harmonics`, `series` and
`series_value` (the D3 series at a disregistry, [Geometry and stacking potential](#geometry-and-stacking-potential)),
`shell`, `cell_modes`, `grid_index` and `cell_disregistry` (the modes, grid and rigid disregistry of a cell,
[Supercells](#supercells)), `supercell_matrix`, and `sincos2pi`, `CHUNK`, `nchunks` and `chunk` (the branch-free
sines and cosines and the chunks of the grid loops, [Stacking energy on the grid](#stacking-energy-on-the-grid)). A
new workspace type is a subtype of `AbstractWorkspace` and adds
its methods to `to_grid!` and `supercell_matrix`; MoireRelax's `to_grid!`, `scalar_to_grid!`, `from_grid!` and
`stacking_energy!` take its own workspaces only (they need their buffers and plans). A change of any of these is a
breaking change of the package.
