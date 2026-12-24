# MoireRelax

[![CI](https://github.com/cdebeule/MoireRelax/actions/workflows/CI.yml/badge.svg)](https://github.com/cdebeule/MoireRelax/actions/workflows/CI.yml)

<div align="justify">

MoireRelax computes how the layers of a moiré material relax in plane, with continuum elasticity: twisted or
mismatched stacks of graphene, hBN, transition-metal dichalcogenides and other monolayers with a hexagonal lattice.

![Relaxed twisted bilayer graphene at 0.6°: stacking energy, displacement and local twist angle](docs/assets/bilayer.png)

*Twisted bilayer graphene at 0.6°, relaxed by `examples/bilayer.jl`: the stacking energy at the relaxed stacking, the
relative displacement of the layers, and the local twist angle, with one moiré cell (dashed) and its AA, AB and BA
stackings.*

- **Any stack.** Bilayers, trilayers and thicker stacks, of equal or different layers, with a twist, a lattice
  mismatch or both. Each interface has its own stacking energy, and you choose the fields: the layer displacements or
  any combination of them.
- **Cell and symmetry.** One moiré cell, with or without the threefold (C3) symmetry, or a supercell of several moiré
  cells for relaxations that break the moiré periodicity.
- **Fast.** The displacements are Fourier series, the stacking energy is evaluated on a real-space grid with threaded
  FFTs in between, and preconditioned LBFGS or DIIS minimizes the energy. A 400-shell cell, for twist angles down to
  0.01°, relaxes in about 0.1 s with 8 threads of a 16-core desktop processor ([Example](#example)).
- **Fields in real space.** Displacements, local twist and strain on the grid or at any points, ready to plot.

The method is described in Refs. [1] and [2]. [`docs/reference.md`](docs/reference.md) documents the conventions, the
method and every function, and [`examples/`](examples) has eight complete scripts ([Examples](#examples)). Version
0.2 ([changes](CHANGELOG.md)): the interface may still change before version 1.0.

## Installation

MoireRelax needs Julia 1.10 or later (tested on Julia 1.13 with Optim 2.3). In Julia:

```julia
using Pkg
Pkg.add(url = "https://github.com/cdebeule/MoireRelax")
```

To run the examples, clone the repository and install their environment, which also adds CairoMakie for the figures
(Julia 1.11 or later; on Julia 1.10, run `Pkg.develop(path = "."); Pkg.add("CairoMakie")` in the `examples`
environment instead of `instantiate`):

```sh
git clone https://github.com/cdebeule/MoireRelax
cd MoireRelax
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
julia -t auto --project=examples examples/bilayer.jl
```

Start Julia with several threads (`-t auto`): the stacking energy is evaluated in parallel, and the FFTs of large
grids use up to 8 threads. The tests run with `julia --project=. -e 'using Pkg; Pkg.test()'`.

## Example

Twisted bilayer graphene at 1°, relaxed with C3 symmetry on the moiré cell, with the graphene parameters of Carr
*et al.* [4]. Lengths are in units of the lattice constant *a* of the monolayer, and energies in meV per monolayer
unit cell (not per moiré cell).

```julia
using MoireRelax

# graphene [4], in meV per monolayer cell: the Lamé constants and the stacking potential (see below)
μ, λ = 47352.0, 69518.0 - 47352.0
V = StackingPotential(4.064 / 2, -0.374 / 2, -0.095 / 2, 0, 0)

function relax_twisted_bilayer(θ, V, λ, μ; N_shell = 30)
    ws = WorkspaceC3(N_shell, 1)                        # N_shell shells of modes, one field u = u1 - u2
    moire = MoireGeometry(moire_matrix(θ), ws)          # the moiré of the twist θ (degrees)
    K = 2layer_compliances(λ, μ)                        # compliances of u: the two layers in series
    C = fill(stiffness(V), 1, 1)                        # interface stiffness, to precondition the solver
    # the stacking energy at the local stacking ϕ0 + u (ϕ0: rigid layers), averaged over the grid, and its gradient
    potential!(dVdu, u) = stacking_energy!(Interface(V), dVdu, u, moire, ws)
    res = relax_moire(potential!, K, C, moire, ws)
    return res, to_grid!(ws, res.u, moire)              # u_x + i u_y on a real-space grid of the moiré cell (units a)
end

res, D = relax_twisted_bilayer(1.0, V, λ, μ)
```

This prints the elastic and stacking energies (`E_el = 1.219` and `E_V = -2.738` meV per monolayer cell). It returns
`res.u`, the Fourier amplitudes of the relative displacement of the layers, and `D`, the displacement on a real-space
grid of the moiré cell. [`examples/readme.jl`](examples/readme.jl) is this example as a script.

On a desktop computer (an AMD Ryzen 9 9950X3D with 16 cores, Linux, Julia 1.13 with 8 threads), `using MoireRelax`
takes 0.3 s. The first call takes 0.1 s, nearly all of it to compile the script's own function, and later calls take
under 1 ms. A relaxation at 400 shells (an 810 × 810 grid, enough for twist angles down to 0.01°) takes about
0.1 s, including making its workspace. `StackingPotential` stores its coefficients with a concrete type, so the
stacking energy is evaluated as fast at the top level of a script as in a function; a closure over a global vector of
coefficients took 5.6 times as long (on one thread).

The parameters: λ + μ = 69518 and μ = 47352 meV per monolayer cell are the 2D bulk and shear moduli of graphene of Ref.
[4], and the coefficients of the stacking potential are half of theirs, because the D3 form of the package
([`docs/reference.md`](docs/reference.md)) writes each pair of opposite Fourier components as 2 cos (and drops the
constant). `StackingPotential` holds them, `Interface(V)` is the stacking energy of an interface at the local stacking,
`layer_compliances(λ, μ)` gives the compliances of one layer, and `stiffness(V)` the curvature of V at its minimum.

## Examples

The scripts in [`examples/`](examples) run from the repository root with
`julia -t auto --project=examples examples/<script>.jl`, once their environment is installed
([Installation](#installation)). They write their figures and data to `output/`.

| Script | What it shows |
|---|---|
| `readme.jl` | the example above, as a script |
| `bilayer.jl` | twisted bilayer graphene at a few angles, and a figure of the relaxed moiré (the figure above) |
| `bilayer_sweep.jl` | the same from 2° to 0.01°, with the shells following the angle: the Fourier components and the energies against the angle |
| `trilayer.jl` | an alternating-twist trilayer, relaxed layer by layer, and a map of the three layers |
| `trilayer_field.jl` | a twisted trilayer of R-stacked MoS2 (twists θ and −nθ) in a perpendicular electric field: the polarization, a field sweep with probes of other states, the sliding of the outer layers, and figures ([`examples/README.md`](examples/README.md); parameters of Refs. [4] and [12]) |
| `custom_model.jl` | the same trilayer in two fields of your own choice, with a check of the gradient and both solvers |
| `supercell.jl` | the stability of the relaxed moiré on a supercell of three moiré cells |
| `heterobilayer.jl` | graphene on hBN, with a lattice mismatch, from 2° down to no twist (Lamé constants and mismatch of Ref. [2], stacking potential of Ref. [8]) |

## References

The continuum theory implemented here is developed in

[1] C. De Beule, G. N. Pallewela, M. M. Al Ezzi, L. Peng, E. J. Mele, and S. Adam,
*Theory for lattice relaxation in marginally twisted bilayers*,
[Phys. Rev. B **113**, L241402](https://doi.org/10.1103/vm93-prv6) (2026), [arXiv:2503.19162](https://arxiv.org/abs/2503.19162).

[2] C. De Beule, Y. Lai, L. Peng, D. Bennett, and S. Adam,
*Lattice relaxation in moiré heterobilayers*, [arXiv:2605.17805](https://arxiv.org/abs/2605.17805) (2026),
also the source of the Lamé constants of graphene and hBN (its Table II) in `examples/heterobilayer.jl`.

It builds on earlier continuum theories of lattice relaxation in moiré materials, in particular

[3] N. N. T. Nam and M. Koshino,
*Lattice relaxation and energy band modulation in twisted bilayer graphene*,
[Phys. Rev. B **96**, 075311](https://doi.org/10.1103/PhysRevB.96.075311) (2017).

[4] S. Carr, D. Massatt, S. B. Torrisi, P. Cazeaux, M. Luskin, and E. Kaxiras,
*Relaxation and domain formation in incommensurate two-dimensional heterostructures*,
[Phys. Rev. B **98**, 224102](https://doi.org/10.1103/PhysRevB.98.224102) (2018),
also the source of the parameters of twisted bilayer graphene in the example and in `examples/`, and of R-stacked MoS2
in `examples/trilayer_field.jl`.

[5] S. Dai, Y. Xiang, and D. J. Srolovitz,
*Twisted bilayer graphene: Moiré with a twist*,
[Nano Lett. **16**, 5923](https://doi.org/10.1021/acs.nanolett.6b02870) (2016).

[6] J. Jung, A. M. DaSilva, A. H. MacDonald, and S. Adam,
*Origin of band gaps in graphene on hexagonal boron nitride*,
[Nat. Commun. **6**, 6308](https://doi.org/10.1038/ncomms7308) (2015).

[7] V. V. Enaldiev, V. Zólyomi, C. Yelgel, S. J. Magorrian, and V. I. Fal'ko,
*Stacking domains and dislocation networks in marginally twisted bilayers of transition metal dichalcogenides*,
[Phys. Rev. Lett. **124**, 206101](https://doi.org/10.1103/PhysRevLett.124.206101) (2020).

First-principles stacking energies of graphene, hBN and graphene/hBN bilayers are given, e.g., in

[8] S. Zhou, J. Han, S. Dai, J. Sun, and D. J. Srolovitz,
*van der Waals bilayer energetics: Generalized stacking-fault energy of graphene, boron nitride, and graphene/boron
nitride bilayers*, [Phys. Rev. B **92**, 155438](https://doi.org/10.1103/PhysRevB.92.155438) (2015),
also the source of the stacking potential of graphene on hBN (the ACFDT-RPA fit of its Table III) in
`examples/heterobilayer.jl`.

The reconstruction these theories describe has been imaged, e.g., in

[9] J. S. Alden, A. W. Tsen, P. Y. Huang, R. Hovden, L. Brown, J. Park, D. A. Muller, and P. L. McEuen,
*Strain solitons and topological defects in bilayer graphene*,
[Proc. Natl. Acad. Sci. USA **110**, 11256](https://doi.org/10.1073/pnas.1309394110) (2013).

[10] H. Yoo *et al.*,
*Atomic and electronic reconstruction at the van der Waals interface in twisted bilayer graphene*,
[Nat. Mater. **18**, 448](https://doi.org/10.1038/s41563-019-0346-z) (2019).

[11] A. Weston *et al.*,
*Atomic reconstruction in twisted bilayers of transition metal dichalcogenides*,
[Nat. Nanotechnol. **15**, 592](https://doi.org/10.1038/s41565-020-0682-9) (2020).

The out-of-plane polarization of the stacking domains and its coupling to a perpendicular field are described in the
following paper, also the source of the dipole of R-stacked MoS2 in `examples/trilayer_field.jl`:

[12] D. Bennett,
*Theory of polar domains in moiré heterostructures*,
[Phys. Rev. B **105**, 235445](https://doi.org/10.1103/PhysRevB.105.235445) (2022).

## How to cite

If you use MoireRelax in your work, please cite Ref. [1], the paper that develops the theory it implements:

```bibtex
@article{DeBeule2026,
  author  = {De Beule, Christophe and Pallewela, Gayani N. and Al Ezzi, Mohammed M. and Peng, Liangtao and
             Mele, E. J. and Adam, Shaffique},
  title   = {Theory for lattice relaxation in marginally twisted bilayers},
  journal = {Phys. Rev. B},
  volume  = {113},
  number  = {24},
  pages   = {L241402},
  year    = {2026},
  doi     = {10.1103/vm93-prv6}
}
```

GitHub gives the same reference, as BibTeX or APA, under "Cite this repository" on the repository's page (it reads
it from `CITATION.cff`). A paper on the package itself is in preparation.

## License

MIT, see [LICENSE](LICENSE).

</div>
