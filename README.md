# Fast and slow clocks in anisotropic quantum cosmology: what holds for every boundary condition

**Arhan Canli** (Quantavane). Preprint, version 1.0, 31 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

## The question
A homogeneous universe with a massless scalar field φ and a perfect fluid P = wρ has two natural clocks, φ and the fluid variable T. For the flat anisotropic universe (Bianchi type I) both start from the same equation

    (p_α² − |p_β|² − p_φ² − 12Λ e^{6α} − e^{sα} p_T) Ψ = 0,   s = 3(1 − w),   V = e^{3α},

where V is the volume and β the shape. With the clock T the classical universe reaches V = 0 at a finite time. With the clock φ it reaches infinite volume at a finite time, if Λ > 0 or the fluid is present. At such an end the quantum theory needs a boundary condition (a self-adjoint extension). **This is a wall that is put in by hand**, and with anisotropy there are infinitely many independent choices. What does not depend on the choice?

## The results
For type I and the flat isotropic universe, −1 ≤ w < 1, Λ ≥ 0, **for every self-adjoint extension and every state**:

1. **Clock φ**, Λ > 0 or a fluid with p_T > 0: the probability of V ≤ ε tends to 1 for φ → +∞ and for φ → −∞, for every ε > 0.
2. **Clock T**: the largest probability of V ≤ ε over all times T tends to 0 for ε → 0. For states in the domain of the Hamiltonian it is at most of the order ε^{1−w}(log ε)², with a constant that does not depend on the extension. If Λ = 0 or w ≤ 0 and the fluid has positive energy, the universe is large at both ends of the clock with probability one.

In addition:

3. **Curvature.** Result 1 for the types I, II, VI₀, VII₀, VIII with Λ > 0 or fluids (type VIII also without them). The first statement of result 2 for the types I, II, VI₀, VII₀ for all w < 1, and for VIII and IX if w < −1/3.
4. **One equation, two theories.** The equation is the same for both clocks in the conformally covariant ordering, but not if one takes the Laplace–Beltrami ordering of each clock. For Λ = 0 and walls that conserve the momenta of the shape and of φ, the two theories have no state in common.
5. **Mean values.** With the clock φ the mean volume can be infinite at almost all clock values although the volume tends to 0 in probability.

## What this does not say
- At any finite T a small probability of small volumes is trivial. The content of result 2 is the limit T → ±∞. It is the same kind of statement as for a free particle on a half line: for every boundary condition it is found close to the end only with a small probability. No repulsive force has been found, there is no smallest volume that all states share, and mean energy densities can be infinite.
- With the clock φ and Λ > 0 infinite volume is reached after infinite proper time. The return from there belongs to the continued clock, not to an observer inside the universe.
- "An end that the clock reaches in finite time is never final" is not a general principle: if both ends are reached (Λ > 0, 0 < w < 1, clock T), a wall that keeps changing the shape can drive the volume to infinity, at least classically.
- These are homogeneous models with chosen clocks. The results do not say whether our universe had a beginning, and they say nothing about the full theory of quantum gravity or about loop quantum cosmology.

## What was known
- **Mark Gotay** and **Jacques Demaret** conjectured in 1983 that quantum universes are always singular with a fast clock and never with a slow one. **Nivaldo Lemos** gave counterexamples to the second half (1990, 1991) and objected to the first (1996).
- **Isotropic universes:** **Steffen Gielen** and **Lucía Menéndez-Pidal** (2020, 2022) compared the clocks for the same equation and stated the rule: a clock that meets the singularity at a finite time resolves it, a clock that meets infinity at a finite time leads to a recollapse. **Tomasz Pawłowski** and **Abhay Ashtekar** (2012) treated Λ > 0 with the clock φ for all extensions, **Sean Gryb** and **Karim Thébault** (2018, 2019) the clock conjugate to Λ.
- **Type I in vacuum:** **Przemysław Małkiewicz, Patrick Peter** and **S. D. P. Vitenti** (2020) found the same difference between fast and slow clocks for wave packets, after a reduction to one variable.
- **Type I with two equal directions:** **Steffen Gielen** and **Lucía Menéndez-Pidal** (2025) quantised the interior of a planar black hole, which is such a universe, with the clock conjugate to Λ (our T for w = −1). The singularity is replaced by a bounce whose main features do not depend on the extension. **Gielen** and **Sofie Ried** (2025) treated Schwarzschild–(anti-)de Sitter with the same clock.
- **Type I with a fluid clock:** **Flávio Alvarenga** and coauthors (2002, 2003), **Sridip Pal** and **Narayan Banerjee** (2014 to 2016); with a scalar field in addition, for a stiff fluid, **Saumya Ghosh, Sunandan Gangopadhyay, Prasanta Panigrahi** (2018) and **Sachin Pandey** (2019). Their packets have no singularity.
- The case of a unique extension with the clock φ is in the preprint [quantum recollapse](https://github.com/arhancanli/quantavane-quantum-recollapse); the number of extensions is studied in [unique quantum cosmology](https://github.com/arhancanli/quantavane-unique-quantum-cosmology).

New here, as far as a limited search shows: all states and all extensions in an anisotropic model, rates, the types with curvature, points 4 and 5. We make no claim of priority.

## Program
The proofs are by hand. `programs/checks.py` (Python 3.9 or newer with numpy, a few seconds) follows wave packets with exact Bessel functions for type I with Λ = 0: probabilities for both clocks and three different walls each, and one wall that mixes two shapes. For the clock φ it uses one value, ε = 0.001. It works at fixed values of the momentum of the shape. There, for the clock T, the quotient of the probability and ε^{1−w} stays bounded and oscillates in log ε. These are floating-point illustrations, not proofs. The program contains controls, false statements that it has to reject.

    cd programs
    pip install numpy
    ./run_and_check.sh python3 checks.py

## Status
Not peer reviewed, and nobody outside the project has checked it. The proofs have not been formalized in a proof assistant. AI tools were used for assistance in all parts of this work: finding and writing the proofs, the program, the literature search, the internal checks and the text. The author takes responsibility for the content.

## Licence
Copyright (c) 2026 Arhan Canli (Quantavane). Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
