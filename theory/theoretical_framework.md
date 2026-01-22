# Theoretical Framework: Scale-Invariant Interpretability

## Mathematical Foundations

### Core Hypothesis

We propose that certain mathematical observables O[M] exhibit scale invariance across neural network architectures:

```
O[M(θ · n)] = f(n) · O[M(θ)] + δ(n)
```

where M(θ) is a model with θ parameters, n is the scaling factor, f(n) is a predictable scaling function, and δ(n) represents bounded deviation terms.

### Universality Classes

Neural architectures belong to discrete universality classes analogous to physical systems near critical points. Within each class, specific observables remain invariant across scales through three levels:

**Level 1: Exact Invariants**
- Topological invariants (Euler characteristic, Betti numbers)
- Algebraic constraints (rank relationships)
- Symmetry group structures

**Level 2: Statistical Invariants**
- Critical exponents (β, ν, γ)
- Scaling dimensions
- Correlation length ratios

**Level 3: Asymptotic Invariants**
- Renormalized couplings at fixed points
- Universal amplitude ratios
- Anomalous dimensions

## Renormalization Group Framework

### Computational Hamiltonian

For transformer with L layers and activation pattern A = {A₁, ..., A_L}:

```
H[A] = ∑_l E_self(A_l) + ∑_l J_l · E_coupling(A_l, A_{l+1})
```

where E_self represents layer-wise activation energy and E_coupling denotes inter-layer interaction terms.

Critical points satisfy: R_b[H*] = H* where R_b is the renormalization transformation with blocking factor b.

### Conservation Principles

**Definition**: An invariant I is conserved across scale transformation S_n if:

```
|I[S_n(M)] - I[M]| / |I[M]| < ε
```

where ε is the relative tolerance threshold (typically 0.05-0.10 for robust invariants). For invariants with predictable scaling, conservation requires:

```
|I[S_n(M)] - f(n)·I[M]| / |f(n)·I[M]| < ε
```

where f(n) is the known scaling function (e.g., f(n) = n^α for power-law scaling).

Model training implicitly enforces conservation through:

```
L_total = L_task + λ_implicit · L_conservation
```

Models that violate conservation fail to train effectively, creating evolutionary pressure for invariance.

## Candidate Invariants

### Topological Invariants
- **Betti Numbers**: β_k for topological feature counting
- **Persistent Homology**: Birth/death patterns of topological features
- **Euler Characteristic**: χ(G) = |V| - |E| + |F| for attention graphs

### Dynamical Invariants
- **Lyapunov Exponents**: Stability measures for chaotic dynamics
- **Correlation Dimensions**: Fractal structure characterization
- **Critical Exponents**: Phase transition behavior quantification

### Information-Theoretic Invariants
- **Mutual Information Scaling**: I_{S_n(M)}(L_i; L_j) = I_M(L_i; L_j) + O(log n)
- **Fisher Information Metric**: Scalar curvature R satisfies R_{S_n(M)} = n^{-2/d} · R_M + O(n^{-4/d})

## Mathematical Formalization

### Scale-Invariant Observables

A functional I: M → ℝ is scale-invariant of order α if:

```
I[S_n(M)] = n^α · I[M] + o(n^α)
```

When α = 0, we have exact scale invariance.

### Fixed Point Analysis

For model parameters g = (g₁, ..., g_k), the RG flow equation:

```
dg_i/d(log b) = β_i(g₁, ..., g_k)
```

At fixed point g*, β_i(g*) = 0. The eigenvalues λ_i of the linearized beta function determine scaling dimensions: y_i = -λ_i / log b.

### Conservation Laws

Scale symmetry implies conservation of weighted depth norm:

```
D = ∑_l l · ||W_l||_F²
```

This quantity remains preserved under scale transformations in critical regimes.

## Operational Implementation via SOSAE

Self-Organizing Sparse Autoencoders provide operational scale-invariant feature discovery through exponential position penalty:

```
Loss = (1+α)^k · h_i + |h_i|
```

where:
- **h_i**: activation magnitude of feature i
- **k**: position index of feature i in sorted importance ordering
- **α**: penalty growth rate (typically 0.1-0.5)

The exponential form (1+α)^k implements discrete RG transformation by:
- Exponentially suppressing high-index features (k large) that represent fine-grained, non-critical details
- Preserving low-index features (k small) that capture coarse-grained, scale-invariant structures
- Creating a natural hierarchy analogous to RG blocking, where each increment in k corresponds to integrating out degrees of freedom at finer scales

This mechanism:
1. Implements discrete RG transformation eliminating non-critical features
2. Identifies fixed points as scale-invariant observables
3. Organizes features into universality classes

## Testable Predictions

1. **Conservation Accuracy**: Invariants computed on GPT-2-small match GPT-2-large within 5%
2. **Phase Transitions**: Capability jumps coincide with invariant discontinuities
3. **Architecture Universality**: Architectures within the same universality class share discrete/topological invariants (Level 1) and exhibit similar behaviors; continuous invariants (Level 3) may be architecture-specific
4. **Training Dynamics**: Models learn to preserve invariants early in training
5. **Scaling Laws**: Power-law relationships between invariants and model size

## Connection to Subliminal Learning and Steering

The central insight unifies three phenomena:
- **Linear Directions = Scale Invariants = Subliminal Carriers**

This equivalence suggests:
- Steering vectors identified in small models predict corresponding directions in larger models
- Subliminal information pathways correspond to scale-invariant mathematical structures
- Mathematical invariants remain conserved across model scales within predictable tolerances

## Theoretical Limitations

- Empirical validation required for all conservation claims
- Scaling laws may be architecture or data-dependent
- Discrete neural computation may not support continuous invariants
- Model-specific behaviors may dominate over universal patterns

## Practical Applications

### Computational Efficiency
- Analyze small models to understand large models
- Reduce interpretability analysis costs by orders of magnitude
- Enable real-time analysis through invariant monitoring

### Predictive Capability
- Forecast emergent capabilities before manifestation
- Identify critical training phases through invariant tracking
- Design architectures with specific capability profiles

### Safety Assessment
- Predict welfare-relevant properties through invariant analysis
- Monitor for dangerous capability emergence
- Design targeted interventions based on invariant modification

## Mathematical Assessment

This framework provides:
- Formal approach to multi-scale interpretability
- Testable hypotheses about conservation properties
- Connections to established physics and mathematics
- Design principles for interpretable AI systems

The approach transforms interpretability from post-hoc analysis to predictive science, enabling design of inherently interpretable systems through mathematical constraints rather than algorithmic fixes.