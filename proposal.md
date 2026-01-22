# Scale-Invariant Interpretability: Testing Conservation of Spectral Invariants Across Model Scales

## Abstract

We propose testing the testable hypothesis that spectral and information-theoretic invariants computed from neural network activations exhibit approximate conservation across model scales. This investigation addresses computational tractability challenges in mechanistic interpretability by examining whether analysis of small models can predict structures in larger models. Our protocol focuses on measuring spectral properties (eigenvalue ratios, gaps), alignment metrics (Procrustes analysis between eigenvectors), and information measures (mutual information on probe sets) across the GPT-2 model series. The research aims to establish whether activation-steering directions align with invariant subspaces and maintain statistical properties across scale transitions, providing empirical foundations for efficient interpretability analysis. We hypothesize that recent findings in subliminal learning (Anthropic, 2025) may relate to these invariant structures serving as carriers of behavioral information, potentially explaining how models transmit traits through seemingly unrelated data—though the mechanistic connection requires empirical validation.

## Background

### Computational Tractability Crisis

Mechanistic interpretability faces prohibitive scaling: analyzing 1M parameter models requires hours, 1B parameters requires weeks, 175B parameters becomes intractable. Current approaches analyze models at their natural scale, limiting interpretability to small systems.

### Proposed Unification

We hypothesize that activation steering, subliminal learning, and scale invariance reflect shared mathematical structures. Behavioral information may encode in scale-invariant features serving as both steering vectors and subliminal carriers. Physical systems near critical points exhibit scale invariance through renormalization group theory; neural networks may operate in analogous critical regimes where similar conservation principles apply.

## Core Hypothesis

We hypothesize that activation-steering directions, scale-invariant structures, and subliminal information carriers represent different manifestations of the same underlying mathematical objects. Specifically, behavioral traits are encoded in scale-invariant mathematical structures that: (1) manifest as linear directions for activation steering, (2) enable subliminal transmission through non-semantic data, and (3) remain conserved or transform predictably across model scales. This unified hypothesis suggests that:

1. Steering vectors identified in small models should align with corresponding eigenvector directions in larger models
2. Spectral properties (eigenvalue ratios, gaps) should remain stable within measurable tolerances
3. Information-theoretic measures should exhibit predictable scaling relationships
4. Conservation breakdowns should correlate with capability phase transitions

## Experimental Design

### Phase 1: Conservation Validation 

**Objective**: Establish empirical evidence for spectral and information invariant conservation across the GPT-2 model series (124M, 355M, 774M, 1.5B parameters).

**Protocol**:
1. **Spectral Analysis**: Compute eigenvalue ratios λ₁/λ₂, spectral gaps, tr(H_λ) from activation covariance matrices
2. **Alignment Metrics**: Calculate Procrustes analysis and CCA between eigenvectors across model scales
3. **Information Measures**: Measure mutual information on fixed probe sets across scales
4. Test conservation across scale pairs with statistical significance testing
5. Establish tolerance thresholds and identify robust versus fragile invariants

**Optional Extensions**: Topological invariants (Betti numbers), dynamical invariants (Lyapunov exponents)

**Success Criteria**: 
- Invariance correlation: r ≥ 0.9
- Ratio stability: λ₁/λ₂ drift ≤ ±7%
- Alignment: mean cosine ≥ 0.85

### Phase 2: Subliminal Carrier Validation

**Objective**: Test whether identified invariants correlate with subliminal transmission strength and validate the unified phenomenon hypothesis.

**Subliminal Transmission Strength Definition**: Measured as the behavioral trait transfer magnitude between models when exposed to non-semantic carrier data. Operationally: ΔP = |P_target(trait|carrier) - P_baseline(trait)|, where P_target is the probability of trait expression after carrier exposure and P_baseline is the pre-exposure baseline. Units: probability difference (0-1 scale).

**Protocol**:
1. Test whether identified invariants correlate with subliminal transmission strength across model pairs
2. Validate that invariant preservation predicts trait transfer capability between models
3. Demonstrate that models in the same universality class (sharing invariants) can exchange behavioral traits
4. Measure alignment between subliminal carriers and spectral invariant directions

**Success Criteria**: Strong correlation (r ≥ 0.8) between invariant preservation and subliminal trait transmission, with models sharing invariants demonstrating measurable trait exchange capabilities.

### Phase 3: Cross-Architecture Universality 

**Objective**: Test whether invariant conservation extends across different architectural families, supporting universality class predictions.

**Protocol**:
1. Compare transformers, recurrent networks, and hybrid architectures at matched parameter counts
2. Test invariant transfer predictions between architectures
3. Validate universality class assignments through clustering analysis
4. Map architecture-specific versus universal invariant behaviors

**Success Criteria**: Demonstration that models within predicted universality classes share invariant values within 10% tolerance, regardless of architectural differences.

### Phase 4: Predictive Capability Validation 

**Objective**: Demonstrate practical utility through prediction of large-model behaviors from small-model invariant analysis.

**Behavioral Capabilities**: Task performance metrics (MMLU accuracy, coding benchmarks), perplexity on domain-specific corpora, emergence thresholds for reasoning tasks, and steering vector effectiveness.

**Protocol**:
1. Train predictive models (ridge regression, gradient boosting, shallow neural networks) mapping invariant vectors to behavioral capability scores
2. Validate predictions on held-out scales (GPT-2-XL, GPT-2-1.5B) and architectures (Llama-2-7B, Mistral-7B)
3. Test intervention effectiveness through targeted invariant modification (±10% perturbations)
4. Compare computational costs against direct analysis methods

**Success Criteria**: Predictive accuracy exceeding 60% for behavioral capabilities, computational speedup exceeding 100x compared to direct analysis.

### Phase 5: Signal Carrier Validation 

**Objective**: Validate that identified spectral directions serve as effective information carriers across model scales.

**Protocol**:
1. Test information transmission capacity along identified invariant directions
2. Measure signal fidelity preservation across scale transitions
3. Validate alignment between signal carriers and behavioral steering directions
4. Assess robustness of signal transmission under perturbations

**Success Criteria**: Demonstration that invariant directions maintain signal transmission properties across scales with correlation ≥ 0.7.

## Expected Outcomes

**Positive Results**: Confirmation establishes mathematical foundations for predictive interpretability and enables design of inherently interpretable architectures through conservation constraints.

**Negative Results**: Failure identifies fundamental limits to cross-scale analysis and which aspects of neural computation are irreducibly scale-dependent.

**Applications**: Early detection of capability emergence via small-model monitoring; principled architecture design for alignment; orders-of-magnitude cost reduction for production-scale interpretability.

## Falsification Criteria

- If invariance correlation r(inv_small, inv_xl) < 0.5 → reject conservation hypothesis
- If 0.5 ≤ r < 0.9 → partial conservation; investigate architecture-specific or regime-dependent effects
- If steering vectors show cosine similarity < 0.5 with invariant eigenvectors → reject alignment hypothesis
- If 0.5 ≤ cosine similarity < 0.85 → weak alignment; examine subset of invariants or specific layers
- If predictive accuracy < 60% → reject practical utility
- If computational speedup < 10x → reject efficiency claims


## References

Theoretical foundation: renormalization group theory, topological data analysis, mechanistic interpretability. Mathematical frameworks: persistent homology, information geometry, dynamical systems theory, Self-Organizing Sparse Autoencoders.

**Key Literature**: Naturally Computed Scale Invariance in the Residual Stream (arXiv:2504.16290, 2025); Scale-Invariance in AI Representation Predicts AI-Brain Alignment (ICLR 2026); On the Scale Invariance in State of the Art CNNs (2021); Learning Invariances in Neural Networks (NeurIPS 2020); Measuring Representational Robustness (ICML 2022).

**Connection**: Validates theoretical predictions in `theory/theoretical_framework.md` and detailed protocols in `theory/experimental_design.md`.