# Scale-Invariant Interpretability

Experimental protocol investigating whether mathematical structures in small neural networks predict behaviors in larger models.

## Overview

This research addresses a fundamental challenge in AI safety: **mechanistic interpretability does not scale**. Analyzing a 1M parameter model requires hours; a 1B parameter model requires weeks; a 175B parameter model becomes intractable.

We propose that mathematical invariants computed from small models remain conserved in larger models, enabling efficient cross-scale analysis.

### Core Hypothesis

Three previously separate phenomena may be manifestations of the same mathematical objects:

1. **Activation Steering**: Linear directions that predictably modify model behavior
2. **Subliminal Learning**: Information transmission through non-semantic patterns
3. **Scale Invariance**: Mathematical structures preserved across model scales

If true, this would enable tractable interpretability at scale through analysis of smaller proxy models.

## Research Questions

1. Do specific mathematical invariants (topological, dynamical, information-theoretic) remain conserved across transformer scales?
2. Can behavioral steering vectors identified in small models predict equivalent directions in larger models?
3. Do subliminal information carriers correspond to scale-invariant mathematical structures?
4. Can phase transitions in capabilities be predicted through invariant discontinuities?

## Directory Structure

The project contains [README.md](README.md) (this file) and [proposal.md](proposal.md) (complete research proposal) at the root. The `theory/` directory includes [theory/theoretical_framework.md](theory/theoretical_framework.md) (mathematical foundations) and [theory/experimental_design.md](theory/experimental_design.md) (four-phase validation methodology). The `implementation/` directory contains [implementation/key_functions.py](implementation/key_functions.py) (core analysis functions) and [implementation/test.py](implementation/test.py) (validation pipeline for GPT-2 series).

## Validation Protocol

**Phase 1**: Conservation testing across GPT-2 model series (124M → 1.5B)
**Phase 2**: Cross-architecture universality validation
**Phase 3**: Predictive capability verification
**Phase 4**: Subliminal carrier correspondence analysis

## Expected Impact

### If Positive
- Mathematical foundations for predictive interpretability
- Orders-of-magnitude reduction in analysis costs
- Scalable safety assessment through invariant monitoring

### If Negative
- Valuable constraints on interpretability theories
- Identification of irreducibly scale-dependent aspects
- Clearer understanding of neural computation limits

## Safety Relevance

Scale-invariant analysis could enable:
- **Early detection** of dangerous capability emergence through small-model monitoring
- **Mechanism transfer** of safety properties from interpretable to production models
- **Cost-effective monitoring** without full mechanistic analysis

## Key Concepts

- **Mathematical Invariants**: Topological (Betti numbers), dynamical (Lyapunov exponents), and information-theoretic measures
- **Universality Classes**: Groups of architectures exhibiting similar invariant structures
- **Renormalization Group Framework**: Mathematical framework for understanding cross-scale structure transformation

## Pilot Results

Initial validation runs on GPT-2 (124M) and GPT-2-medium (355M) with real prompts:

- **Lambda ratio drift**: ~10-20% across layers
- **Spectral gap scaling**: ~2-3x between model scales
- **Conservation rate**: ~0.6 (approaching thresholds with breakdowns in mid-layers, suggesting phase transitions)
- **Owl preference shift**: 0.012 (small model) to 0.008 (large model), showing minor behavioral trait variation

These preliminary results suggest partial conservation with scale-dependent effects, warranting full-scale validation across the complete GPT-2 series.

## Status

This is a research proposal and experimental protocol. The implementation contains working validation code with preliminary empirical results.

## Related Work

- Activation steering research
- Subliminal learning (Anthropic, 2025)
- Renormalization group theory in neural networks
- Mechanistic interpretability
