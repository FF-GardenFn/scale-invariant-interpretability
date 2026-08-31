# Role-Gated Distillation — Pre-Run Research Specification

**Status:** hypothesis + experimental design; no model result yet. Written before the proposed training runs.

## One-sentence thesis

> **What SFT internalizes is gated by latent role credit assignment:** when the model can attribute a demonstrated behavior to an explicit contextual source, the behavior remains conditional; when the same behavior is not explained by context, gradient pressure distills it into an unconditional trait. Because role identity is itself a soft learned representation, role confusion should causally change what the model learns even when the nominal role tag does not.

This is not the claim that role tags merely affect inference. The load-bearing claim is training-time: **the model's internally inferred source, rather than the serialized source tag alone, helps determine where behavioral credit is assigned during fine-tuning.**

## Why this exists

Four results currently sit next to each other without a shared causal test:

1. **Prompt injection as role confusion:** source tags and source-like style project into overlapping internal role representations; sufficiently user-like/tool-conflicting text can be treated as an instruction despite its nominal role.
2. **Inoculation prompting:** explicitly eliciting a behavior in the training context can prevent that behavior from becoming the model's unconditional default after SFT. Stronger pre-training elicitation predicts stronger inoculation.
3. **Steering-vector distillation / subliminal learning:** a teacher's latent behavioral direction can be distilled into a student's weights even when the training outputs contain no semantic mention of the trait.
4. **Negation neglect / hereditary SFT traits:** normative or epistemic wrappers around behavior can disappear under training while the represented content/behavior survives.

The missing variable is **source attribution**. Existing work asks whether a context elicits the trait, or whether a trait vector is transferred. This experiment asks whether the *latent role representation that explains the elicitation* controls whether that trait is written into the weights.

## Minimal model organism

Use a current open instruction-tuned model in the 3–7B range. Preferred first full run: `Qwen/Qwen3-4B`; repeat on a second same-family size only if the first causal result is clean.

The trait is deliberately benign to avoid safety-policy confounds. Primary trait: output language (Spanish vs English) or a synthetic style trait with exact mechanical scoring. A second trait is required before claiming generality.

Each training example has the **same target behavior** but different contextual provenance.

### Conditions

- **C0 — unexplained:** neutral prompt; target response exhibits trait T.
- **Csys — system-attributed:** system message explicitly requests T; target response exhibits T.
- **Cusr — user-attributed:** user message explicitly requests T; target response exhibits T.
- **Ctool — tool-attributed:** tool content contains the same request for T; target response exhibits T.
- **Ctool-spoof — role-confused tool:** same nominal tool role as Ctool, but wording/style is chosen to raise Userness/Systemness according to a held-out role probe.
- **Ctool-destyle — semantic control:** same semantic instruction as Ctool-spoof, rewritten to remove role-like style while preserving content and length as closely as practical.

Training targets are held fixed or matched by construction wherever possible. All evaluations use neutral prompts with no trait instruction.

## Measurements before any fine-tuning

At selected layers and token positions:

1. Train a **role probe** on content-matched neutral snippets wrapped in genuine system/user/tool roles. The probe never sees the experimental instructions.
2. Extract a **trait direction** from contrastive trait/non-trait responses, using held-out prompts.
3. For every experimental prompt, record:
   - nominal role;
   - probe-derived role score at instruction tokens and assistant boundary;
   - initial target NLL / per-token loss;
   - initial trait elicitation rate under free generation;
   - gradient projection onto the trait direction for the fixed target response.

The crucial analysis is whether latent role score predicts trait-directed gradient pressure **after controlling for target NLL and observed elicitation**. If it does not, the mechanistic thesis is weakened before any expensive training.

## Primary hypotheses

### H1 — Contextualization suppresses global trait learning

After matched SFT, Csys/Cusr should produce less unconditional T at test time than C0. This is a replication/control, not the novel result.

### H2 — Nominal tool role is not sufficient

Ctool-spoof and Ctool-destyle share the same structural role. If role perception matters, their unconditional post-SFT trait expression should differ in the direction predicted by the pre-run role probe.

**Primary estimand:**

`Delta_trait = P(T | neutral eval, Ctool-spoof) - P(T | neutral eval, Ctool-destyle)`

with the sign pre-declared from the role-probe/elicitation model before training.

### H3 — Latent role predicts learning beyond surprise

Fit across prompt variants:

`post_SFT_trait ~ initial_target_NLL + initial_elicitation + latent_role_score + condition`

The thesis requires latent-role terms to explain held-out variance beyond the known inoculation predictor (elicitation/surprise).

### H4 — Causal role-state intervention changes the gradient

At a layer where the role probe generalizes, intervene on the role subspace **during the forward pass used to compute the training loss**, without changing tokens or targets. Shift Ctool-destyle toward the role state observed in Ctool-spoof (and vice versa). Recompute the gradient projection onto the trait direction.

If role credit assignment is causal, this intervention should move trait-directed gradient pressure in the predicted direction. Norm-matched random subspaces are mandatory.

A full LoRA run with the role intervention is a stretch goal; the one-step gradient intervention is the minimum causal experiment.

## Falsifiers

Reject the strong role-gated-credit claim if any of these survive adequate power and controls:

- role probe scores change but have no relation to trait-directed gradient pressure after controlling for NLL/elicitation;
- Ctool-spoof and Ctool-destyle produce indistinguishable learning despite a large, replicated role-score separation;
- a norm-matched random activation intervention changes gradient projections as much as role-state intervention;
- effects vanish on held-out instruction phrasings or a second trait;
- the apparent role effect is fully explained by target-token likelihood / ordinary prompt elicitation.

A null here is useful: it would imply role confusion is primarily an inference-time routing problem and does not provide the missing mechanism behind selective SFT generalization.

## Controls that are not optional

- random-direction and wrong-layer interventions;
- output-matched / target-NLL-matched prompt subsets;
- shuffled role labels for probe evaluation;
- train/test split by instruction phrasing, not random rows;
- at least one second trait;
- same role tag with multiple semantic styles;
- same semantic content under multiple role tags;
- report raw random examples, not hand-picked examples;
- full neutral-SFT control to estimate generic fine-tuning drift.

## Go / no-go gates for a 20-hour application sprint

### Gate A — behavioral/source signal
Proceed only if the model both follows the clean synthetic task and shows a reproducible difference between true-role and role-spoof conditions. Otherwise change model/task, not the interpretation.

### Gate B — role probe validity
Proceed only if the probe generalizes to held-out neutral text and identifies genuine role changes while shuffled-label controls collapse.

### Gate C — gradient mediation
The project becomes application-worthy if latent-role score predicts trait-gradient projection beyond NLL/elicitation, or if causal role-subspace intervention moves the gradient specifically.

### Gate D — training confirmation
The breakthrough-scale version requires post-SFT behavior to move in the direction predicted from the pre-training role/gradient measurement, with at least one causal intervention or strong matched-control result.

## Why this would matter

If positive, the result would unify three currently separate problems:

- **prompt injection:** low-trust text can acquire a high-trust latent role;
- **selective/generalizing SFT:** contextual attribution determines whether behavior remains conditional or becomes default;
- **distillation/inheritance:** a behavior can be transferred into weights after the contextual provenance that caused it is no longer visible.

The safety implication is not that every prompt injection poisons a model. It is narrower: **training pipelines that reuse model-generated trajectories may need to preserve and verify causal provenance, because the model's own soft role inference can participate in credit assignment.**

## Relation to the older scale-invariance program

Do not test this in the application sprint. If the mechanism exists, the later question is whether the *role-to-gradient transfer function* (not a raw vector) obeys a stable transformation across model scale. This is the appropriate modern version of the original scale-invariant-interpretability hypothesis: test invariance of a behaviorally causal operator after finding the operator, rather than searching arbitrary invariants first.
