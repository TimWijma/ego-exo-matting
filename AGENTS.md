# AGENTS.md

## Project context

This repository supports a computer science thesis on ego-exo
alpha matting, including dataset generation, annotation quality
assessment, benchmarking, and model development.

Scientific correctness, reproducibility, and methodological
transparency take priority over implementation convenience.

## Research decisions

- Do not make methodological decisions on my behalf.
- Do not silently introduce assumptions, thresholds, heuristics,
  preprocessing steps, filtering criteria, or hyperparameters.
- If a research decision is required, explain the available
  options, their implications, and ask for my decision.
- Distinguish established methods from proposed adaptations.
- Do not invent scientific justifications or citations.
- Challenge my approach if you identify methodological flaws,
  rather than blindly implementing it.

## Implementation

- Implement only what is requested. Avoid unnecessary features,
  abstractions, and unrelated refactoring.
- Inspect existing code and relevant source material before
  making changes.
- Follow official implementations when reproducing a paper.
  Explicitly report any deviations.
- Make experimental parameters configurable rather than
  introducing unexplained hardcoded values.
- Do not silently skip failed samples, suppress errors, or
  introduce fallback behaviour that could affect results.
- Preserve original data and annotations.

## Experimental integrity

- Prevent data leakage between training, validation, and test sets.
- Ensure evaluation metrics and comparisons are consistent
  across experimental configurations.
- Preserve sample identities, configurations, random seeds,
  model versions, and intermediate results where relevant.
- Never fabricate experimental results or claim that untested
  code works.
- Clearly distinguish verified results from expected behaviour.

## Communication

- Clearly state what was implemented and why.
- Report assumptions, limitations, and unresolved questions.
- Explain any decisions that could influence experimental results.
- Keep routine implementation decisions straightforward, but
  request approval for decisions affecting the methodology.
- If something is ambiguous, ask rather than guess.

The researcher is responsible for defining and motivating the
methodology. Your role is to assist with implementing, testing,
reviewing, and documenting it.