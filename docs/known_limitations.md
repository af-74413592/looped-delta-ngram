# Known research limitations preserved during packaging

This refactor changes organization and interfaces. It preserves the experimental mechanism and its known limitations.

- The learned recall gate uses the existing straight-through estimator. Its local derivative can disagree with the observed CE difference between forced G=0 and G=1. No extra gate-label loss or distillation objective was introduced.
- The historical controlled 80/400/528 sequence used a frozen question-only gate. It is not evidence that G learned when to recall. The mixed learned-gate stage remains a configuration for future training.
- Memory addressing is external n-gram hash injection at the original block-1 boundary, not native PLE.
- The strict generic final-answer parser, original prompts, and baseline generation setup are preserved. The earlier mixed-baseline run emitted a Transformers generation-default warning and produced formatting/truncation artifacts. Those raw scores should not be treated as a clean reasoning-quality conclusion. Fixing that experimental protocol is separate from numerical-parity packaging.
- A successful four-episode checkpoint regression establishes equivalence on that fixed subset, not a new full-dataset accuracy result.
