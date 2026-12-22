# Genesis: first engineering hypothesis

## Scope

Build a falsifiable cognitive-system prototype, not a chatbot claiming subjective experience.
The present implementation is deterministic, small, and **not yet** a pretrained language model
or a biologically realistic neural network.

## Proposed domains

- **Perception**: sensory vector encoding; the language model can later supply an
  initial information channel without becoming the ultimate decision-maker.
- **Association**: connect currently active patterns to other patterns.
- **Evaluation**: estimate significance and error, not a single immutable global reward.
- **Prediction**: learn expected outcomes.
- **Reflection**: compare predicted and observed results, eventually inspect historical
  decisions and revise learning policies.
- **Memory**: retain full episodes; decay accessibility rather than automatically deleting
  original records.

## Communication and development

Each region owns distinct parameters and exchanges **numeric signals**, not natural-language
messages. The first prototype uses simple linear adaptive regions and explicit routing.
Later experiments should test learned routing, recurrent dynamics, learned encoders,
non-verbal latent compatibility, multi-timescale state, long-term consolidation,
individual region objectives, and checkpoint restoration.

A language model may act as an initial teaching / sensory interface, but its assertions
must not automatically become the system's ground truth.

## Empirical gates

1. Repeated experience must alter predictions measurably.
2. Errors must leave queryable episodes; successful predictions must be recorded too.
3. Rehearsal must increase accessibility; elapsed time must reduce accessibility without
   silently deleting episodes.
4. Removing a region should produce a measurable and explainable behavioral difference
   once independent region tasks are introduced.
5. Tests must distinguish real learning from fixed scripted outputs.
6. Human-readable self-reports must not be used as evidence of consciousness.

## Current limitations and deliberate next steps

The initial regions use homogeneous linear models, so specialization is a *label and
objective*, not yet a distinct learned representation. Region processing is feed-forward,
not recurrent, and the reflection output is only a provisional signal computed before
learning. Memory currently lives in RAM and has no checkpoint persistence. There is no
LLM integration, external sensor connection, GPU acceleration, autonomy daemon, or
credible general cognition claim. These are future experiments, not completed features.

The next milestone should add persistent, versioned episodes and reproducible replay,
then test recurrent communication and learned inter-region adapters under strict CPU/GPU
budgets before introducing an LLM.
