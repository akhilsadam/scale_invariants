# Actions

An action is composed of several tasks, each of which can have multiple runs.
Actions are serial in tasks.
Tasks are parallel in runs.
Actions have a single codebase that is not mutated during runs.

User-submitted asks that can be performed on the data (not equivalent to jobs). Includes:

Single-task, single-run:
- train and test an ML model
- retest a trained model

Single-task, multi-run:
- hyperparameter search (parallel jobs)
- multi-model scan (parallel jobs)

[Chains] Multi-task, multi-run:
- dependent job chains...