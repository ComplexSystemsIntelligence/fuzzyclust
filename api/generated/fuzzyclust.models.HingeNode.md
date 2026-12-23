> One node of a HingingHyperplaneTree. The two hyperplanes boldsymbolθ_1,boldsymbolθ_2 of the hinge (a single plane for a linear leaf). Hinge function max / min of the two planes, or a plain linear model.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.HingeNode.html

# fuzzyclust.models.HingeNode

classfuzzyclust.models.HingeNode(*theta*, *kind*, *depth*, *n_samples*, *sse*, *rmse*, *condition*, *node_id=0*, *left=None*, *right=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/hinging_hyperplane.html#HingeNode)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One node of a [`HingingHyperplaneTree`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.HingingHyperplaneTree.html#fuzzyclust.models.HingingHyperplaneTree).

Attributes:

**theta**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (2, `n_features` + 1) `or` (1, `n_features` + 1)

The two hyperplanes $\boldsymbol\theta_1,\boldsymbol\theta_2$ of the hinge (a single plane for a linear leaf).

**kind**{“max”, “min”, “linear”}

Hinge function $\max$ / $\min$ of the two planes, or a plain linear model.

**depth, n_samples, sse, rmse, condition**`node`[`statistics`](https://docs.python.org/3/library/statistics.html#module-statistics)

`condition` is the hinge-identification quality $\varrho$ (1 = the hinge split agrees perfectly with the fuzzy memberships).

**left, right**[`HingeNode`] or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Children; `left` receives the samples where plane 1 is active.

hinge_value(*Xe*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/hinging_hyperplane.html#HingeNode.hinge_value)

Value of the node model for extended regressors `Xe`.

plane1_active(*Xe*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/hinging_hyperplane.html#HingeNode.plane1_active)

Boolean mask of the samples on the side of the hinge where plane 1 is active.
