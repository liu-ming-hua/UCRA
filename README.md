<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ucra-wordmark-dark.svg">
  <img src="assets/ucra-wordmark.svg" width="304" alt="UCRA">
</picture>

### Uncertainty-Guided Cross-Source Response Acquisition

**Accepted at AAMAS 2027**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-285DC2?style=flat-square)](https://www.python.org/)
[![MIT license](https://img.shields.io/badge/License-MIT-007C89?style=flat-square)](LICENSE)

[arXiv paper](https://arxiv.org/abs/2612.38239) · [Overview](#overview) · [Quick start](#quick-start) · [Online API](#online-api) · [Source-aware fusion](#source-aware-fusion) · [Citation](#citation)

</div>

## Overview

A target model answers **A** twice. A second model answers **B**. The responses favor A by two to one,
yet the two models disagree. Should the system spend another call on the target or consult a third model?

UCRA assigns two helpers in advance. The target and the first helper answer independently.

- **When to ask.** If all initial answers are valid and agree after normalization, return the
  shared answer. Otherwise, ask the second helper once.
- **How to choose.** Group the valid answers by model. Weight each model's answer distribution
  using its reliability and correlations in correctness, then select the answer with the most support.

[![UCRA pools the initial responses to test agreement. After consulting the second helper, it normalizes responses within each model and adds weighted support for each answer.](assets/ucra-method.png)](assets/ucra-method.pdf)

The diagram shows how the method works for a target sample count $n_T$ chosen before inference.
The paper compares one, two and three target samples in a separate cached analysis.
**The online API uses the first two target samples and one response from the first helper.**
It ignores additional target samples. Once calibrated, the policy uses only final answers,
validity flags and source labels.

## Paper

**[When Should LLM Reasoning Consult Another Model? Uncertainty-Guided Cross-Source Response Acquisition](https://arxiv.org/abs/2612.38239)**

Minghua Liu and Zichuan Lin

The main experiment compares UCRA with target continuation. Both policies start from identical
responses and use the same stopping and scoring rules. Whenever UCRA asks the second helper,
the control spends a similar budget on further target samples. A separate control always asks
the second helper, even when the initial responses agree.

| Policy | Macro accuracy | Mean target-equivalent tokens |
|---|---:|---:|
| Continue sampling the target | 81.85% | 23,429 |
| **UCRA** | **84.22%** | 23,672 |
| Always ask the second helper | 84.22% | 27,444 |

Across five benchmarks and five target models, UCRA gained **2.37 percentage points**
(95% CI [1.21, 3.68]) over target continuation at 1.04% higher mean token cost. Stopping on
agreement saved **13.75%** of that proxy cost compared with always asking the second helper.
The proxy scales generated tokens by model size and does not measure latency or price.
When starting from scratch, the difference versus fixed Phi-4 was 0.93 points (95% CI [−0.49, 2.55]).

## Quick start

Use Python 3.10 or later and [uv](https://docs.astral.sh/uv/). The [CPU demo](examples/toy_ucra.py)
uses cached answers and needs no model download or API key. The core package uses only the Python
standard library.

```bash
git clone https://github.com/liu-ming-hua/UCRA.git
cd UCRA
uv sync --frozen --extra dev
uv run python examples/toy_ucra.py
uv run pytest -q
```

The demo prints both possible acquisition decisions.

```text
unanimous-stop: answer=a entropy=-0.000 clusters=(0, 0, 0) helper_2=False calls=3
cross-source-rescue: answer=b entropy=0.579 clusters=(0, 0, 1) helper_2=True calls=4
```

## Online API

Pass extracted final answers as `Rollout` objects. Call `decide` before requesting a response
from the second helper, then call `finalize` with the available responses. This runnable example
uses a stand-in for the model call and illustrative weights.

```python
from uncertainty_reasoning.policies import UCRAPolicy
from uncertainty_reasoning.types import Rollout

policy = UCRAPolicy(
    target_model="target",
    helper_models=("helper-1", "helper-2"),
    reliabilities={"target": 0.72, "helper-1": 0.76, "helper-2": 0.81},
    evidence_weights={"target": 0.9, "helper-1": 1.0, "helper-2": 1.1},
    entropy_threshold=0.5,
)

def call_helper_2():
    return Rollout(answer="B")  # Replace with a model call on the same question.

target = [Rollout(answer="A"), Rollout(answer="A")]
helper_1 = Rollout(answer="B")
decision = policy.decide(target, helper_1)
helper_2 = call_helper_2() if decision.query_helper_2 else None
result = policy.finalize(target, helper_1, helper_2)
print(result.answer, result.queried_helper_2, len(result.used))  # b True 4
```

Change the first helper's answer to `"A"` to see the three-call path (`a False 3`).
For offline evaluation with all responses already available, use `policy.run_cached(...)`.

## How the uncertainty gate works

For $n$ valid initial responses, let $p_h(a)$ be the fraction in answer class $a$.
The gate uses normalized empirical semantic entropy.

```math
U(h) = -\frac{\sum_a p_h(a)\log p_h(a)}{\log n}
```

With three valid answers, querying when $U(h)>0.5$ is exactly equivalent to querying on
disagreement. The first two entries below come from the target.

| Target | First helper | Entropy | Action at the default threshold |
|---|---|---:|---|
| A, A | A | 0.000 | Return A |
| A, A | B | 0.579 | Ask the second helper |
| A, B | A | 0.579 | Ask the second helper |
| A, B | C | 1.000 | Ask the second helper |

A missing answer or a response marked invalid or truncated triggers consultation regardless of
the threshold. For example, pass `Rollout(answer="", metadata={"status": "truncated"})`.

The sample-count study kept the rule “stop only on valid unanimity.” With four valid responses,
a three-to-one split has normalized entropy 0.406, so a fixed threshold of 0.5 would miss that disagreement.

## Source-aware fusion

In the [online example](#online-api), four responses split evenly between A and B. The target puts all its
support on A. Both helpers support B. With the example weights, **B wins**. If the target
instead answers A and B, it divides its support equally between the two.

For $K$ distinct valid answers with $K\ge 2$, let $q_m(a)$ be the fraction of model $m$'s valid
answers in class $a$. The [implementation](src/uncertainty_reasoning/policies/ucra.py) ranks
answers by a composite log likelihood. The equivalent score below omits terms common to all candidates.

```math
S(a) = \sum_m q_m(a)\, w_m\log\frac{r_m(K-1)}{1-r_m}
```

Here $r_m$ is single-response accuracy and $w_m$ adjusts for correlations between models'
correctness indicators. Estimate both on held-out development data and freeze them before
evaluation. See the [example parameters](configs/ucra_example_parameters.json).

Models with no valid answers contribute nothing. A single valid class wins directly.
If every response is invalid, `result.answer` is `None`.

## Semantic clustering

- [CanonicalAnswerClusterer](src/uncertainty_reasoning/uncertainty/semantic.py) uses
  [deterministic normalization](src/uncertainty_reasoning/evaluation/answers.py) for structured
  answers. For example, `1/2` and `0.5` belong to the same class.
- `BidirectionalEntailmentClusterer` accepts a caller-supplied entailment test for free text.
  It joins answers connected by mutual entailment. The reported benchmarks used the canonical adapter.

## Citation

Use the [provisional BibTeX entry](publications/findings-2027/#citation) or the [arXiv record](https://arxiv.org/abs/2612.38239).

## License

The implementation uses the [MIT License](LICENSE). The paper and supplement carry their
stated CC BY 4.0 license.
