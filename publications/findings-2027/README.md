# UCRA

**[When Should LLM Reasoning Consult Another Model? Uncertainty-Guided Cross-Source Response Acquisition](https://arxiv.org/abs/2612.38239)**

Minghua Liu and Zichuan Lin · **Accepted at AAMAS 2027**

[arXiv version](https://arxiv.org/abs/2612.38239) · [Reference implementation](../../README.md)

The paper compares two policies that start from the same responses and stop on
valid agreement. When more evidence is needed, UCRA asks a predefined helper
and the control allocates a similar budget to further target samples. Averaged
equally across 25 benchmark–target pairs, UCRA gained 2.37 percentage points in
accuracy at 1.04% higher mean target-equivalent token cost. In a separate comparison starting from scratch,
the confidence interval for the difference against fixed Phi-4 included zero.

The supplement documents the evaluation protocol and additional controls.
These author copies were revised on December 22, 2026. The publisher DOI is pending.

## Citation

```bibtex
@misc{liu2027ucra,
  title = {When Should LLM Reasoning Consult Another Model? Uncertainty-Guided Cross-Source Response Acquisition},
  author = {Liu, Minghua and Lin, Zichuan},
  year = {2026},
  note = {Accepted at AAMAS 2027},
  eprint = {2612.38239},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2612.38239}
}
```

The paper and supplement carry their stated CC BY 4.0 license. The reference
implementation uses the repository's MIT license.
