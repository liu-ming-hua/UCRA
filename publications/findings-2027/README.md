# UCRA — Findings of AAMAS 2027

**When Should LLM Reasoning Consult Another Model? Uncertainty-Guided Cross-Source Response Acquisition**

Minghua Liu and Zichuan Lin

- [Author manuscript](ucra_findings_author_version.pdf)
- [Supplementary material](ucra_supplementary.pdf)
- [Reference implementation](../../README.md)

Accepted to Findings of AAMAS 2027. This author revision incorporates the
controlled source comparison, strongest-model controls, warm-start and helper
sensitivity analyses, and a revised method diagram. The supplement contains the
detailed protocols and additional results.

Publication status: author version, revised 2026-12-22. Publisher DOI, author
contact metadata, and final production checks are pending. These files are not
the publisher's version of record. Updates will be identified in Git history.

The main result is a paired comparison from identical warm states: the predefined
helper improves accuracy over approximately cost-matched target continuation by
2.37 percentage points. The three-response gate is an agreement test. An advantage
over fixed Phi-4 from scratch at the same proxy cost is not established by the
current confidence interval. See the paper for the distinct comparison protocols.

## Citation

```bibtex
@misc{liu2027ucra,
  title = {When Should LLM Reasoning Consult Another Model? Uncertainty-Guided Cross-Source Response Acquisition},
  author = {Liu, Minghua and Lin, Zichuan},
  year = {2027},
  note = {Accepted to Findings of AAMAS 2027; author version},
  url = {https://github.com/liu-ming-hua/UCRA/tree/main/publications/findings-2027}
}
```

The paper and supplement carry their stated CC BY 4.0 license; the reference
implementation retains the repository's MIT license. This directory contains
public reading copies only; manuscript working files and internal research logs
are maintained separately.
