# Third-party notices

ReLearnCore itself is licensed under the MIT license (see `LICENSE.md`).
Third-party components keep their own licenses.

## Runtime dependencies

- Python 3.x - Python Software Foundation License
- PyTorch - BSD 3-Clause License
- NumPy - BSD 3-Clause License
- Pillow - HPND License
- Tkinter - Python Software Foundation License (standard library, optional UI use)
- OpenCV - Apache 2.0 for the common Python wheel; optional and not required

## Optional network sources

When web lookup is enabled, ReLearnCore queries Wikipedia and Wikidata public HTTPS APIs
without an LLM. Retrieved text stays provenance-labeled and outside owned facts.
Wikipedia text is generally CC BY-SA and requires attribution; keep source URLs
and do not redistribute raw snippets unless you have reviewed the terms.

## Not bundled

- no external LLM weights
- no external chat model files
- no external clone or cloud service
- no model files from other projects
