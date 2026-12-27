# REUSE licensing metadata

The repository is adopting the [REUSE Specification](https://reuse.software/)
to make file-level licensing and copyright information machine-readable.
The project license remains [Apache-2.0](../LICENSE); existing notices and
third-party licensing terms must be preserved.

To inspect the current status locally, install the same tool version used by CI
and run the audit from the repository root:

```bash
python -m pip install reuse==6.3.0
reuse lint
```

The initial audit is informational: most files still lack REUSE-readable
copyright information, and the origins and terms of some files need review.
The CI job reports a warning when the audit does not pass; a green job does not
mean the repository is REUSE-compliant. Do not assign copyright holders or
license terms to files without evidence, and retain existing file headers and
notices when adding metadata.

For files that cannot carry headers, use a `.license` sidecar or an explicit
annotation in [REUSE.toml](../REUSE.toml), following the REUSE documentation.
Add the corresponding license text under `LICENSES/` for every SPDX license
used. Review file provenance and resolve the remaining audit findings before
making `reuse lint` a required CI check.

## Known items to review

- [NOTICE.md](../NOTICE.md) states that TurnkeyML started from code of the
  MLAgility and GroqFlow projects, licensed under the MIT License
  (Copyright 2023 Groq Inc.), without naming the files. Identify the files that
  still contain such code; they need `MIT` alongside `Apache-2.0` and
  `LICENSES/MIT.txt`.
- NOTICE.md also credits the Microsoft lemon emoji from
  [fluentui-emoji](https://github.com/microsoft/fluentui-emoji) as an icon.
  Identify the file and its license before annotating it.
- `models/` holds 1,359 Python scripts that build public models (for example
  from timm, torchvision and torch hub). Confirm whether they were written for
  this project or copied from elsewhere.
- Binary assets need an annotation in `REUSE.toml` once their origin is known:
  `img/basic_demo.gif`, `img/classic_demo.png`, `img/favicon.ico`,
  `img/llm_demo.png` and `examples/turnkey/cli/onnx/hello_world.onnx`.
