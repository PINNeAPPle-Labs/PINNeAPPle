# Tests

Use these tests when changing the library. Read [CONTRIBUTING](../CONTRIBUTING.md) and the [source map](../src/README.md) to locate the code you want to improve.

From the repository root, install development dependencies with `pip install -e ".[dev]"`.

```bash
python -m pytest -q tests/test_front_door.py tests/test_module_map.py tests/test_walkthrough_assets.py tests/test_directory_readmes.py
```

For the broader suite, run `python -m pytest`. Some tests need optional Python extras, external solvers, datasets or hardware. Inspect the relevant test and [pytest configuration](../pytest.ini) before running; skipped tests are not evidence of successful execution.

Add or update a focused regression test alongside each behavior change.
