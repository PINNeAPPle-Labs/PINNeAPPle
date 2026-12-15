The nine-folder module map lived only in the README, so every other document that talks about the layout — the
architecture guides, the getting-started guide, the agent guide, the usage guide — described it in its own words or
not at all. `docs/architecture/module_map.md` is now the canonical copy: the tree, the three rules behind the
grouping (no folder of one module, every package in exactly one folder, the folder named for what the package does,
not for how it is spelled), the note that two rows are directories rather than importable modules, and the
`pp.advanced` example that shows the import path did not change.

`tests/test_module_map.py` keeps the README's tree identical to it, so the map cannot drift from the copy a reader
meets first, and it fails if a root package is missing or drawn twice, if a folder falls to a single module, or if an
alias is drawn as if it were a peer of the packages.

The guides now point at it instead of restating it: `package_layers.md` and `system_overview.md` say which of the two
views answers which question (where a package is, versus who may import whom), `GETTING_STARTED.md` follows the flat
list `pp.info()` prints with a paragraph on where those packages sit, `AGENTS.md` marks its short layout table as a
shortlist rather than the inventory, and the usage guide — `docs/program/usage/README.md` and the PDF — carries a
"How the library is laid out" section generated from the same document.
