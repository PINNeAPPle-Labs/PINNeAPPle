The engineering review record (#1493) now reaches the reader. `pinneapple_data.review.render_section` renders a
record — or a history of them — as the Markdown section a model card carries, and `render_html_section` renders the
same content for the evidence report, which `pinneapple_veriphysics.evidence_package.render_html` now includes as its
eighth section. Both open by saying that a person's decision is **not** a verification and does not replace the
automated checks, because that is the confusion the record exists to end; a report with no review says so instead of
rendering nothing.

Annotations become checkable against the mesh they name: `annotations_problems` validates the structure (a target, one
of `acceptable`/`suspect`/`incorrect`, a note for anything that is not acceptable) and `validate_annotations` /
`require_valid_annotations` refuse a region pointing at a cell the mesh does not have — the failure being a note
written against indices that a remesh has since renumbered, which still reads as evidence while pointing at nothing.
