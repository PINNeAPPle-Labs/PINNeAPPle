The single-page three.js viewer and the GLTF/MP4 exports were shipping without anyone having opened them: the phase's
blocker was literally "no browser automation run in this session". Playwright is installed and its bundled Chromium
launches here, so the question is now answered by a test rather than deferred.

`verify_in_browser()` opens the viewer from `file://` — the single self-contained page, which is the one that will be
mailed or attached to a report — waits for `window.studio`, fails on any `pageerror`, requires a canvas, and measures
the screenshot it takes, so a blank render is a failure and not a picture. `verify()` reads the GLB container
(magic, JSON chunk, mesh and primitive counts, and the extent each POSITION accessor declares) and the MP4 with
ffprobe (frames, duration, codec); a zero-extent mesh and a one-frame clip are both caught.

The test builds a real case — a 12x12 plate with a field that varies over it — and checks that the GLB's three spans
are the plate's own 2 x 1 x 0 and that its vertex count is the plate's, that the page carries the field's name and
values, that the browser draws it, and that six frames of turntable come out as an animation.
