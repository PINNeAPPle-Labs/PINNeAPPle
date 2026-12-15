`render_field` drew one scalar on one instant. A result is as often a vector (the flow), a tensor (the stress) or a
trajectory (the transient), and on a 1-D domain it produced no picture at all — only the VTU.

It is now the one entry point for a field. `kind="auto"` reads the width of what the model returned (1 column a
scalar, 2 or 3 a vector, 6 or 9 a tensor) and an explicit `kind` overrides it; a vector is drawn as its magnitude
with the arrows over it on a 2-D grid, a tensor as its Frobenius norm with all its components kept in the VTU, a 1-D
domain as a profile — and, because a VTU has no 1-D points, as a mesh on `y = 0` rather than a file with the column
dropped. A width it cannot interpret, 4 columns being as likely to be two vectors as a 2-D tensor, stays a scalar
picture instead of being given a label the data does not support. `trajectory=` with `times=` writes every instant
and joins the frames into a GIF and, when `ffmpeg` is on `PATH`, an MP4.

The other half is the part that was missing on the way out. A path is not evidence: a PNG of the right size can be a
blank canvas, an MP4 can be one frame of background, a GLB can be a mesh of zero extent, a VTU can name a field that
is all zeros, and an HTML viewer can be a page whose model never loaded. All of those open, and all of them would be
reported as pictures of a result.

`pinneapple_tools.visualization.artifacts.verify` reopens the bytes and measures them: a VTU through meshio (points,
cells, arrays, and with `expect=` the arrays compared to the values that were written), a PNG through Pillow (size,
distinct colours, pixel spread), a GIF's frame count, an MP4 through ffprobe (frames, duration, codec), a GLB's header
and JSON chunk with the extent every POSITION accessor declares, and a page's payload. `verify_in_browser` opens the
self-contained viewer in headless Chromium, records `pageerror`s, waits for `window.studio`, reads the canvas size and
screenshots it — and measures the screenshot, so a page that renders only its background fails.

Both are on `pp.visualize`, and a missing dependency (Pillow, ffprobe, playwright) leaves the check failed with the
reason, never passed.
