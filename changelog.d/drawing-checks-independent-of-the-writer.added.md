A DXF that opens is not a drawing that is right. An open contour looks closed on screen, a notch that should have
been a hole becomes a face, and a dimension can state 50 mm over a line that measures 44. Each of those opens, and
each would be reported as "the generator produced a drawing".

`pinneapple_design.drawing_checks` reads the file back with `ezdxf` — nothing in the module imports the code that
wrote it — and measures it. Every `LWPOLYLINE`/`POLYLINE` is read for its own closed flag, and the open curves are
then chained end to end: two polylines that meet are one contour, a chain that does not come back to its start is a
gap reported by name, and a hole inside a plate is a second loop. The bounding box is compared with the size the
drawing was asked for, so a 44 mm plate asked to be 50 mm fails with both numbers. Each `DIMENSION` entity's stated
measurement is compared with the distance between the two feature points it annotates — `defpoint2`/`defpoint3`, not
the dimension-line offset, which is what made the first version of this check compare a 10 mm offset against a 44 mm
dimension.

`step_roundtrip()` is the measurement a STEP round trip is supposed to be: build the solid with `cadquery`, measure
its volume, area, face count and bounding box, export, import back, measure again, and report the relative change of
each. A file that appeared is not a file that survived.

Meanwhile the dependencies that made three of the four CAD quality tests skip — `ezdxf`, `shapely`, `cadquery` — are
installed, so those tests run instead of reporting green on a skip.
