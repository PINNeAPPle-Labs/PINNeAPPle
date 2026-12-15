- **Docs:** `scripts/program/linkedin_document.py` builds a fourteen-page walkthrough for people meeting the library
  for the first time: nine chapters — train a surrogate, run a simulation and read what it wrote, uncertainty on a
  prediction from a model trained elsewhere, VeriPhysics, generate CAD, read a drawing that arrived, build a mesh,
  a digital twin, and Blender or the browser — each with the code and the output that code printed. Nothing is written
  for the occasion: every block is lifted from a template that `scripts/program/usage_check.py` executes, and each
  chapter is paired with the output *of its own block* rather than the first in the file. The page follows the site's
  palette (ink `#262626`, blue `#3fa9dc` for what runs, orange `#e07a3c` for what refuses) and opens on a dark
  masthead. The PDF lands in `~/Downloads/PINNeAPPle-walkthrough.pdf`; the post text that goes with it is
  `docs/program/usage/linkedin-post.md`.
