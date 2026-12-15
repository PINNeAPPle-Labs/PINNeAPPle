- **Fixed:** the factory's geometry check now answers the question it is asked -- can this template be built *and
  meshed* -- instead of only whether `cadquery` imports. `pinneapple_design.fitmesh.cad.build_variant` imports
  `trimesh` as well (it reads the STL back to check it is watertight and to compare volumes), so a machine with the
  kernel and without the reader was told the geometry could be prepared and then raised `ModuleNotFoundError` from
  inside the build. `TemplateGeometry.prepare` now degrades to the documented `parameters only` artifact with a
  sentence naming every missing package, and the build raises `CadBackendMissing` (naming what to install) instead of
  a bare import error. `cad.missing_packages()` is the one list both ask, so they cannot drift apart again.
