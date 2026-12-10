- **Behavior:** a plugin whose declared `name` differs from the entry-point name it is installed under is now refused
  at the contract stage with both names in the message (#1472). The contract always said the two must agree, but the
  loader dropped the declared name and loaded the plugin as the entry point, so `entry = "openfoam"` with
  `class OpenFOAM(Plugin): name = "openfoam2"` came back `ready` and `find()` answered under a name nothing else used.
