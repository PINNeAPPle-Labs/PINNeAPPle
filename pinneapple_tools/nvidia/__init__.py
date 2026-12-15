"""pinneapple_tools.nvidia -- PINNeAPPle with the the GPU vendor stack (the reference operator framework, a simulation platform / OpenUSD, a robotics simulator,
Cosmos, NIM).

PINNeAPPle's part is the physics: the problem, the reference solvers and the checks every result must pass before
anyone uses it. The the GPU vendor part trains (the reference operator framework), shows and simulates (a simulation platform, a robotics simulator), generates
(Cosmos) or answers (NIM). This package holds the glue so the examples in ``examples/nvidia`` stay thin:

``diagram``     architecture figures of a pipeline (who does what; which steps need a GPU or an API key)
``omniverse``   results as OpenUSD stages with fields as primvars, a stage validator and a read-back preview
``isaac``       a robotics simulator-ready articulations (``UsdPhysics``), their checks, and the a robotics simulator runner script
``nim``         a client for NIM microservices (OpenAI-compatible, ``nvext.guided_json``) and a physics guard
``cosmos``      clients for Cosmos world foundation models (``/v1/infer``) and Cosmos Reason, and physics
                checks of a video (ballistic fit, conservation of the tracked object)
``physicsnemo`` small the reference operator framework surrogates (``FullyConnected``) trained and checked the PINNeAPPle way; grid
                operators (FNO, MeshGraphNet) are in ``pinneapple_neural.physicsnemo_bridge``
``brep`` / ``parts``  exact solids from the GPU vendor USD BRep, their volume / area / mass and their geometry checks
``heatsink``    plate-fin heat-sink designs rated by the closed-form network and by a 3-D solve of the base,
                with multi-source, radiation and the exact solid's mass
``coldplate``   a liquid-cooled cold plate with microchannels: the coupled solid/coolant problem the conjugate
                checks and the reacting finite volumes work on
``testing``     a local fake server speaking the NIM / Cosmos HTTP contracts, for tests without a key or GPU
``runinfo``     versions, hardware and timings of a run, and which the GPU vendor components ran
``livelink``    a forecast as an OpenUSD stage with its time samples: written, read back and played without Kit, and
                streamed into a running a simulation platform session, with the forecast's trust record riding in the metadata
``figures``     field panels, check charts, curves

Every the GPU vendor dependency is optional: ``usd-core`` for USD, ``nvidia-physicsnemo`` for the reference operator framework, ``requests``
for the HTTP clients. a robotics simulator, a simulation platform Kit and the Cosmos models need an the GPU vendor GPU; NIM on build.nvidia.com
needs ``NVIDIA_API_KEY``.
"""
