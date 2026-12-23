# Branch inventory and contributor navigation

Snapshot: **2026-12-23**, comparing to `main` at [fb3572e](https://github.com/PINNeAPPle-Labs/PINNeAPPle/commit/fb3572e12f67e3293bb106577aced61b58b2fb27). This register is historical, not a live roadmap. The [live branch list](https://github.com/PINNeAPPle-Labs/PINNeAPPle/branches) is authoritative. The documentation branch that holds this inventory was created after the snapshot.

## Which branch should I use?

For normal contributions use the current `main`, clone your fork, then create a small focused branch. Start with the [Contributor Hub](https://github.com/PINNeAPPle-Labs/PINNeAPPle/issues/3759). Release, feature, fix, experiment, staging, automation and archive branches are not newcomer entry points. Historical branches preserve research and engineering history; nothing was deleted, renamed or merged as part of this inventory.

## Snapshot summary

- 269 branches total, including main.
- 16 branches are behind the chosen main commit with zero commits ahead (ancestral history).
- 242 diverged branches have one or more commits not reachable from that main commit.
- 10 comparisons returned **no common ancestor** (separate histories); commit counts are not available from this comparison.

Ancestry is not the same as content equivalence or PR merge status: squash/cherry-pick can put equivalent changes in main without preserving commit IDs. A branch ahead of main is not necessarily an active project, and an ancestral branch is not automatically safe to delete. These metadata are never a deletion authorization.

## Read branch names as context, not instructions

Common prefixes: `feat/` feature work, `fix/` bug fixes, `docs/` documentation, `benchmarks/` or `repro/` scientific experiments, `release/` publishing, `dependabot/` dependency proposals, `archive/` or `backup/` historical snapshots, `zoo-staging/` staging, `gh-pages` publishing. Prefixes describe naming patterns only; they do not certify current ownership, validity or deployment. Use the original issue/PR for decisions. 

## Ancestry register

| Branch ref | Name family | Status versus main snapshot | Commits ahead | Commits behind |
| --- | --- | --- | ---: | ---: |
| `archive/defense-prototype` | archive | diverged | 127 | 3052 |
| `archive/session-2026-11-04/local/step-blender` | archive | diverged | 65 | 3060 |
| `archive/session-2026-11-04/local/step-brep` | archive | diverged | 58 | 3062 |
| `archive/session-2026-11-04/local/step-diag` | archive | diverged | 61 | 3061 |
| `archive/session-2026-11-04/local/step-study` | archive | diverged | 70 | 3059 |
| `archive/session-2026-11-04/local/v1-deprecation` | archive | diverged | 79 | 3057 |
| `archive/session-2026-11-04/wip/aero` | archive | diverged | 4 | 3045 |
| `archive/session-2026-11-04/wip/formulate` | archive | diverged | 158 | 3046 |
| `archive/session-2026-11-04/wip/litho` | archive | diverged | 2 | 3045 |
| `archive/session-2026-11-04/wip/reactor` | archive | diverged | 160 | 3046 |
| `archive/session-2026-11-04/wip/surrogate` | archive | diverged | 174 | 3044 |
| `backup/constraint-decision-local-20261127` | backup | diverged | 1 | 2788 |
| `backup/d1-comparacao-local-20261127` | backup | diverged | 3 | 2803 |
| `bench/vs-frameworks` | bench | diverged | 11 | 3160 |
| `benchmarks/3150-curl-hu-coldplate` | benchmarks | diverged | 6 | 736 |
| `benchmarks/3150-pi-deepwflo` | benchmarks | diverged | 4 | 736 |
| `benchmarks/3150-zhu-am-bench-2018` | benchmarks | diverged | 5 | 736 |
| `bio/informed` | bio | diverged | 16 | 3116 |
| `bio/sbinn-results` | bio | diverged | 2 | 3110 |
| `caso/compact-range-figuras-3d-e-campo` | caso | diverged | 1 | 3007 |
| `chore/stop-versioning-generated-files` | chore | diverged | 2 | 3164 |
| `chore/51-descida-typing` | chore | diverged | 1 | 2803 |
| `chores/licencas-registro` | chores | diverged | 1 | 2806 |
| `claude/ahmed-1-library` | claude | diverged | 11 | 3110 |
| `claude/ahmed-2-example` | claude | diverged | 17 | 3093 |
| `claude/ahmed-3-visuals` | claude | diverged | 22 | 3091 |
| `claude/ahmed-body-end-to-end` | claude | diverged | 21 | 3120 |
| `claude/ahmed-figures-wip` | claude | diverged | 2 | 3155 |
| `claude/clever-archimedes-sajlck` | claude | diverged | 218 | 3024 |
| `claude/condensation-falsification` | claude | diverged | 10 | 3158 |
| `claude/design-optimization-1188` | claude | diverged | 189 | 3042 |
| `claude/fixes-1223-1224-1225` | claude | diverged | 179 | 3041 |
| `claude/football-physics` | claude | diverged | 4 | 3157 |
| `claude/freecad-openfoam-pipelines` | claude | diverged | 10 | 3163 |
| `claude/issue-929-afpm` | claude | diverged | 70 | 3079 |
| `claude/issue-929-afpm-app` | claude | diverged | 73 | 3078 |
| `claude/issue-929-afpm-edges` | claude | diverged | 5 | 3077 |
| `claude/issue-929-afpm-tooth-nodes` | claude | diverged | 3 | 3074 |
| `claude/issue-929-edge3d-solver` | claude | diverged | 10 | 3110 |
| `claude/issue-929-renders` | claude | diverged | 1 | 3067 |
| `claude/issue-929-skew-3d` | claude | diverged | 29 | 3103 |
| `claude/issue-929-surrogates` | claude | diverged | 101 | 3068 |
| `claude/issue-929-team7` | claude | diverged | 48 | 3086 |
| `claude/mesh-generation` | claude | diverged | 12 | 3074 |
| `claude/october-apps-into-library-1226` | claude | diverged | 185 | 3040 |
| `claude/physics-condensation-t1` | claude | diverged | 22 | 3167 |
| `claude/physics-learning-verification-t3` | claude | diverged | 35 | 3166 |
| `claude/physics-query-t2` | claude | diverged | 33 | 3160 |
| `claude/planner-keywords-run-draft` | claude | diverged | 8 | 3039 |
| `claude/planner-keywords-run-draft-1246` | claude | diverged | 6 | 3038 |
| `claude/reactor-verify-twin` | claude | diverged | 8 | 3081 |
| `claude/rom-multiphysics-1208-1209` | claude | diverged | 183 | 3042 |
| `claude/workflows-bio-chip-satellite` | claude | diverged | 12 | 3034 |
| `claude/workflows-twin-cfd-structural` | claude | diverged | 8 | 3032 |
| `claude/workflows-vehicles` | claude | diverged | 16 | 3038 |
| `dependabot/docker/apps/playground/python-3.15-slim` | dependabot | diverged | 1 | 3066 |
| `dependabot/github_actions/actions/checkout-7` | dependabot | diverged | 1 | 102 |
| `dependabot/github_actions/actions/setup-python-7` | dependabot | ancestor of main | 0 | 711 |
| `dependabot/github_actions/actions/upload-artifact-7` | dependabot | diverged | 1 | 3066 |
| `dependabot/github_actions/docker/setup-qemu-action-4` | dependabot | ancestor of main | 0 | 2499 |
| `dependabot/pip/numpy-2.2.6` | dependabot | ancestor of main | 0 | 560 |
| `dependabot/pip/python-minor-0a1ee25bd6` | dependabot | diverged | 1 | 9 |
| `dependabot/pip/python-minor-4d0c4d06e1` | dependabot | ancestor of main | 0 | 679 |
| `dependabot/pip/xarray-2025.6.1` | dependabot | diverged | 1 | 9 |
| `dependabot/pip/zarr-2.18.3` | dependabot | ancestor of main | 0 | 2499 |
| `dev/one-command-environment-50` | dev | diverged | 1 | 2920 |
| `docs/directory-navigation` | docs | diverged | 1 | 99 |
| `docs/issue-campaign-2026-11` | docs | diverged | 1 | 3033 |
| `docs/licensing-policy-48` | docs | diverged | 1 | 2922 |
| `docs/mapa-completo-pt` | docs | diverged | 18 | 3118 |
| `docs/notebook-inline` | docs | diverged | 2 | 696 |
| `docs/walkthrough-front-door` | docs | ancestor of main | 0 | 100 |
| `feat/adaptive-surrogate-campaign-and-check-evidence` | feat | ancestor of main | 0 | 26 |
| `feat/annealing-wang-balancer` | feat | diverged | 1 | 4676 |
| `feat/antenna-3d` | feat | diverged | 1 | 3199 |
| `feat/app-d27-runner` | feat | diverged | 1 | 4018 |
| `feat/app-d30-evidence` | feat | diverged | 3 | 3964 |
| `feat/autolab-aero` | feat | diverged | 8 | 3186 |
| `feat/autolab-agent` | feat | diverged | 15 | 3180 |
| `feat/autolab-dashboard` | feat | diverged | 23 | 3178 |
| `feat/autolab-rover` | feat | diverged | 9 | 3188 |
| `feat/autolab-thermal-twin` | feat | diverged | 7 | 3190 |
| `feat/autolab-thermal-twin-pipe` | feat | diverged | 17 | 3187 |
| `feat/baseline-why` | feat | diverged | 1 | 2836 |
| `feat/benchmark-api` | feat | diverged | 42 | 4220 |
| `feat/benchmark-studies` | feat | diverged | 32 | 4269 |
| `feat/blender-anything-geometry` | feat | diverged | 3 | 9 |
| `feat/cae-contact-frd` | feat | diverged | 5 | 2792 |
| `feat/calculix` | feat | diverged | 8 | 2843 |
| `feat/calculix-contact-capability` | feat | diverged | 4 | 2800 |
| `feat/cartao-gerado` | feat | diverged | 1 | 2867 |
| `feat/cli-reproduzir` | feat | diverged | 1 | 2871 |
| `feat/compact-range-coverage-map` | feat | diverged | 2 | 3009 |
| `feat/compact-range-two-fidelity` | feat | diverged | 3 | 3011 |
| `feat/compressible-passages` | feat | diverged | 6 | 3011 |
| `feat/contact-preset-1507` | feat | diverged | 3 | 2767 |
| `feat/custo-e-escala` | feat | diverged | 5 | 2833 |
| `feat/d1-ativo-e-multifidelidade` | feat | diverged | 2 | 2813 |
| `feat/d1-custo2` | feat | diverged | 3 | 2804 |
| `feat/d1-futebol` | feat | diverged | 1 | 2809 |
| `feat/dados-e-casos` | feat | diverged | 4 | 2811 |
| `feat/data-public-dataset` | feat | diverged | 2 | 2876 |
| `feat/design-study` | feat | diverged | 5 | 2850 |
| `feat/digital-twin-library-mvps-20261115` | feat | diverged | 3 | 3004 |
| `feat/digital-twin-library-wave1` | feat | diverged | 15 | 3004 |
| `feat/dynamics-buckingham-pi` | feat | diverged | 8 | 3100 |
| `feat/dynamics-early-warning` | feat | diverged | 1 | 3093 |
| `feat/dynamics-first-passage` | feat | diverged | 5 | 3106 |
| `feat/dynamics-fisher` | feat | diverged | 10 | 3096 |
| `feat/dynamics-foundation` | feat | diverged | 2 | 3110 |
| `feat/dynamics-integration` | feat | diverged | 4 | 3087 |
| `feat/dynamics-koopman` | feat | diverged | 1 | 3090 |
| `feat/em-fem` | feat | diverged | 1 | 3677 |
| `feat/emachine-wip` | feat | diverged | 1 | 3675 |
| `feat/engineering-agent` | feat | diverged | 5 | 666 |
| `feat/engineering-data-and-solvers` | feat | diverged | 5 | 6 |
| `feat/equal-budget-benchmark` | feat | diverged | 8 | 4391 |
| `feat/experimento-reproduzir` | feat | diverged | 1 | 2874 |
| `feat/fenicsx-le1` | feat | diverged | 1 | 2781 |
| `feat/flow-examples` | feat | diverged | 6 | 3211 |
| `feat/flow-examples-2` | feat | diverged | 33 | 3169 |
| `feat/flow-public-dataset` | feat | diverged | 1 | 2876 |
| `feat/flow-studio` | feat | diverged | 7 | 3211 |
| `feat/fluidsbench-adapter` | feat | diverged | 8 | 3011 |
| `feat/fluidsbench-airfrans-unity` | feat | diverged | 16 | 3011 |
| `feat/formamech-structural` | feat | ancestor of main | 0 | 19 |
| `feat/high-level-lpm-training` | feat | ancestor of main | 0 | 96 |
| `feat/hub-canvas` | feat | diverged | 10 | 3195 |
| `feat/hub-catalogue` | feat | diverged | 1 | 3193 |
| `feat/hub-flow-studio` | feat | diverged | 7 | 3196 |
| `feat/icenode-reproduction` | feat | diverged | 4 | 2991 |
| `feat/industrial-presets` | feat | diverged | 6 | 3189 |
| `feat/industrial-presets-batch2` | feat | diverged | 15 | 3186 |
| `feat/industrial-presets-batch3` | feat | diverged | 39 | 3181 |
| `feat/issue-1084` | feat | diverged | 1 | 784 |
| `feat/lab-car-surrogate` | feat | diverged | 3 | 2810 |
| `feat/lab-experiment-manifests` | feat | diverged | 5 | 3270 |
| `feat/leitura-e-3d` | feat | diverged | 5 | 2834 |
| `feat/llm-qwen-deepseek-kimi` | feat | diverged | 8 | 8 |
| `feat/lpm-attention-and-scale` | feat | diverged | 2 | 2936 |
| `feat/lpm-solver-adapter-gpu` | feat | diverged | 1 | 90 |
| `feat/measured-gaps` | feat | diverged | 1 | 2672 |
| `feat/nucleo-fisico-c` | feat | diverged | 6 | 2817 |
| `feat/numerics-a` | feat | diverged | 8 | 2851 |
| `feat/nvidia-examples` | feat | diverged | 5 | 3195 |
| `feat/nvidia-examples-brep` | feat | diverged | 17 | 3185 |
| `feat/nvidia-examples-robotsim` | feat | diverged | 10 | 3193 |
| `feat/nvidia-examples-services` | feat | diverged | 28 | 3183 |
| `feat/nvidia-examples-worldmodel` | feat | diverged | 41 | 3182 |
| `feat/observatory-ai` | feat | diverged | 6 | 4321 |
| `feat/operator-bundle-exchange` | feat | diverged | 11 | 3 |
| `feat/otimizacao-e-incerteza` | feat | diverged | 9 | 2822 |
| `feat/pendencias-272-297` | feat | diverged | 8 | 2767 |
| `feat/phase-mhd-bridge` | feat | diverged | 4 | 1 |
| `feat/physics-ai-cfd-adapters` | feat | diverged | 7 | 7 |
| `feat/physics-ai-interop-pre-rebase` | feat | diverged | 27 | 3011 |
| `feat/physics-ai-operator-workflows` | feat | diverged | 13 | 7 |
| `feat/physics-ai-stage-map` | feat | diverged | 4 | 2929 |
| `feat/pinneapple-agent-skills` | feat | ancestor of main | 0 | 95 |
| `feat/pinneapple-hub` | feat | diverged | 4 | 3197 |
| `feat/pinneapple-reason` | feat | diverged | 4 | 3198 |
| `feat/plataforma-e-plugins` | feat | diverged | 7 | 2818 |
| `feat/program-usage-templates` | feat | diverged | 1 | 142 |
| `feat/reflector-po-unitcell` | feat | diverged | 8 | 3172 |
| `feat/relatorio-hero` | feat | diverged | 5 | 2783 |
| `feat/remmers-mechanics` | feat | diverged | 6 | 4 |
| `feat/render-field` | feat | diverged | 1 | 2857 |
| `feat/render-realism` | feat | diverged | 10 | 2851 |
| `feat/render-scale-set` | feat | diverged | 7 | 2744 |
| `feat/science-atlas` | feat | diverged | 5 | 3177 |
| `feat/science-integrations` | feat | diverged | 20 | 3173 |
| `feat/science-research` | feat | diverged | 12 | 3175 |
| `feat/seguranca-e-entrega` | feat | diverged | 4 | 2825 |
| `feat/smart-surface-conditioning` | feat | ancestor of main | 0 | 11 |
| `feat/solver-contract` | feat | diverged | 1 | 2789 |
| `feat/structural-serialized-point-surrogate` | feat | ancestor of main | 0 | 54 |
| `feat/studio-backend` | feat | diverged | 17 | 3093 |
| `feat/studio-bevel` | feat | diverged | 3 | 2837 |
| `feat/studio-cinematic` | feat | diverged | 8 | 2844 |
| `feat/studio-coverage` | feat | diverged | 75 | 3080 |
| `feat/studio-input-ranges` | feat | diverged | 2 | 3087 |
| `feat/studio-manufacture` | feat | diverged | 1 | 2835 |
| `feat/studio-mapa-pt` | feat | diverged | 3 | 3098 |
| `feat/studio-outputs` | feat | diverged | 1 | 3090 |
| `feat/studio-solid` | feat | diverged | 4 | 2829 |
| `feat/surrogate-optimize` | feat | diverged | 3 | 2785 |
| `feat/tema-e-figuras` | feat | diverged | 18 | 2834 |
| `feat/tema-exemplos` | feat | diverged | 2 | 2862 |
| `feat/tema-exemplos-2` | feat | diverged | 1 | 2861 |
| `feat/unidades-problema` | feat | diverged | 1 | 2870 |
| `feat/unified-surrogate-experiment-campaign` | feat | ancestor of main | 0 | 40 |
| `feat/unity-integration` | feat | diverged | 7 | 3005 |
| `feat/usd-calculix-fno-3d` | feat | diverged | 17 | 3011 |
| `feat/validacao-cfd` | feat | diverged | 3 | 2810 |
| `feat/validador-dimensional-ood` | feat | diverged | 2 | 2874 |
| `feat/veriphysics-geometry-domain-evidence` | feat | diverged | 5 | 2792 |
| `feat/vvd-vortex-domains` | feat | diverged | 3 | 3011 |
| `feat/x14-distributed` | feat | diverged | 4 | 4629 |
| `feat/x14-distributed-core` | feat | diverged | 4 | 3014 |
| `feat/x15-ppx-artifact` | feat | diverged | 1 | 3013 |
| `feat/x16-registry` | feat | diverged | 2 | 3012 |
| `feat/77-recuperacao-calibrada` | feat | diverged | 1 | 2852 |
| `feat/272-pinn-cavidade` | feat | diverged | 7 | 2794 |
| `feat/965-compact-range-design` | feat | diverged | 3 | 3110 |
| `fix/arena-result-overflow` | fix | diverged | 4 | 3176 |
| `fix/benchmark-findings` | fix | diverged | 16 | 3157 |
| `fix/benchmark-study-hash` | fix | diverged | 4 | 4148 |
| `fix/blas-threads-small-fits` | fix | diverged | 2 | 3177 |
| `fix/budget-study-figure-metric` | fix | diverged | 1 | 3683 |
| `fix/changelog-governance-unreleased` | fix | diverged | 1 | 4221 |
| `fix/deploy-compose-volumes` | fix | diverged | 1 | 4017 |
| `fix/domain-shape-is-the-domain` | fix | diverged | 1 | 2929 |
| `fix/examples-imports` | fix | diverged | 3 | 3090 |
| `fix/fem-box-boundary-mcp` | fix | ancestor of main | 0 | 15 |
| `fix/hub-categories` | fix | diverged | 1 | 3087 |
| `fix/hub-snippet-runs` | fix | diverged | 1 | 3120 |
| `fix/ibm-channel-mass-conservation` | fix | diverged | 1 | 4676 |
| `fix/labstore-smoke-run` | fix | diverged | 1 | 3004 |
| `fix/namespace-map-linalg` | fix | diverged | 1 | 2800 |
| `fix/observatory-lensing-exposure` | fix | diverged | 3 | 4219 |
| `fix/parameter-contains-numeric` | fix | diverged | 2 | 3192 |
| `fix/secret-scan-test-deterministic` | fix | diverged | 1 | 3190 |
| `fix/solve-pde-dtype` | fix | diverged | 1 | 2928 |
| `fix/zoo-hub-publish` | fix | diverged | 1 | 3618 |
| `fix/625-boxes` | fix | diverged | 3 | 2756 |
| `fix/625-shard-root` | fix | diverged | 12 | 2786 |
| `gates/method-status-drift-1884` | gates | diverged | 2 | 2917 |
| `gh-pages` | (standalone) | separate history | — | — |
| `immersed/1-heat` | immersed | diverged | 6 | 3110 |
| `immersed/2-elasticity` | immersed | diverged | 4 | 3102 |
| `immersed/3-elasticity` | immersed | diverged | 2 | 3137 |
| `immersed/3-flow-guide` | immersed | diverged | 9 | 3099 |
| `import/apps-ai` | import | diverged | 3 | 3172 |
| `import/apps-pocs` | import | diverged | 8 | 3163 |
| `import/apps-products` | import | diverged | 6 | 3165 |
| `import/pinn-arena` | import | diverged | 7 | 3170 |
| `local/v1-coverage` | local | diverged | 109 | 3054 |
| `main` | (standalone) | default branch | 0 | 0 |
| `matrix-backup` | (standalone) | diverged | 5 | 2849 |
| `media/app-series-13-30` | media | separate history | — | — |
| `media/feature-posts` | media | separate history | — | — |
| `media/science-post` | media | separate history | — | — |
| `refactor/clean-repository-src-layout` | refactor | ancestor of main | 0 | 103 |
| `release/1.1.0` | release | diverged | 1 | 39 |
| `release/1.1.1` | release | ancestor of main | 0 | 33 |
| `release/1.2.0` | release | diverged | 2 | 2 |
| `repro/deflorio2024` | repro | diverged | 34 | 3118 |
| `repro/gated-xtfc` | repro | diverged | 24 | 3120 |
| `repro/papers` | repro | diverged | 8 | 3163 |
| `repro/pinnsformer` | repro | diverged | 9 | 3077 |
| `repro/schiassi-epi` | repro | diverged | 5 | 3117 |
| `repro/xtfc` | repro | diverged | 15 | 3137 |
| `revisao/1889` | revisao | diverged | 6 | 2877 |
| `revisao-1.0` | (standalone) | diverged | 4 | 776 |
| `studio/i18n-gallery-glossary` | studio | diverged | 1 | 3067 |
| `studio/units-design` | studio | diverged | 2 | 3074 |
| `test/625-root-on-main` | test | diverged | 1 | 2784 |
| `verif-final` | (standalone) | diverged | 1 | 2863 |
| `viz/caption-67` | viz | diverged | 1 | 2917 |
| `viz/turntable-64` | viz | diverged | 1 | 2919 |
| `wip/chebyshev-operators-20261121` | wip | diverged | 1 | 2976 |
| `worktree-agent-a8eb65d00a142de50` | (standalone) | diverged | 3 | 4745 |
| `worktree-pinneapple-orchestration-deploy-admin` | (standalone) | diverged | 208 | 5036 |
| `zoo-staging/airfoil-fields` | zoo-staging | separate history | — | — |
| `zoo-staging/blackhole-riaf` | zoo-staging | separate history | — | — |
| `zoo-staging/cylinder-wake` | zoo-staging | separate history | — | — |
| `zoo-staging/ns-li2021` | zoo-staging | separate history | — | — |
| `zoo-staging/operator-li2021` | zoo-staging | separate history | — | — |
| `zoo-staging/thermal-channel` | zoo-staging | separate history | — | — |
