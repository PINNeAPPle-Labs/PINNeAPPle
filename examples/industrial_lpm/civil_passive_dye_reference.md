# Separate civilian classroom dye transport

This complementary reference resolves passive scalar transport in a closed square with prescribed alternating divergence-free planar flow and **explicit** diffusion. The actual original lab Kenics example uses OpenFOAM/snappyHexMesh on helical elements and documents numerical diffusion only. Its original API and runtime are unchanged. This is not a helical static-mixer geometry, not solved momentum or pressure drop, and not its validation. No chemical reaction or actual industrial equipment claim.

Run `python -m examples.industrial_lpm.civil_passive_dye_reference --out results` in an empty directory. Face velocities from a discrete stream function; no-normal-flow/no-flux boundaries, conservative first-order upwind advection and centered explicit diffusion with CFL check. Actual 20 pairs of stirred and pure diffusion cases on 32×32 cells, 85–168 updates. Native mass residual 1.110e-16, divergence 1.132e-14, no variance increase, final bounds .12751–.86867. Stirring index .07158–.22425 versus matched diffusion .04026–.15023; improvement .00982–.1090 at this resolution, **not validated physical mixing**.

Independent zero-flow cosine diffusion control RMSE from 16→128 cells 2.032e-5→3.496e-7. Stirred representative spatial index 16/32/64/128 .14814/.12581/.11376/.10744; material remaining grid sensitivity (numerical diffusion), not converged. Separate time step at 64, index .113765→.114224 with quarter dt.

Actual 80 epochs, 4673 parameters, grouped 12/4/4 train/dev/locked (train sample stride 4, full locked fields). Train-only standardization and ridge. Locked RMSE .032558 vs ridge .126060, same-parameter direct diffusion-only .089330. **REJECT**, surrogate mass discrepancy .020710 exceeds .001 threshold; coverage 99.05% from dev-only empirical radius, no nominal guarantee with four dev groups. VeriPhysics four passes, one failure, one not-run. No locked tuning or production claim. Three tests and Ruff pass.

Dataset SHA256 `bb96f18af52c4b167b16898624fcb2c482a64deebe7e7e6bc2f4b083a223dd9e`, checkpoint `4166549833e8e956900db14540cdd15a371fe4c8e62cbe8981b92bbab8535bc8`.
