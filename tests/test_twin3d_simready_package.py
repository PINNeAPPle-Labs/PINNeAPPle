"""Offline fixtures for SimReady ingestion: manifest, dependency closure, typed physics metadata, validation
evidence, licence-carrying conversion and the visual/physics separation.

Every fixture is a small package built here with ``pxr``: a folder with ``com.nvidia.simready.packaging.json``, a
main USD layer, a sublayer, a referenced prop layer, a texture, a physics material, a revolute joint, a
``PhysxSchema`` api schema and a ``physxRigidBody:*`` attribute that no published schema defines. Nothing is
downloaded; the online tests are gated behind environment variables and fetch at most one manifest.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from pinneapple_twin3d.lod import build_visual_lods  # noqa: E402
from pinneapple_twin3d.simready_package import (  # noqa: E402
    MANIFEST_NAME,
    SIMREADY_VALIDATOR_ENV,
    read_package,
    read_physics,
    resolve_closure,
    run_simready_profile,
    simready_validator_available,
    validate_package,
)
from pinneapple_twin3d.simready_usd import (  # noqa: E402
    IMPORT_REPORT,
    PHYSICS_METADATA,
    VisualGeometryError,
    attribution_text,
    export_simready_twin,
    import_usd_scene,
    licence_url,
    physics_geometry_source,
    visual_geometry_guard,
)

SHA = "b" * 40


# -- the fixture package ---------------------------------------------------
def _mesh(stage, path: str, points, faces=((0, 1, 2), (0, 2, 3))):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    lo = [min(p[k] for p in points) for k in range(3)]
    hi = [max(p[k] for p in points) for k in range(3)]
    mesh.CreateExtentAttr([Gf.Vec3f(*lo), Gf.Vec3f(*hi)])
    return mesh


def build_package(root, *, with_texture=True, with_physics=True):
    """A SimReady-shaped folder: manifest + main layer + sublayer + referenced prop + texture + physics."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "textures").mkdir(exist_ok=True)
    (root / "props").mkdir(exist_ok=True)
    if with_texture:
        (root / "textures" / "body_basecolor.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)

    prop = Usd.Stage.CreateNew(str(root / "props" / "bolt.usda"))
    UsdGeom.SetStageMetersPerUnit(prop, 0.01)
    bolt = _mesh(prop, "/Bolt", [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [(0, 1, 2, 3)])
    prop.SetDefaultPrim(bolt.GetPrim())
    prop.GetRootLayer().Save()

    base = Usd.Stage.CreateNew(str(root / "geometry.usda"))
    UsdGeom.SetStageMetersPerUnit(base, 0.01)
    _mesh(base, "/Shell", [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)], [(0, 1, 2, 3)])
    base.GetRootLayer().Save()

    stage = Usd.Stage.CreateNew(str(root / "asset.usda"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)   # centimetres: every length below is authored in cm
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    stage.GetRootLayer().subLayerPaths.append("geometry.usda")

    body = _mesh(stage, "/World/body", [(0, 0, 0), (100, 0, 0), (100, 100, 0), (0, 100, 0)],
                 [(0, 1, 2), (0, 2, 3)])
    body_prim = body.GetPrim()
    if with_physics:
        UsdPhysics.RigidBodyAPI.Apply(body_prim)
        UsdPhysics.CollisionAPI.Apply(body_prim)
        UsdPhysics.MeshCollisionAPI.Apply(body_prim).CreateApproximationAttr("convexHull")
        mass = UsdPhysics.MassAPI.Apply(body_prim)
        mass.CreateMassAttr(2.5)
        mass.CreateCenterOfMassAttr((1.0, 2.0, 3.0))
        mass.CreateDiagonalInertiaAttr((0.1, 0.2, 0.3))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        # a vendor attribute and an api schema plain usd-core does not register: both must survive the mapping
        body_prim.CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float).Set(0.05)
        body_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(
            ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysicsMassAPI",
             "PhysxSchema:PhysicsRigidBodyAPI"]))
    bolt_ref = UsdGeom.Xform.Define(stage, "/World/bolt")
    bolt_ref.GetPrim().GetReferences().AddReference("props/bolt.usda")

    steel = UsdShade.Material.Define(stage, "/World/steel")
    material_api = UsdPhysics.MaterialAPI.Apply(steel.GetPrim())
    material_api.CreateStaticFrictionAttr(0.6)
    material_api.CreateDynamicFrictionAttr(0.4)
    material_api.CreateRestitutionAttr(0.1)
    texture = UsdShade.Shader.Define(stage, "/World/steel/texture")
    texture.CreateIdAttr("UsdUVTexture")
    # the texture is reachable only through this asset attribute: the manifest never mentions it
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("textures/body_basecolor.png")
    body_prim.GetRelationship("material:binding:physics").SetTargets([steel.GetPrim().GetPath()])
    UsdShade.MaterialBindingAPI.Apply(body_prim)

    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/World/hinge")
    hinge.CreateBody0Rel().SetTargets([body_prim.GetPath()])
    hinge.CreateBody1Rel().SetTargets([bolt_ref.GetPrim().GetPath()])
    hinge.CreateAxisAttr("Y")
    limit = UsdPhysics.LimitAPI.Apply(hinge.GetPrim(), "rotY")
    limit.CreateLowAttr(-45.0)
    limit.CreateHighAttr(45.0)
    stage.GetRootLayer().Save()

    (root / MANIFEST_NAME).write_text(json.dumps({
        "package": {"name": "Hinge_A01", "version": "1.0.0", "vendor": "NVIDIA", "license": "CC-BY-4.0",
                    "description": "a hinge, built as a fixture", "x-vendor-field": {"kept": True}},
        "assets": {"usd": ["asset.usda"], "thumbnail": "textures/body_basecolor.png",
                   "packaging": MANIFEST_NAME},
        "metadata": {"asset_type": "PROP",
                     "simready": {"supported_instances": ["OMNIVERSE", "ISAAC"], "schema_version": "1.1"},
                     "x-extension": {"body_count": 1}},
        "x-top-level": {"note": "preserved"},
    }, indent=2), encoding="utf-8")
    return root


@pytest.fixture
def package_dir(tmp_path):
    return build_package(tmp_path / "Hinge_A01")


@pytest.fixture
def provenance_file(package_dir):
    (package_dir / "pinneapple_provenance.json").write_text(json.dumps({
        "asset_id": "Hinge_A01", "package_path": "Hinge_A01", "dataset": "nvidia/simready-assets",
        "revision": SHA, "license": "CC-BY-4.0",
        "source_url": "https://huggingface.co/datasets/nvidia/simready-assets",
    }), encoding="utf-8")
    return package_dir


# -- 1. the packaging manifest --------------------------------------------
def test_manifest_maps_package_and_preserves_unknown_keys(package_dir):
    package = read_package(package_dir)
    assert (package.name, package.version, package.vendor) == ("Hinge_A01", "1.0.0", "NVIDIA")
    assert package.license == "CC-BY-4.0"
    assert package.ok and not package.findings
    assert [a.kind for a in package.assets] == ["usd", "texture", "other"]
    # keys this module does not read are kept as written, at every level, instead of being dropped
    assert package.unknown["x-top-level"] == {"note": "preserved"}
    assert package.unknown["package.x-vendor-field"] == {"kept": True}
    assert package.unknown["metadata.x-extension"] == {"body_count": 1}
    assert package.metadata["simready"]["supported_instances"] == ["OMNIVERSE", "ISAAC"]
    assert package.to_dict()["raw"]["package"]["name"] == "Hinge_A01"


def test_missing_manifest_is_a_finding_not_an_exception(tmp_path):
    package = read_package(tmp_path)
    assert package.manifest is None and not package.ok
    assert [f.code for f in package.findings] == ["manifest_missing"]
    assert "packaging.json" in package.findings[0].message


def test_invalid_manifest_is_a_finding_not_an_exception(tmp_path):
    (tmp_path / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    package = read_package(tmp_path)
    assert [f.code for f in package.findings] == ["invalid_manifest"]
    assert package.findings[0].severity == "error"


def test_declared_but_absent_asset_is_a_finding(package_dir):
    (package_dir / "textures" / "body_basecolor.png").unlink()
    package = read_package(package_dir)
    codes = [f.code for f in package.findings]
    assert codes == ["missing_asset"]
    assert not package.ok
    closure = resolve_closure(package)
    assert not closure.complete
    # the manifest declares it and a UsdShade attribute points at it: two independent reasons, both reported
    assert [f.code for f in closure.findings] == ["missing_asset", "missing_asset"]
    assert any("declared but not in the package" in f.message for f in closure.findings)
    assert any("references a file that is not there" in f.message for f in closure.findings)


def test_duplicate_declarations_and_identical_copies_are_findings(package_dir):
    (package_dir / "textures" / "copy.png").write_bytes(
        (package_dir / "textures" / "body_basecolor.png").read_bytes())
    manifest = json.loads((package_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["assets"]["thumbnail_hd"] = "./textures/body_basecolor.png"   # same file, second spelling
    manifest["assets"]["thumbnail_copy"] = "textures/copy.png"             # same bytes, other file
    (package_dir / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    package = read_package(package_dir)
    manifest_dupes = [f for f in package.findings if f.code == "duplicate_asset"]
    assert len(manifest_dupes) == 1 and "declared 2 times" in manifest_dupes[0].message
    # a second file holding the same bytes is a duplicate the manifest cannot show
    closure = resolve_closure(package)
    content_dupes = [f for f in closure.findings
                     if f.code == "duplicate_asset" and "identical bytes" in f.message]
    assert len(content_dupes) == 1
    assert "textures/body_basecolor.png" in content_dupes[0].message
    assert "textures/copy.png" in content_dupes[0].message


# -- 2. the dependency closure --------------------------------------------
def test_closure_finds_sublayer_prop_and_the_texture_nobody_declared(package_dir):
    package = read_package(package_dir)
    closure = resolve_closure(package)
    assert closure.complete and closure.walked and closure.unavailable is None
    assert closure.layers == ["asset.usda", "geometry.usda", "props/bolt.usda"]
    # the texture is reachable only through a UsdShade asset attribute, never through the manifest
    assert closure.textures == ["textures/body_basecolor.png"]
    assert closure.edges["asset.usda"] == ["geometry.usda", "props/bolt.usda", "textures/body_basecolor.png"]
    assert not [f for f in closure.findings if f.severity == "error"]


def test_missing_reference_is_reported_without_raising(package_dir):
    (package_dir / "props" / "bolt.usda").unlink()
    closure = resolve_closure(read_package(package_dir))
    missing = [f for f in closure.findings if f.code == "missing_asset"]
    assert len(missing) == 1 and "props/bolt.usda" in missing[0].message
    assert not closure.complete


def test_reference_outside_the_package_is_reported(package_dir, tmp_path):
    outsider = dict(outsider=Usd.Stage.CreateNew(str(tmp_path / "outside.usda")))
    outsider["outsider"].GetRootLayer().Save()
    stage = Usd.Stage.Open(str(package_dir / "asset.usda"))
    UsdGeom.Xform.Define(stage, "/World/outsider").GetPrim().GetReferences().AddReference(
        "../outside.usda")
    stage.GetRootLayer().Save()
    closure = resolve_closure(read_package(package_dir))
    outside = [f for f in closure.findings if f.code == "outside_package"]
    assert len(outside) == 1 and outside[0].severity == "warning"
    assert "outside.usda" in outside[0].message


def test_closure_says_why_it_could_not_walk_without_openusd(monkeypatch, package_dir):
    import pinneapple_twin3d.simready_package as module

    def no_pxr():
        raise ImportError("the SimReady dependency closure needs OpenUSD: pip install usd-core")

    monkeypatch.setattr(module, "_pxr_sdf", no_pxr)
    closure = resolve_closure(read_package(package_dir))
    assert closure.walked is False and not closure.complete
    assert "usd-core" in closure.unavailable
    # the manifest-level answer is still there: the declared layer is listed, the closure is just not verified
    assert closure.layers == ["asset.usda"]


# -- 3. typed physics metadata --------------------------------------------
def test_units_are_converted_to_si(package_dir):
    meta = read_physics(package_dir / "asset.usda")
    assert meta.units.meters_per_unit == pytest.approx(0.01)
    assert meta.units.kilograms_per_unit == pytest.approx(1.0)
    assert meta.units.up_axis == "Z"
    body = meta.bodies[0]
    assert body.prim == "/World/body"
    assert body.mass_kg == pytest.approx(2.5)
    # authored in centimetres: 1, 2, 3 cm -> 0.01, 0.02, 0.03 m
    assert body.center_of_mass_m == pytest.approx((0.01, 0.02, 0.03))
    # inertia is mass x length^2: 0.1 kg cm^2 -> 1e-5 kg m^2
    assert body.diagonal_inertia_kg_m2 == pytest.approx((1e-5, 2e-5, 3e-5))
    assert body.principal_axes == pytest.approx((1.0, 0.0, 0.0, 0.0))
    assert body.kinematic is False


def test_kilograms_per_unit_scales_the_mass():
    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.SetStageKilogramsPerUnit(stage, 0.001)   # authored in grams
    cube = UsdGeom.Cube.Define(stage, "/A")
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(2500.0)
    assert read_physics(stage).bodies[0].mass_kg == pytest.approx(2.5)


def test_colliders_materials_and_joints_are_typed(package_dir):
    meta = read_physics(package_dir / "asset.usda")
    collider = meta.colliders[0]
    assert (collider.prim, collider.approximation, collider.enabled) == ("/World/body", "convexHull", True)
    assert collider.material == "/World/steel"
    assert meta.collider_for("/World/body") is collider and meta.collider_for("/World/nope") is None

    joint = meta.joints[0]
    assert (joint.prim, joint.joint_type, joint.axis, joint.dof) == ("/World/hinge", "revolute", "Y", "rotY")
    assert (joint.body0, joint.body1) == ("/World/body", "/World/bolt")
    assert (joint.lower_limit, joint.upper_limit) == pytest.approx((-45.0, 45.0))

    material = meta.materials[0]
    assert (material.static_friction, material.dynamic_friction) == pytest.approx((0.6, 0.4))
    assert material.restitution == pytest.approx(0.1)
    assert material.bound_to == ("/World/body",)


def test_prismatic_joint_limit_uses_the_translation_dof():
    stage = Usd.Stage.CreateInMemory()
    slider = UsdPhysics.PrismaticJoint.Define(stage, "/slide")
    slider.CreateAxisAttr("X")
    limit = UsdPhysics.LimitAPI.Apply(slider.GetPrim(), "transX")
    limit.CreateLowAttr(-0.2)
    limit.CreateHighAttr(0.5)
    joint = read_physics(stage).joints[0]
    assert (joint.joint_type, joint.dof, joint.lower_limit, joint.upper_limit) == (
        "prismatic", "transX", pytest.approx(-0.2), pytest.approx(0.5))


def test_unknown_schemas_and_vendor_attributes_are_preserved(package_dir):
    meta = read_physics(package_dir / "asset.usda")
    # PhysxSchema is registered by the GPU vendor's runtime, not by usd-core: it must still be reported
    assert meta.unknown_schemas["/World/body"] == ["PhysxSchema:PhysicsRigidBodyAPI"]
    assert meta.unmapped_attributes["/World/body"]["physxRigidBody:linearDamping"] == pytest.approx(0.05)
    # the schemas this module maps are not listed as unknown
    known = {s for names in meta.unknown_schemas.values() for s in names}
    assert "PhysicsRigidBodyAPI" not in known and "PhysicsLimitAPI" not in known
    assert any(f.code == "unknown_schema_preserved" for f in meta.findings)
    assert "PhysxSchema:PhysicsRigidBodyAPI" in json.dumps(meta.to_dict())


def test_joint_to_a_missing_body_is_a_finding():
    stage = Usd.Stage.CreateInMemory()
    joint = UsdPhysics.FixedJoint.Define(stage, "/j")
    joint.CreateBody0Rel().SetTargets([Sdf.Path("/ghost")])
    meta = read_physics(stage)
    assert [f.code for f in meta.findings if f.severity == "error"] == ["joint_body_missing"]
    assert "/ghost" in meta.findings[0].message


def test_physics_scene_gravity_is_mapped():
    stage = Usd.Stage.CreateInMemory()
    scene = UsdPhysics.Scene.Define(stage, "/physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    meta = read_physics(stage).physics_scene
    assert meta["prim"] == "/physics"
    assert meta["gravity_m_s2"] == pytest.approx((0.0, 0.0, -9.81))


# -- 4. validation evidence ------------------------------------------------
def test_evidence_runs_openusd_validators_and_never_claims_compliance(package_dir):
    package = read_package(package_dir)
    evidence = validate_package(package)
    assert evidence.compliance_claimed is False
    assert "compliance" in evidence.note
    assert evidence.openusd["run"] is True
    # what the validators said is carried verbatim, not summarised away
    direct = Usd.Stage.Open(str(package_dir / "asset.usda"))
    from pinneapple_twin3d.simready_package import openusd_validation
    assert evidence.openusd["errors"] == openusd_validation(direct)["errors"]
    assert evidence.openusd["validators"]
    checks = {c["check"]: c for c in evidence.checks}
    assert checks["dependency closure complete"]["ok"] is True
    assert checks["collision geometry declared"]["ok"] is True
    assert "1 collider" in checks["collision geometry declared"]["detail"]


def test_a_defective_package_is_reported_as_an_error(tmp_path):
    root = tmp_path / "Defective"
    root.mkdir()
    # no upAxis, no default prim: exactly the package metadata a SimReady asset must carry
    (root / "bad.usda").write_text(
        '#usda 1.0\n\ndef Mesh "m"\n{\n    int[] faceVertexCounts = [3]\n    int[] faceVertexIndices = [0, 1, 2]\n'
        '    point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]\n}\n', encoding="utf-8")
    (root / MANIFEST_NAME).write_text(json.dumps({
        "package": {"name": "Bad", "version": "0.1", "vendor": "fixture", "license": "CC-BY-4.0"},
        "assets": {"usd": ["bad.usda"]}}), encoding="utf-8")
    evidence = validate_package(read_package(root))
    errors = [e for e in evidence.openusd["errors"] if e["type"] == "Error"]
    assert errors, "a stage without upAxis must be reported, not passed"
    assert any("upAxis" in e["message"] or "StageMetadata" in e["validator"] for e in errors)
    assert evidence.compliance_claimed is False
    assert evidence.openusd["run"] is True


def test_simready_profile_reports_not_available_here(package_dir, monkeypatch):
    monkeypatch.delenv(SIMREADY_VALIDATOR_ENV, raising=False)
    available, why = simready_validator_available({})
    assert available is False and "no SimReady Foundation validator" in why
    evidence = validate_package(read_package(package_dir))
    assert evidence.simready["run"] is False
    assert evidence.simready["compliant"] is None
    assert "no SimReady Foundation validator" in evidence.simready["reason"]


def test_simready_profile_runs_a_configured_validator_and_reports_a_failure(tmp_path, monkeypatch):
    fake = tmp_path / "simready-validate"
    fake.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv(SIMREADY_VALIDATOR_ENV, str(fake))
    available, how = simready_validator_available()
    assert available and str(fake) in how
    result = run_simready_profile(tmp_path / "asset.usda")
    assert result["run"] is True
    assert result["returncode"] == 3 and result["compliant"] is False


def test_evidence_is_persisted_with_asset_hashes(package_dir, tmp_path):
    evidence = validate_package(read_package(package_dir), evidence_path=tmp_path / "evidence")
    path = tmp_path / "evidence" / "simready_validation.json"
    assert path.is_file()
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["compliance_claimed"] is False
    assert set(written["assets_sha256"]) == {"asset.usda", "textures/body_basecolor.png"}
    expected = hashlib.sha256((package_dir / "asset.usda").read_bytes()).hexdigest()
    assert written["assets_sha256"]["asset.usda"] == expected
    assert written["package"]["name"] == "Hinge_A01"
    assert evidence.closure["complete"] is True


# -- 5. conversion with provenance, licence and attribution ---------------
def test_conversion_retains_the_source_and_carries_the_licence(provenance_file, tmp_path):
    source = provenance_file / "asset.usda"
    before = (source.stat().st_size, hashlib.sha256(source.read_bytes()).hexdigest())
    report = export_simready_twin(source, tmp_path / "visual", with_viewer=False)
    after = (source.stat().st_size, hashlib.sha256(source.read_bytes()).hexdigest())
    assert before == after, "the conversion must not touch the original USD"
    assert report["source_retained"] is True
    assert report["source_sha256"] == before[1] and report["source_bytes"] == before[0]
    assert report["provenance"]["revision"] == SHA
    assert report["license"]["id"] == "CC-BY-4.0"
    attribution = report["license"]["attribution"]
    assert "Hinge_A01" in attribution and "CC-BY-4.0" in attribution and SHA in attribution
    assert "https://huggingface.co/datasets/nvidia/simready-assets" in attribution
    assert all(p["role"] == "visual-only" for p in report["parts"])
    manifest = json.loads((tmp_path / "visual" / "scene.json").read_text(encoding="utf-8"))
    assert manifest["simready"]["geometry_role"] == "visual-only"
    assert manifest["simready"]["license"]["attribution"] == attribution
    assert manifest["simready"]["visual_lod_is_not_physics"] is True


def test_cc_by_attribution_names_creator_licence_and_source():
    line = attribution_text("Crate_01", vendor="NVIDIA", source_url="https://example.org/data", revision=SHA)
    assert line.startswith("Asset 'Crate_01' by NVIDIA")
    assert "CC-BY-4.0" in line and "https://creativecommons.org/licenses/by/4.0/" in line
    assert line.endswith(f"at revision {SHA}.")
    assert licence_url("CC-BY-NC-4.0") == "https://creativecommons.org/licenses/by-nc/4.0/"
    assert licence_url("proprietary") == ""


# -- the typed metadata reaches the Twin3D scene --------------------------
def test_mapped_physics_becomes_twin3d_physics_in_the_exported_usd(package_dir, tmp_path):
    scene, _ = import_usd_scene(package_dir / "asset.usda")
    meta = read_physics(package_dir / "asset.usda")
    applied = meta.apply_to_scene(scene)
    assert applied == ["World__body"]
    body_part = next(p for p in scene.parts if p.name == "World__body")
    assert body_part.physics.mass == pytest.approx(2.5)
    assert body_part.physics.approximation == "convexHull"
    assert body_part.physics.material.static_friction == pytest.approx(0.6)
    assert all(p.physics is None for p in scene.parts if p.name != "World__body")
    # joints have no Twin3D equivalent: the finding says so instead of approximating one
    assert any(f.code == "joints_not_applied" for f in meta.findings)

    scene.export(str(tmp_path / "twin"), with_viewer=False, usd=True)
    stage = Usd.Stage.Open(str(tmp_path / "twin" / "scene.usda"))
    body = stage.GetPrimAtPath("/Twin/World__body")
    assert body.HasAPI(UsdPhysics.RigidBodyAPI) and body.HasAPI(UsdPhysics.CollisionAPI)
    assert UsdPhysics.MassAPI(body).GetMassAttr().Get() == pytest.approx(2.5)
    assert UsdPhysics.MeshCollisionAPI(body).GetApproximationAttr().Get() == "convexHull"
    bound, _ = UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial(materialPurpose="physics")
    assert bound and UsdPhysics.MaterialAPI(bound.GetPrim()).GetStaticFrictionAttr().Get() == pytest.approx(0.6)


# -- 6. visual geometry is never physics geometry -------------------------
def test_physics_metadata_is_read_from_the_usd_not_from_the_glb(provenance_file, tmp_path):
    out = tmp_path / "visual"
    export_simready_twin(provenance_file / "asset.usda", out, with_viewer=False)
    physics = json.loads((out / PHYSICS_METADATA).read_text(encoding="utf-8"))
    assert [c["prim"] for c in physics["colliders"]] == ["/World/body"]
    assert physics["joints"][0]["lower_limit"] == pytest.approx(-45.0)
    glb = (out / "geometry.glb").read_bytes()
    assert b"physics" not in glb and b"UsdPhysics" not in glb, "the GLB must carry no physics data at all"
    report = json.loads((out / IMPORT_REPORT).read_text(encoding="utf-8"))
    assert report["physics_authoritative"]["collision_prims"] == ["/World/body"]


def test_visual_artifacts_are_refused_as_physics_geometry(provenance_file, tmp_path):
    out = tmp_path / "visual"
    export_simready_twin(provenance_file / "asset.usda", out, with_viewer=False)
    scene, _ = import_usd_scene(provenance_file / "asset.usda")
    build_visual_lods(scene, out, ratios=(0.5,))
    assert (out / "geometry_lod1.glb").is_file()

    source = physics_geometry_source(out)
    assert source["prim"] == "/World/body" and source["source_unchanged"] is True
    assert source["source_usd"].endswith("asset.usda")

    for artifact in (out / "geometry.glb", out / "geometry_lod1.glb"):
        with pytest.raises(VisualGeometryError, match="visual geometry"):
            physics_geometry_source(out, artifact=artifact)
    # a mesh prim that is not a collider is refused too: the GLB's decimated triangles cannot stand in
    with pytest.raises(VisualGeometryError, match="not a collider"):
        physics_geometry_source(out, prim="/World/bolt")
    # the guard is what the refusal is built on, and it accepts an authored USD layer
    visual_geometry_guard(provenance_file / "asset.usda")
    with pytest.raises(VisualGeometryError):
        visual_geometry_guard("geometry_lod2.glb")


def test_export_without_a_provenance_file_invents_nothing(tmp_path):
    root = build_package(tmp_path / "NoProvenance")
    report = export_simready_twin(root / "asset.usda", tmp_path / "visual", with_viewer=False)
    assert report["provenance"] == {}
    # the asset's own manifest is the licence source when the catalogue says nothing
    assert report["license"]["id"] == "CC-BY-4.0"
    assert report["package"]["name"] == "Hinge_A01" and report["package"]["vendor"] == "NVIDIA"
    attribution = report["license"]["attribution"]
    assert "Hinge_A01" in attribution and "by NVIDIA" in attribution and "CC-BY-4.0" in attribution
    assert "huggingface" not in attribution and "revision" not in attribution, \
        "no source URL and no pinned revision are invented when none is known"
    assert (tmp_path / "visual" / "scene.json").is_file()


def test_an_asset_specific_licence_is_carried_through(tmp_path):
    root = build_package(tmp_path / "Licensed")
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["package"]["license"] = "CC-BY-NC-4.0"          # this asset is not the dataset's CC BY 4.0
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    report = export_simready_twin(root / "asset.usda", tmp_path / "visual", with_viewer=False)
    assert report["license"]["id"] == "CC-BY-NC-4.0"
    assert "CC-BY-NC-4.0" in report["license"]["attribution"]


def test_an_asset_without_colliders_has_no_physics_geometry(tmp_path):
    root = build_package(tmp_path / "VisualOnly", with_physics=False)
    report = export_simready_twin(root / "asset.usda", tmp_path / "visual", with_viewer=False)
    assert report["physics_authoritative"]["collision_prims"] == []
    with pytest.raises(ValueError, match="no physics-authoritative geometry"):
        physics_geometry_source(tmp_path / "visual")


# -- gated online tests (never run by default) -----------------------------
ONLINE = os.environ.get("PINNEAPPLE_SIMREADY_ONLINE") == "1"
REVISION = os.environ.get("PINNEAPPLE_SIMREADY_REVISION", "")


@pytest.mark.skipif(not (ONLINE and len(REVISION) == 40),
                    reason="set PINNEAPPLE_SIMREADY_ONLINE=1 and a pinned PINNEAPPLE_SIMREADY_REVISION to run")
def test_pinned_catalog_manifest_parses(tmp_path):
    hub = pytest.importorskip("huggingface_hub")
    files = hub.HfApi().list_repo_files("nvidia/simready-assets", repo_type="dataset", revision=REVISION)
    manifest = next(p for p in files if p.endswith("/" + MANIFEST_NAME))
    hub.hf_hub_download("nvidia/simready-assets", manifest, repo_type="dataset", revision=REVISION,
                        local_dir=str(tmp_path))
    package = read_package(tmp_path / manifest)
    assert package.ok, [f.message for f in package.findings]
    assert package.name
    assert package.usd_assets, "a real SimReady package declares at least one USD asset"


@pytest.mark.skipif(not os.environ.get(SIMREADY_VALIDATOR_ENV),
                    reason=f"set ${SIMREADY_VALIDATOR_ENV} to an official SimReady validator to run")
def test_official_profile_runs_when_a_validator_is_installed(package_dir):
    result = run_simready_profile(package_dir / "asset.usda")
    assert result["run"] is True, result
    assert "returncode" in result and "compliant" in result
