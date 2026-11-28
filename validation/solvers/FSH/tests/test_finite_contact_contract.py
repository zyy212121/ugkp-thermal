from validation.tools.paths import SOURCE_ROOT, VALIDATION_ROOT, CASES_ROOT

from pathlib import Path
import re
import subprocess
import tempfile
import unittest
import importlib.util

_utils_spec=importlib.util.spec_from_file_location("finite_contact_source_utils", (VALIDATION_ROOT / 'solvers/FSH/tests/source_contract_utils.py'))
_utils=importlib.util.module_from_spec(_utils_spec)
_utils_spec.loader.exec_module(_utils)


ROOT = (SOURCE_ROOT / 'applications/FSH')
WALL = SOURCE_ROOT / 'common/wall'


def source_text(path):

    text = _utils._include_expansion(path)[0] if path.suffix == ".cu" else path.read_text()
    for token in ("GPU_OPERATOR_REAL", "GPU_OPERATOR_TIME", "GpuReal", "GpuTime", "GpuWallEnergy"):
        text = text.replace(token, "double")
    text = re.sub(r"(?:GPU_OPERATOR_R|GPU_R)\(([-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?)\)", r"\1", text)
    text = re.sub(r"GPU_CONTACT_AGE\(s,\s*i\)", "s.pTheta[i]", text)
    text = text.replace("GPU_CONTACT_TIME_ZERO", "0.0")
    return text


class UGKPFiniteContactContract(unittest.TestCase):
    @staticmethod
    def _function_body(text: str, signature: str) -> str:
        name = signature.split()[-1]
        block = _utils.function_block(text, name, _from_common=True)
        return block[block.index("{")+1:-1]

    def test_model_and_states_are_declared(self) -> None:
        text = "\n".join(source_text(WALL / name) for name in (
            "GpuFiniteWallContact.H", "FiniteWallContactImpact.H", "ParticleWallState.H"
        ))
        for token in (
            "particleWallTransientRebound = 2",
            "particleWallTransientDeposit = 3",
            "correctedMaximumSpreadFactor",
            "normalizedEffectiveArea",
            "buildFiniteContactRateTable",
            "interpolateFiniteContactRate",
        ):
            self.assertIn(token, text)

    def test_restart_accepts_all_declared_wall_contact_states(self) -> None:
        text = (ROOT / "gpu/GpuResidentStrict.H").read_text()
        self.assertIn("pStuck[i] > 3", text)
        self.assertNotIn("pStuck[i] > 1", text)
        self.assertIn("pStuck[i] == 1 && pStuckFaceId[i] >= 0", text)
        self.assertIn("pStuck[i] == 2 || pStuck[i] == 3", text)
        self.assertIn("pTheta[i] > pContactDuration[i]", text)
        self.assertIn("pContactPeakFraction[i]", text)

    def test_spec_locks_joules_and_time_pixel_transition(self) -> None:
        heat = source_text(ROOT / "thermal/GpuParticleWallContactHeat.H")
        cuda = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        self.assertIn("double wallEnergyJ;", heat)
        self.assertIn("const double activeDt = clampRange(dt, 0.0, duration - age0);", cuda)
        self.assertIn("wallStateAtStepStart", cuda)
        self.assertIn("s.pTheta[i] = age1;", cuda)

    def test_case_uses_independent_heat_transfer_efficiencies(self) -> None:
        text = (
            (CASES_ROOT / 'example/production/bentSRM_coldWall/constant/particleProperties')
        ).read_text()
        for name in (
            "depositionHeatTransferEfficiency",
            "reflectionHeatTransferEfficiency",
        ):
            match = re.search(rf"{name}\s+([-+0-9.eE]+)\s*;", text)
            self.assertIsNotNone(match)
            value = float(match.group(1))
            self.assertGreater(value, 0.0)
            self.assertLessEqual(value, 1.0)
        self.assertNotIn("thermalContactAreaFraction", text)
        self.assertNotIn("maximumSpreadAreaRatio", text)

    def test_heat_transfer_efficiencies_are_channel_specific_and_heat_only(self) -> None:
        finite = source_text(ROOT / "thermal/GpuFiniteWallContact.H")
        cuda = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        relax = self._function_body(cuda, "relaxOneParticleToResidentGas")
        self.assertNotIn("normalizedLockedKinematicArea", finite)
        self.assertNotIn("maximumSpreadAreaRatio", finite)
        self.assertIn("particleWallDepositionHeatTransferEfficiency", cuda)
        self.assertIn("particleWallReflectionHeatTransferEfficiency", cuda)
        self.assertIn("contactAreaMid", relax)
        self.assertIn("finiteContactWallConductanceTimeIntegral", relax)
        self.assertIn("particleFiniteContactThermalCandidateDevice", relax)
        self.assertIn("lumpedParticleWallInterfaceContact", cuda)
        self.assertNotIn("localMaximumArea", relax)
        self.assertNotIn("min(equilibriumArea, localMaximumArea)", relax)
        interface = source_text(ROOT / "thermal/GpuWallInterfaceHeat.H")
        self.assertIn("wallInterfaceConductanceTimeIntegral", interface)
        self.assertIn("particleAdditionalResistanceM2KW", interface)
        self.assertNotIn("thermalContactAreaFraction", cuda)

    def test_rebound_detaches_when_effective_area_is_exhausted(self) -> None:
        cuda = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        body = self._function_body(cuda, "relaxOneParticleToResidentGas")
        rebound = body[
            body.index("particleWallTransientRebound", body.index("bool detach")):
            body.index("else", body.index("particleWallTransientRebound", body.index("bool detach")))
        ]
        self.assertIn("effectiveContactArea", rebound)
        self.assertRegex(rebound, r"detach\s*=\s*!\(effectiveContactArea\s*>\s*0\.0\)")
        self.assertNotIn("age1 >= duration", rebound)

    def test_host_device_state_mirror_is_not_scrubbed(self) -> None:
        text = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        self.assertNotIn("scrubHostCalculationScalars", text)
        self.assertNotIn("UGKP_DIAG", text)
        self.assertIn("s->gasFluxScheme = gasFluxScheme;", text)

    def test_all_conductive_wall_states_share_face_coverage(self) -> None:
        text = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        body = self._function_body(
            text, "__global__ void accumulateParticleWallRepresentedContactAreaKernel"
        )
        self.assertNotIn(
            "s.pStuck[i] != Foam::gpuThermal::particleWallDeposited", body
        )
        for token in (
            "particleWallTransientRebound",
            "particleWallTransientDeposit",
            "pContactDuration[i]",
            "pContactMaximumArea[i]",
            "pContactPeakFraction[i]",
            "normalizedKinematicArea",
            "pDepositionArea[i]",
            "representedDepositionContactArea",
        ):
            self.assertIn(token, body)
        thermal = source_text(ROOT / "thermal/GpuParticleWallContactHeat.H")
        self.assertNotIn("particleWallMaximumDepositionCoverage", thermal)
        self.assertNotIn("depositionContactAreaScale", thermal)
        self.assertIn("particleWallMaximumCoverage*s.magSf[faceI]", text)

    def test_wall_energy_warp_group_collective_is_executed_by_all_group_lanes(self) -> None:
        text = (ROOT.parents[1] / "common/operators/atomicAddParticleWallEnergyByFace.cuh").read_text()
        helper = self._function_body(
            text, "__device__ void atomicAddParticleWallEnergyByFace"
        )
        self.assertIn("__shfl_sync(group, wallEnergyJ, sourceLane)", helper)
        self.assertLess(helper.index("while (remaining != 0u)"), helper.index("if (lane == leader)"))
        self.assertNotIn("__shfl_sync(active, wallEnergyJ", helper)

    def test_wall_bound_directory_is_reused_by_area_accumulation(self) -> None:
        text = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        area = self._function_body(
            text, "__global__ void accumulateParticleWallRepresentedContactAreaKernel"
        )
        gather = self._function_body(text, "__global__ void gatherSelectedParticlesKernel")
        for token in (
            "wallBoundParticleIndex",
            "wallBoundParticleCountDevice",
            "cudaMalloc wall-bound particle index",
            "cudaMalloc wall-bound particle count",
            "reset wall-bound particle directory count",
            "rebuild restart wall-bound particle directory",
        ):
            self.assertIn(token, text)
        self.assertIn("wallBoundDirectoryParticle(s, entry)", area)
        self.assertIn("wallBoundDirectoryCount(s)", area)
        self.assertNotIn("*s.particleCountDevice", area)
        self.assertIn("copyCellLocalParticle(s, i, c, dst)", gather)
        copy = self._function_body(text, "copyCellLocalParticle")
        self.assertIn("GPU_PARTICLE_EXTRA_FIELDS::publish(s, dst)", copy)
        self.assertIn("publishWallBoundParticleIndex(s, dst)", text)

    def test_relaxation_splits_mobile_scan_from_wall_bound_directory(self) -> None:
        text = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        mobile = self._function_body(
            text, "__global__ void relaxMobileParticlesToResidentGasKernelStatic"
        )
        wall = self._function_body(
            text, "__global__ void relaxWallBoundParticlesToResidentGasKernelStatic"
        )
        self.assertIn("*s.particleCountDevice", mobile)
        self.assertIn("particleWallMobile", mobile)
        self.assertIn("wallBoundDirectoryCount(s)", wall)
        self.assertIn("wallBoundDirectoryParticle(s, entry)", wall)
        self.assertIn("!= Foam::gpuThermal::particleWallMobile", wall)
        self.assertNotIn("relaxParticlesToResidentGasKernelStatic", text)

    def test_coverage_scale_is_frozen_and_shared_by_heat_and_contact_mechanics(self) -> None:
        text = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        body = self._function_body(text, "__device__ void relaxOneParticleToResidentGas")
        finite_start = body.index("if (finiteContact)")
        finite_heat = body[finite_start:body.index("s.pTheta[i] = age1", finite_start)]
        compact_heat = re.sub(r"\s+", "", finite_heat)
        self.assertIn(
            "s.particleWallReflectionHeatTransferEfficiency*s.particleWallContactAreaScale[faceI]",
            compact_heat,
        )
        collision = self._function_body(
            text, "__device__ void finalizeOneThermalizedStuckParticle"
        )
        self.assertIn("particleWallContactAreaScale[faceI]", collision)
        self.assertIn("contactAreaScale*adhesionSpecificEnergyPerArea", collision)
        compact_collision = re.sub(r"\s+", "", collision)
        self.assertIn("sampledSpecificEnergy/(contactAreaScale*adhesionSpecificEnergyPerArea)", compact_collision)
        self.assertNotIn("particleWallDepositionHeatTransferEfficiency", collision)
        self.assertNotIn("particleWallReflectionHeatTransferEfficiency", collision)

    def test_face_scale_is_prepared_before_collision_and_reused_by_heat(self) -> None:
        text = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        advance = self._function_body(
            text, 'extern "C" int ugkwpGpuResidentStrictAdvance'
        )
        self.assertEqual(advance.count("prepareParticleWallContactAreaScale"), 1)
        self.assertLess(
            advance.index("prepareParticleWallContactAreaScale"),
            advance.index("samplePoissonPoolParticlesKernel"),
        )
        self.assertLess(
            advance.index("prepareParticleWallContactAreaScale"),
            advance.index("relaxWallBoundParticlesToResidentGasKernelStatic"),
        )

    def test_all_contact_geometry_uses_runtime_constant_angle(self) -> None:
        capillary = source_text(WALL / "GpuCapillaryDetachment.H")
        finite = source_text(WALL / "FiniteWallContactImpact.H")
        self.assertIn("const double contactAngleCosine", capillary)
        self.assertNotIn("referenceContactAngleDegree", capillary)
        self.assertNotIn("50.90", capillary)
        self.assertIn("const double contactAngleCosine", finite)
        self.assertIn("oneMinusCosContactAngle", finite)
        self.assertNotIn("finiteContactAngleRad", finite)
        spread = self._function_body(finite, "correctedMaximumSpreadFactor")
        impact = self._function_body(finite, "evaluateFiniteWallContactImpact")
        self.assertNotIn("::cos", spread)
        self.assertNotIn("::cos", impact)

    def test_cold_wall_deposit_transition_is_recoil_only(self) -> None:
        cuda = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        body = self._function_body(cuda, "__device__ void relaxOneParticleToResidentGas")
        self.assertIn("targetContactArea = fmin(equilibriumArea, maximumArea)", body)
        self.assertNotIn("targetRemainingArea", body)
        self.assertIn("theta1 >= peakTimeFraction", body)
        self.assertNotIn("theta1 >= 0.5", body)
        self.assertIn("fmax(targetContactArea, frozenArea)", body)
        self.assertIn("targetContactArea", body)
        self.assertIn('asm("trap;")', body)
        self.assertNotIn("particleWallContactAreaScale", body[body.index("bool detach"):body.index("if (detach)")])

    def test_collision_and_recoil_release_velocities_are_exclusive(self) -> None:
        cuda = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        collision = self._function_body(
            cuda, "__device__ void finalizeOneThermalizedStuckParticle"
        )
        relax = self._function_body(cuda, "__device__ void relaxOneParticleToResidentGas")
        self.assertIn("poolMeanUx + fluctuationScale*fluctuationUx", collision)
        collision_detach = collision[
            collision.index("if (damage.detached)"):
            collision.index("else", collision.index("if (damage.detached)"))
        ]
        self.assertIn("s.puxOld[i] = releaseUx", collision_detach)
        self.assertNotIn("s.pux[i] = s.puxOld[i]", collision_detach)
        detach = relax[relax.index("if (detach)"):relax.index("else if (enterLongDeposit)")]
        self.assertIn("s.pux[i] = s.puxOld[i]", detach)
        self.assertNotIn("poolMeanUx", detach)

    def test_face_scale_is_mechanical_even_when_heat_is_disabled(self) -> None:
        cuda = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        prepare = self._function_body(cuda, "int prepareParticleWallContactAreaScale")
        self.assertIn("particleStuckModelConfigured", prepare)
        self.assertNotIn("particleWallHeatTransferEnabled", prepare)

    def test_finite_contact_state_machine_runs_when_heat_is_disabled(self) -> None:
        cuda = source_text(ROOT / "private_backend/GpuResidentStrict.cu")
        relax = self._function_body(cuda, "__device__ void relaxOneParticleToResidentGas")
        self.assertIn("if (finiteContact)", relax)
        self.assertNotIn(
            "if (finiteContact && s.particleWallHeatTransferEnabled != 0)",
            relax,
        )
        self.assertRegex(
            relax,
            r"activeDt\s*>\s*0\.0\s*&&\s*"
            r"s\.particleWallHeatTransferEnabled\s*!=\s*0",
        )

    def test_finite_contact_impact_algebra(self) -> None:
        source = VALIDATION_ROOT / "solvers/FSH/tests/finite_contact_algebra_test.cpp"
        common = SOURCE_ROOT / "common"
        roots_by_profile = {"native": [common]}
        overlay = SOURCE_ROOT / "precision/fp32/common"
        if overlay.is_dir():
            roots_by_profile["fp32"] = [overlay, common]
        with tempfile.TemporaryDirectory(prefix="fsh-contact-") as temporary:
            for profile, roots in roots_by_profile.items():
                with self.subTest(profile=profile):
                    includes = [f"-I{path}" for root in roots for path in (root / "wall", root)]
                    executable = Path(temporary) / f"finite_contact_algebra_{profile}"
                    subprocess.run(
                        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
                         *includes, str(source), "-o", str(executable)], check=True,
                    )
                    subprocess.run([str(executable)], check=True)


if __name__ == "__main__":
    unittest.main()
