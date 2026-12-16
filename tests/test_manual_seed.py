# -*- coding: utf-8 -*-

# (C) Copyright 2026 IBM. All Rights Reserved.
#
# Licensed under the MIT license. See LICENSE file in the project root for details.

"""Tests for native simulator seeding."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from unittest import skipIf

from numpy import array_equal
from numpy.testing import assert_array_equal
from torch import no_grad, stack, zeros
from torch.cuda import is_available

from aihwkit.simulator.configs import InferenceRPUConfig, SingleRPUConfig
from aihwkit.simulator.parameters import BoundManagementType, NoiseManagementType
from aihwkit.simulator.rpu_base import cuda, manual_seed
from aihwkit.simulator.tiles import AnalogTile, InferenceTile

from .helpers.decorators import parametrize_over_tiles
from .helpers.testcases import AihwkitTestCase, ParametrizedTestCase, SKIP_CUDA_TESTS
from .helpers.tiles import Inference, InferenceCuda


def _run_in_fresh_process(function, *args, **kwargs):
    """Isolate process-wide seeds and start with fresh native random states."""
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
        return executor.submit(function, *args, **kwargs).result()


@no_grad()
def _sample_noise(device, seed, cuda_seed=None):
    """Use zero inputs and no bias so the output contains only native noise."""
    manual_seed(seed)
    if cuda_seed is not None:
        cuda.manual_seed(cuda_seed)

    config = InferenceRPUConfig()
    config.forward.out_noise = 0.05
    config.forward.out_res = -1.0
    config.forward.bound_management = BoundManagementType.NONE
    config.forward.noise_management = NoiseManagementType.NONE
    first = InferenceTile(16, 16, config).to(device).eval()
    second = InferenceTile(16, 16, config).to(device).eval()

    small = zeros(4, 16, device=device)
    large = zeros(128, 16, device=device)
    return {
        "first pass": first(small).cpu().numpy(),
        "second pass": first(small).cpu().numpy(),
        # Growing the CUDA state buffer must not replay the first batch.
        "larger batch": first(large)[: small.size(0)].cpu().numpy(),
        "second tile": second(small).cpu().numpy(),
    }


def _sample_devices(seed):
    """Collect hidden parameters by construction seed."""
    manual_seed(seed)
    config = SingleRPUConfig()
    parameters = {}
    for construction_seed in (0, 123, 456):
        config.device.construction_seed = construction_seed
        tile = AnalogTile(4, 4, config)
        parameters[construction_seed] = stack(list(tile.get_hidden_parameters().values())).numpy()
    return parameters


@parametrize_over_tiles([Inference, InferenceCuda])
class ManualSeedTest(ParametrizedTestCase):
    """Test native output noise across fresh processes."""

    def test_output_noise(self):
        """Replay the same sequence while keeping draws and tiles distinct."""
        if self.use_cuda and not is_available():
            self.skipTest("CUDA device required")

        device = "cuda" if self.use_cuda else "cpu"
        first = _run_in_fresh_process(_sample_noise, device, seed=0)
        replay = _run_in_fresh_process(_sample_noise, device, seed=0)
        # Changing just the high bit catches accidental truncation to 32 bits.
        other = _run_in_fresh_process(_sample_noise, device, seed=2**63)

        for name, output in first.items():
            with self.subTest(draw=name):
                assert_array_equal(output, replay[name])
                self.assertFalse(array_equal(output, other[name]))

        for left, right in combinations(first, 2):
            with self.subTest(left=left, right=right):
                self.assertFalse(array_equal(first[left], first[right]))


class ConstructionSeedTest(AihwkitTestCase):
    """Test seed selection for native device construction."""

    def test_construction_seed(self):
        """Only devices with the default construction seed follow the manual seed."""
        first = _run_in_fresh_process(_sample_devices, seed=0)
        replay = _run_in_fresh_process(_sample_devices, seed=0)
        other = _run_in_fresh_process(_sample_devices, seed=1)

        assert_array_equal(first[0], replay[0])
        self.assertFalse(array_equal(first[0], other[0]))
        assert_array_equal(first[123], other[123])
        self.assertFalse(array_equal(first[123], first[456]))


class CudaManualSeedTest(AihwkitTestCase):
    """Test the CUDA-specific seed binding."""

    @skipIf(SKIP_CUDA_TESTS or not is_available(), "CUDA simulator required")
    def test_cuda_manual_seed(self):
        """The CUDA-specific seed overrides the common seed for CUDA noise."""
        expected = _run_in_fresh_process(_sample_noise, "cuda", seed=0)
        actual = _run_in_fresh_process(_sample_noise, "cuda", seed=1, cuda_seed=0)
        for name, output in expected.items():
            assert_array_equal(output, actual[name], err_msg=name)

    @skipIf(cuda.is_compiled(), "Requires a CPU-only build")
    def test_cpu_only(self):
        """A CPU-only build reports that CUDA seeding is unavailable."""
        with self.assertRaisesRegex(RuntimeError, "without CUDA support"):
            cuda.manual_seed(0)
