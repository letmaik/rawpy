"""
Test that rawpy feature flags are present and that CI wheels have all
expected features enabled.

The CI build scripts install zlib, libjpeg-turbo (jpeg8), libjasper,
and lcms2 on all platforms, so all codec-related flags should be True
in CI-built wheels.

When running locally (editable install), some flags may be False because
the system libraries are not installed. The test for CI-required flags
is skipped in that case.
"""

import os

import pytest
import rawpy


@pytest.mark.skipif(
    rawpy.flags is None,
    reason="libraw_config.h not available (non-CMake LibRaw build)",
)
def test_flags_present():
    """rawpy.flags should be a dict (not None) with all known keys."""
    assert rawpy.flags is not None, (
        "rawpy.flags is None — libraw_config.h was not found at build time"
    )
    expected_keys = {
        "DNGDEFLATECODEC",
        "DNGLOSSYCODEC",
        "OPENMP",
        "LCMS",
        "REDCINECODEC",
        "RAWSPEED",
        "DEMOSAIC_PACK_GPL2",
        "DEMOSAIC_PACK_GPL3",
        "X3FTOOLS",
        "6BY9RPI",
    }
    assert set(rawpy.flags.keys()) == expected_keys, (
        f"Unexpected flag keys: {set(rawpy.flags.keys()) ^ expected_keys}"
    )


@pytest.mark.skipif(
    rawpy.flags is None,
    reason="libraw_config.h not available (non-CMake LibRaw build)",
)
def test_flags_are_bool():
    """All flag values should be booleans."""
    assert rawpy.flags is not None
    for key, value in rawpy.flags.items():
        assert isinstance(value, bool), f"flags[{key!r}] = {value!r}, expected bool"



@pytest.mark.skipif(
    rawpy.flags is None,
    reason="libraw_config.h not available (non-CMake LibRaw build)",
)
@pytest.mark.skipif(
    "CI" not in os.environ,
    reason="only enforced in CI where all dependencies are installed",
)
def test_wheel_feature_flags():
    """CI wheels must have all expected feature flags enabled."""
    assert rawpy.flags is not None

    # Flags that must be True in every CI wheel.
    required_true = {
        "DNGDEFLATECODEC",  # zlib
        "DNGLOSSYCODEC",    # libjpeg-turbo (jpeg8)
        "LCMS",             # lcms2
        "X3FTOOLS",         # always enabled in setup.py
        "6BY9RPI",          # always enabled in setup.py
    }

    # Flags that must be False (not enabled / not bundled).
    required_false = {
        "RAWSPEED",         # never enabled
        "DEMOSAIC_PACK_GPL2",  # GPL, not bundled in MIT wheels
        "DEMOSAIC_PACK_GPL3",  # GPL, not bundled in MIT wheels
    }

    # LibRaw >= 0.22 dropped JasPer / RedCine codec support, and LibRaw-cmake
    # gates ENABLE_JASPER on LibRaw < 0.22. For older LibRaw versions,
    # REDCINECODEC requires libjasper which is not available on all CI
    # platforms (e.g. Ubuntu 24.04 has no libjasper-dev package).
    if rawpy.libraw_version_compiled >= (0, 22, 0):
        required_false.add("REDCINECODEC")
    elif not os.environ.get("RAWPY_CI_NO_JASPER"):
        required_true.add("REDCINECODEC")

    # OpenMP: enabled on Linux (GCC) and Windows (when VC runtime DLL found),
    # disabled on macOS (Apple Clang lacks OpenMP support).
    import sys

    if sys.platform.startswith("linux"):
        required_true.add("OPENMP")
    elif sys.platform == "darwin":
        required_false.add("OPENMP")
    # On Windows, OpenMP depends on the VC runtime DLL being found, so we
    # don't assert it either way.

    errors = []
    for flag in required_true:
        if not rawpy.flags.get(flag):
            errors.append(f"{flag} should be True but is {rawpy.flags.get(flag)}")
    for flag in required_false:
        if rawpy.flags.get(flag):
            errors.append(f"{flag} should be False but is {rawpy.flags.get(flag)}")

    assert not errors, "Feature flag mismatches:\n" + "\n".join(f"  - {e}" for e in errors)


@pytest.mark.parametrize(
    "attribute",
    ["libraw_version", "libraw_version_compiled"],
)
def test_libraw_version(attribute):
    """LibRaw versions should be tuples of three ints >= 0.21."""
    ver = getattr(rawpy, attribute)
    assert isinstance(ver, tuple), f"Expected tuple, got {type(ver)}"
    assert len(ver) == 3, f"Expected 3 elements, got {len(ver)}"
    assert all(isinstance(v, int) for v in ver), f"Expected ints, got {ver}"
    assert ver >= (0, 21, 0), f"LibRaw version {ver} is older than 0.21.0"


def test_libraw_version_abi_compatibility():
    """Runtime and compiled LibRaw versions should share major.minor."""
    assert rawpy.libraw_version[:2] == rawpy.libraw_version_compiled[:2]
