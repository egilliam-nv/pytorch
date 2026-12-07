"""
cuDNN SDPA served by the cuDNN frontend Python API.

The provider is the frontend's ``cudnn.torch`` module: the copy vendored into
torch as ``torch._vendor.cudnn_frontend`` when torch was built with it
(``USE_CUDNN_FRONTEND_PYTHON``), else the one in an installed
``nvidia-cudnn-frontend`` package. A caller can ask for either one by name
(``provider="vendored"`` or ``"installed"``), for example to use an installed
frontend that is newer than the vendored copy.

The vendored copy's FROST kernels use an installed CuTe DSL
(``nvidia-cutlass-dsl``), which torch does not depend on. They run only with a
DSL in the range the vendored frontend was tested with; otherwise they decline
with a warning and the cuDNN backend engines serve. This module swaps the cuDNN SDPA ops (``_scaled_dot_product_cudnn_attention`` and the
varlen ops) over to it, behind a single switch:
:func:`torch.nn.attention.enable_cudnn_sdp_python`.

The package's ``install_sdpa_overrides()`` installs the overrides and returns a
handle whose ``remove()`` takes them out again. This module holds that handle,
so whether it is set is the one record of whether the switch is on.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import warnings
from typing import Protocol

from torch._vendor.packaging.version import InvalidVersion, Version


_VENDORED_ROOT = "torch._vendor.cudnn_frontend"
_VENDORED_MODULE_PATH = _VENDORED_ROOT + ".torch"
_INSTALLED_MODULE_PATH = "cudnn.torch"
_PROVIDERS = {"vendored": _VENDORED_MODULE_PATH, "installed": _INSTALLED_MODULE_PATH}
_INSTALL_FN = "install_sdpa_overrides"
# The first nvidia-cudnn-frontend release that both honors the backend
# varlen_attn selected and looks for this switch in torch.nn.attention. Older
# releases register "CUDNN" in the flash attention registry on import, a second
# switch, so they must be rejected before cudnn.torch is imported. The vendored
# copy is pinned with torch and is not checked.
_MIN_FRONTEND_VERSION = "1.32.3"


class _OverridesHandle(Protocol):
    def remove(self) -> None: ...


class _FrontendVersionError(RuntimeError):
    """The installed nvidia-cudnn-frontend is older than this switch requires."""


# Set while the provider's kernels are installed, with the provider that installed them.
_ACTIVE_HANDLE: _OverridesHandle | None = None
_ACTIVE_MODULE_PATH: str | None = None


def _find(module_path: str) -> bool:
    # find_spec imports the parent package, but not the provider itself. A
    # package that fails to load (say, a missing native library) is unavailable
    # too; enable() reports the underlying error.
    try:
        return importlib.util.find_spec(module_path) is not None
    except Exception:
        return False


def _default_module_path() -> str:
    # The vendored copy is absent when torch was built without its extension.
    if _find(_VENDORED_MODULE_PATH):
        return _VENDORED_MODULE_PATH
    return _INSTALLED_MODULE_PATH


def _module_path(provider: str | None) -> str:
    if provider is None:
        return _default_module_path()
    try:
        return _PROVIDERS[provider]
    except KeyError:
        raise ValueError(
            f"provider must be one of {sorted(_PROVIDERS)} or None, got {provider!r}"
        ) from None


def is_available(provider: str | None = None) -> bool:
    return _find(_module_path(provider))


def is_enabled() -> bool:
    return _ACTIVE_HANDLE is not None


def _check_frontend_version(module_path: str) -> None:
    # Imports only the parent package, never the provider.
    if module_path == _VENDORED_MODULE_PATH:
        return
    package_name = module_path.rpartition(".")[0]
    required = f"nvidia-cudnn-frontend>={_MIN_FRONTEND_VERSION}"
    try:
        package = importlib.import_module(package_name)
    except ModuleNotFoundError as e:
        if e.name != package_name:
            raise
        raise ModuleNotFoundError(
            f"{required} is required, but no '{package_name}' package is installed",
            name=package_name,
        ) from e
    found = getattr(package, "__version__", None)
    try:
        ok = isinstance(found, str) and Version(found) >= Version(_MIN_FRONTEND_VERSION)
    except InvalidVersion:
        ok = False
    if not ok:
        raise _FrontendVersionError(
            f"{required} is required; '{module_path}' comes from version {found}"
        )


def _cutedsl_version() -> str | None:
    try:
        return importlib.metadata.version("nvidia-cutlass-dsl")
    except importlib.metadata.PackageNotFoundError:
        return None


_FROST_POLICY_SET = False


def _require_tested_cutedsl() -> None:
    # The vendored copy promises only the CuTe DSL versions its frontend release
    # was tested with. Outside that range (or without a DSL) its FROST engines
    # decline, and the cuDNN backend engines serve.
    global _FROST_POLICY_SET
    if _FROST_POLICY_SET:
        return
    _FROST_POLICY_SET = True
    frost = importlib.import_module(_VENDORED_ROOT + ".frost")
    frost.require_tested_cutedsl()
    if frost.cutedsl_runtime_available():
        return
    floor, newest = frost.cutedsl_tested_range()
    found = _cutedsl_version()
    tested = f"nvidia-cutlass-dsl {floor} to {newest}.x"
    if found is None:
        reason = f"need the CuTe DSL ({tested}), which is not installed"
    else:
        reason = f"were tested with {tested}, not the installed {found}"
    warnings.warn(
        f"cuDNN SDPA's FROST kernels {reason}; the cuDNN backend engines serve instead.",
        stacklevel=3,
    )


def enable(provider: str | None = None) -> None:
    global _ACTIVE_HANDLE, _ACTIVE_MODULE_PATH
    module_path = _module_path(provider)
    if _ACTIVE_HANDLE is not None:
        if module_path == _ACTIVE_MODULE_PATH:
            return
        disable()
    _check_frontend_version(module_path)
    module = importlib.import_module(module_path)
    if module_path == _VENDORED_MODULE_PATH:
        _require_tested_cutedsl()
    handle = getattr(module, _INSTALL_FN)()
    if not callable(getattr(handle, "remove", None)):
        raise TypeError(
            f"{module_path}.{_INSTALL_FN}() returned {handle!r}, "
            "which has no remove() to undo it"
        )
    _ACTIVE_HANDLE = handle
    _ACTIVE_MODULE_PATH = module_path


def disable() -> None:
    global _ACTIVE_HANDLE, _ACTIVE_MODULE_PATH
    if _ACTIVE_HANDLE is not None:
        # Forget the handle only once its overrides are gone, so a failed
        # remove() leaves the switch on and retryable.
        _ACTIVE_HANDLE.remove()
        _ACTIVE_HANDLE = None
        _ACTIVE_MODULE_PATH = None
