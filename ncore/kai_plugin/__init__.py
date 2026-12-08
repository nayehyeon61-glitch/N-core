"""KAI-Alpha plugin: registers the Riemannian manifold core as ``architecture`` type ``riemann``.

Importing this package needs ``kai`` installed; N-core itself does not depend on KAI. Registration is
through the ``kai.plugins`` entry point declared in N-core's ``pyproject.toml``.
"""

from ncore.kai_plugin.architecture import RiemannArchConfig, RiemannCoreArchitecture

__all__ = ["RiemannArchConfig", "RiemannCoreArchitecture"]
from ncore.kai_plugin.coupled import RiemannDSArchitecture, RiemannDSConfig  # noqa: E402

__all__ += ["RiemannDSArchitecture", "RiemannDSConfig"]
