"""Make the vendored third-party packages importable.

``diffusion_policy`` (Chi et al.) ships inside the vendored RoboFactory tree;
``robofactory`` itself is needed only for simulation (data collection, eval).
Set ``ROBOFACTORY_ROOT`` to use a RoboFactory checkout elsewhere.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROBOFACTORY_ROOT = os.environ.get("ROBOFACTORY_ROOT",
                                  os.path.join(REPO_ROOT, "third_party", "RoboFactory"))
DIFFUSION_POLICY_ROOT = os.path.join(ROBOFACTORY_ROOT, "robofactory", "policy", "Diffusion-Policy")

for _path in (DIFFUSION_POLICY_ROOT, ROBOFACTORY_ROOT):
    if os.path.isdir(_path) and _path not in sys.path:
        sys.path.insert(0, _path)
