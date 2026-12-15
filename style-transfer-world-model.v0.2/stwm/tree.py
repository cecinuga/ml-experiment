"""The entity tree moved to the shared package (stwm_utils/tree.py) when semantic STWM v1.0 started using it too.

This module keeps v0.2's imports working unchanged: every name, the private helpers included.
"""

from stwm_utils.tree import *  # noqa: F401,F403
from stwm_utils.tree import _fine_regions, _lift, _nodes_after  # noqa: F401
