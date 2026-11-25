"""The tools the agent is allowed to call.

Each tool is a plain, typed Python function whose docstring is what the model
reads when it decides what to call next. Tools exchange *handles* (see
:mod:`vs_agent.workspace`), never raw molecule lists.
"""

from vs_agent.tools.clustering import cluster_diverse
from vs_agent.tools.descriptors import compute_descriptors
from vs_agent.tools.filters import filter_druglike
from vs_agent.tools.io_tools import load_smiles, write_results
from vs_agent.tools.scoring import score_compounds

ALL_TOOLS = [
    load_smiles,
    compute_descriptors,
    filter_druglike,
    score_compounds,
    cluster_diverse,
    write_results,
]

TOOLS_BY_NAME = {fn.__name__: fn for fn in ALL_TOOLS}

__all__ = [
    "ALL_TOOLS",
    "TOOLS_BY_NAME",
    "cluster_diverse",
    "compute_descriptors",
    "filter_druglike",
    "load_smiles",
    "score_compounds",
    "write_results",
]
