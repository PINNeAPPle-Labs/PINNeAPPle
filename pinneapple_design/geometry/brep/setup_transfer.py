"""Transfer face-associated CAE settings without silently dropping assignments."""
from copy import deepcopy

from .semantic_mapping import transfer_tags


def transfer_setup(setup,mapping):
    """Each category maps source face IDs to settings. Volume assignments are not supported."""
    if len(set(mapping.values()))!=len(mapping):
        raise ValueError("noninjective face mapping")
    allowed={"boundary_conditions","surface_materials","refinement","interfaces","contacts"}
    if set(setup)-allowed:
        raise ValueError("unsupported assignment category")
    return {category:deepcopy(transfer_tags(tags,mapping)) for category,tags in setup.items()}
