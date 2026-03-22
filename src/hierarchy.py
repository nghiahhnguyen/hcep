"""
Hierarchy data structures and synthetic hierarchy builder for HCEP.

A hierarchy is a DAG (directed acyclic graph) where nodes are concepts
and edges represent parent-child (general-to-specific) relationships.
"""

import torch
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from collections import defaultdict


@dataclass
class HierarchyContext:
    """All hierarchy-related mappings needed by beam path hierarchical OMP.

    Attributes:
        hierarchy: Parent synset -> list of child synsets.
        synset_to_atom_idx: Synset ID -> list of atom (column) indices in the dictionary.
            Root synsets map to their concept embedding atoms.
            Child synsets map to their residual (edge) atoms.
        parent_child_to_atom: parent_synset -> {child_synset -> atom_index} for
            residual vectors that encode the parent-to-child transition.
        atom_to_concept_name: Optional human-readable names for atoms.
    """
    hierarchy: Dict[str, List[str]]
    synset_to_atom_idx: Dict[str, List[int]]
    parent_child_to_atom: Dict[str, Dict[str, int]]
    atom_to_concept_name: Optional[Dict[int, str]] = None


def build_concept_to_node_mapping(ctx: HierarchyContext) -> Dict[int, str]:
    """Reverse synset_to_atom_idx: atom index -> synset ID."""
    mapping = {}
    for synset_id, atom_indices in ctx.synset_to_atom_idx.items():
        for idx in atom_indices:
            mapping[idx] = synset_id
    return mapping


def find_root_synsets(hierarchy: Dict[str, List[str]]) -> Set[str]:
    """Find synsets that have no parent (i.e. never appear as a child)."""
    all_children = set()
    for children in hierarchy.values():
        all_children.update(children)
    all_synsets = set(hierarchy.keys()) | all_children
    return all_synsets - all_children


def create_synthetic_hierarchy(
    depth: int = 3,
    branching_factor: int = 3,
    signal_dim: int = 128,
) -> Tuple[HierarchyContext, torch.Tensor]:
    """Build a synthetic balanced tree hierarchy with random embeddings.

    Returns a HierarchyContext and a dictionary tensor (signal_dim x num_atoms).
    Root synsets get random concept embeddings. Each edge gets a residual atom
    (child_embedding - parent_embedding).

    Args:
        depth: Number of levels below root (depth=1 means root + leaves).
        branching_factor: Number of children per node.
        signal_dim: Embedding dimension.

    Returns:
        (context, dictionary) where dictionary is (signal_dim, num_atoms).
    """
    # Build hierarchy dict and per-synset embeddings via BFS
    hierarchy: Dict[str, List[str]] = {}
    synset_embeddings: Dict[str, torch.Tensor] = {}
    counter = 0

    # Root node
    root_id = f"s{counter}"
    counter += 1
    synset_embeddings[root_id] = torch.randn(signal_dim)

    queue = [(root_id, 0)]  # (node_id, current_depth)
    while queue:
        parent, d = queue.pop(0)
        if d >= depth:
            continue
        children = []
        for _ in range(branching_factor):
            child_id = f"s{counter}"
            counter += 1
            synset_embeddings[child_id] = torch.randn(signal_dim)
            children.append(child_id)
            queue.append((child_id, d + 1))
        hierarchy[parent] = children

    # Assign atoms: one root-concept atom per root synset, one residual atom per edge
    roots = find_root_synsets(hierarchy)
    atom_idx = 0
    synset_to_atom_idx: Dict[str, List[int]] = defaultdict(list)
    parent_child_to_atom: Dict[str, Dict[str, int]] = defaultdict(dict)
    atom_to_concept_name: Dict[int, str] = {}
    atom_embeddings: List[torch.Tensor] = []

    # Root concept atoms
    for root in sorted(roots):
        emb = synset_embeddings[root]
        emb = emb / (emb.norm() + 1e-12)
        atom_embeddings.append(emb)
        synset_to_atom_idx[root].append(atom_idx)
        atom_to_concept_name[atom_idx] = root
        atom_idx += 1

    # Residual (edge) atoms
    for parent in sorted(hierarchy.keys()):
        for child in hierarchy[parent]:
            parent_emb = synset_embeddings[parent]
            child_emb = synset_embeddings[child]
            residual = child_emb - parent_emb
            residual = residual / (residual.norm() + 1e-12)
            atom_embeddings.append(residual)
            synset_to_atom_idx[child].append(atom_idx)
            parent_child_to_atom[parent][child] = atom_idx
            atom_to_concept_name[atom_idx] = f"{parent}->{child}"
            atom_idx += 1

    dictionary = torch.stack(atom_embeddings, dim=1)  # (signal_dim, num_atoms)

    ctx = HierarchyContext(
        hierarchy=dict(hierarchy),
        synset_to_atom_idx=dict(synset_to_atom_idx),
        parent_child_to_atom=dict(parent_child_to_atom),
        atom_to_concept_name=atom_to_concept_name,
    )
    return ctx, dictionary
