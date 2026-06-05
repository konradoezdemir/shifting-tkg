from __future__ import annotations

from collections import defaultdict

import dgl
import numpy as np
import torch


def build_sub_graph(num_nodes, num_rels, triples, use_cuda, gpu, mode="dyn"):
    def comp_deg_norm(g):
        in_deg = g.in_degrees(range(g.number_of_nodes())).float()
        in_deg[torch.nonzero(in_deg == 0).view(-1)] = 1
        norm = 1.0 / in_deg
        return norm

    src, rel, dst = triples.transpose()
    if mode == "static":
        src, dst = np.concatenate((src, dst)), np.concatenate((dst, src))
        rel = np.concatenate((rel, rel + num_rels))
    g = dgl.DGLGraph()
    g.add_nodes(num_nodes)
    g.add_edges(src, dst)
    norm = comp_deg_norm(g)
    node_id = torch.arange(0, num_nodes, dtype=torch.long).view(-1, 1)
    g.ndata.update({"id": node_id, "norm": norm.view(-1, 1)})
    g.apply_edges(lambda edges: {"norm": edges.dst["norm"] * edges.src["norm"]})
    g.edata["type"] = torch.LongTensor(rel)

    uniq_r, r_len, r_to_e = r2e(triples, num_rels)
    g.uniq_r = uniq_r
    g.r_to_e = r_to_e
    g.r_len = r_len

    if use_cuda:
        g = g.to(gpu)
        g.r_to_e = torch.from_numpy(np.array(r_to_e))
    return g


def r2e(triplets, num_rels):
    src, rel, dst = triplets.transpose()
    del src, dst
    uniq_r = np.unique(rel)
    r_to_e = defaultdict(set)
    for src_i, rel_i, dst_i in triplets:
        r_to_e[rel_i].add(src_i)
        r_to_e[rel_i].add(dst_i)
        r_to_e[rel_i + num_rels].add(src_i)
        r_to_e[rel_i + num_rels].add(dst_i)
    r_len = []
    e_idx = []
    idx = 0
    for rel_i in uniq_r:
        r_len.append((idx, idx + len(r_to_e[rel_i])))
        e_idx.extend(list(r_to_e[rel_i]))
        idx += len(r_to_e[rel_i])
    return uniq_r, r_len, e_idx
