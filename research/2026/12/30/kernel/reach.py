"""Bound physical reachability of binary selection on the frozen Kernel program bank."""

import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import regression

FROZEN_BRIDGE_SHA = "560eb46cab245b9c64a2ca51437e4562ac0dde7718d4cf0a1696a36fcce9754c"


def dominance(programs, scores, inactive):
    np = regression.np
    errors = np.array([scores[h]["errors"] for h in programs])
    probes = np.array([scores[h]["griderrors"] for h in programs])
    inactive_limits = sum(row["bad"] + row["gridbad"] for row in inactive)
    thresholds = [inactive_limits + scores[h]["bad"] + scores[h]["gridbad"] for h in programs]
    # The matrix is directed from the old deployment (row) to the challenger (column).
    query_harms = np.any(errors[None, :, :, :] > errors[:, None, :, :], axis=3).sum(axis=2)
    probe_harms = np.any(probes[None, :, :, :] > probes[:, None, :, :], axis=3).sum(axis=2)
    strict_grids = np.array([
        [int(regression.grammar.lab.improves(scores[new]["table"], scores[old]["table"])[1].sum())
         for new in programs] for old in programs
    ])
    edges = (query_harms == 0) & (probe_harms == 0) & (strict_grids == 4) & (np.array(thresholds) == 0)
    regression.require(not edges.diagonal().any() and not (edges & edges.T).any(),
                       "dominance relation is not strict")
    return dict(dominance=edges, query_harms=query_harms, probe_harms=probe_harms,
                strict_grids=strict_grids, threshold_exceedances=thresholds)


def longest_paths(edges, start_nodes):
    node_count = len(edges)
    incoming = edges.sum(axis=0).tolist()
    order = []
    ready = [i for i, degree in enumerate(incoming) if degree == 0]
    while ready:
        node = ready.pop(0)
        order.append(node)
        for successor in edges[node].nonzero()[0]:
            incoming[successor] -= 1
            if incoming[successor] == 0:
                ready.append(int(successor))
    regression.require(len(order) == node_count, "cycle in the strict dominance graph")

    paths = {}
    for node in start_nodes:
        paths[node] = [node]
    for node in order:
        if node not in paths:
            continue
        for successor in edges[node].nonzero()[0]:
            route = [*paths[node], int(successor)]
            if len(route) > len(paths.get(successor, ())):
                paths[successor] = route
    best = max(paths.values(), key=len)
    return dict(max_strict_updates=len(best) - 1, witness=best,
                nodes_after_at_least_two=sum(len(path) >= 3 for path in paths.values()),
                nodes_after_at_least_three=sum(len(path) >= 4 for path in paths.values()))


def layered_paths(edges, decisions, start_nodes, match_parent):
    """Walk one old-bank edge per active round, without allowing a reset between rounds."""
    steps = []
    paths = {node: [node] for node in start_nodes}
    for round_no in (1, 2, 3):
        routes = {}
        for row in decisions:
            if row["round"] != round_no:
                continue
            sources = [row["incumbent"]] if match_parent else paths
            for source in sources:
                if source not in paths:
                    continue
                for target in row["branches"]:
                    if edges[source, target]:
                        routes.setdefault(target, [*paths[source], target])
        steps.append(dict(round=round_no, endpoints=sorted(routes),
                          witness=next(iter(routes.values()), None)))
        paths = routes
    return steps


def reachability(lock, decisions, programs, scores, inactive):
    np = regression.np
    ids = {h: i for i, h in enumerate(programs)}
    index = dominance(programs, scores, inactive)
    edges = index["dominance"]
    same_parent_edges = np.zeros_like(edges)
    rows = []
    for decision in decisions:
        zero, one = [ids[h] for h in decision["branches"]]
        incumbent = ids[decision["incumbent"]]
        branch_wins = [bool(edges[one, zero]), bool(edges[zero, one])]
        same_parent_edges[incumbent, [zero, one]] = edges[incumbent, [zero, one]]
        rows.append(dict(slot=decision["slot"], environment=decision["environment"],
                         round=decision["active_round"], parent=decision["parent_index"],
                         incumbent=incumbent, branches=[zero, one], beats_other=branch_wins,
                         beats_incumbent=[bool(edges[incumbent, action]) for action in (zero, one)]))

    starts = sorted({d["incumbent"] for d in rows})
    winner_counts = [sum(r["beats_other"][i] for r in rows) for i in (0, 1)]
    summary = dict(
        directed_pairs_tested=len(programs) * (len(programs) - 1),
        strict_edges=int(edges.sum()),
        strict_edges_with_frozen_parent=int(same_parent_edges.sum()),
        program_bank=len(programs),
        original_parent_ids=starts,
        action_wins_other=winner_counts,
        decisions_neither_beats_other=sum(not any(r["beats_other"]) for r in rows),
        decisions_any_beats_incumbent=sum(any(r["beats_incumbent"]) for r in rows),
        decisions_by_number_beating_incumbent=[
            sum(sum(r["beats_incumbent"]) == n for r in rows) for n in (0, 1, 2)],
        active_round_coverage=[
            dict(round=g, decisions=sum(r["round"] == g for r in rows),
                 any_beats_other=sum(any(r["beats_other"]) for r in rows if r["round"] == g),
                 any_beats_incumbent=sum(any(r["beats_incumbent"]) for r in rows if r["round"] == g))
            for g in (1, 2, 3)],
        rejected_directed_pairs=dict(
            query_harm=int(np.count_nonzero(index["query_harms"])),
            probe_harm=int(np.count_nonzero(index["probe_harms"])),
            fewer_than_four_strict=int(np.count_nonzero(index["strict_grids"] < 4)) - len(programs),
            any_threshold_exceedance=sum(n > 0 for n in index["threshold_exceedances"]) * (len(programs) - 1),
        ),
    )
    return dict(grammar_sha256=lock, program_hashes=programs, summary=summary,
                matrices={name: array.tolist() if isinstance(array, np.ndarray) else array
                          for name, array in index.items()},
                decisions=rows,
                free_program_chain=longest_paths(edges, range(len(programs))),
                from_original_parents=longest_paths(edges, starts),
                same_parent_without_round_order=longest_paths(same_parent_edges, starts),
                layered_optimistic=layered_paths(edges, rows, starts, match_parent=False),
                layered_same_parent=layered_paths(edges, rows, starts, match_parent=True))


def main():
    bridge_path = Path(regression.__file__)
    bridge_hash = regression.grammar.sha(bridge_path)
    regression.require(bridge_hash == FROZEN_BRIDGE_SHA, "regression bridge differs from the frozen revision")
    lock, _, decisions, bank = regression.load_bank()
    archived, counts, scores, inactive = regression.replay(bank)
    regression.require(len(bank) == 20, "expected the 20-program Kernel bank")
    result = reachability(lock, decisions, sorted(bank), scores, inactive)
    print(json.dumps(dict(result, bridge_sha256=bridge_hash, fixed=counts,
                          verified_jetcheck_sha256=archived), allow_nan=False))


if __name__ == "__main__":
    main()
