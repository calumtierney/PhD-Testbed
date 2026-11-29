"""Tables for the paper from the factory-cell result files, so that every number
quoted traces to a file written by `viz.run_cell_experiment` or
`viz.run_cell_sensitivity`, never to a number typed by hand.

    python -m viz.summarise_cell_results results/cell_results_datum_npl_residual.json \
        --no-network results/cell_results_datum_no_network_npl_residual.json \
        --sensitivity results/cell_sensitivity_..._npl_residual.json

Prints markdown tables:
  * risk of each objective's layout at each station count (simple acceptance,
    process known: objective C's own measure), and A1 / C;
  * the fewest stations each objective needs to reach the risks C reaches;
  * how each plan spends its uncertainty on the two clusters;
  * the reference network (C's layout with and without the nests);
  * the decision rule and the number of builds at a given station count;
  * the sensitivity cases (A1 / C and stations to reach).

Risk is "expected wrong decisions": PFA + PFR summed over the characteristics,
an expected count per part, not a probability.
"""
import argparse
import json
from pathlib import Path

OBJECTIVES = ("A0", "A1", "T", "C")
RISK = "simple|known"


def load(path):
    return json.loads(Path(path).read_text())


def risk_table(results, objectives=OBJECTIVES, model=RISK):
    """{k: {objective: risk of that objective's layout under `model`}} for feasible layouts."""
    table = {}
    for k in results["counts"]:
        row = {}
        for name in objectives:
            entry = results["layouts"].get(f"{name}|{k}")
            if entry and entry.get("feasible"):
                row[name] = entry["risk"][model]
        if row:
            table[k] = row
    return table


def stations_to_reach(table, reference="C", objectives=OBJECTIVES):
    """For each risk the reference objective reaches at some count, the fewest
    stations each objective needs to do as well (None: not within the counts run)."""
    counts = sorted(table)
    targets = sorted({table[k][reference] for k in counts if reference in table[k]}, reverse=True)
    out = {}
    for t in targets:
        out[t] = {name: next((k for k in counts if name in table[k] and table[k][name] <= t * (1 + 1e-9)), None)
                  for name in objectives}
    return out


def cluster_u(results, name, k):
    """(min, max) u in um of each cluster for one layout."""
    u = results["layouts"][f"{name}|{k}"]["u_um"]
    c1 = [v for n, v in u.items() if n.startswith("cluster1")]
    c2 = [v for n, v in u.items() if n.startswith("cluster2")]
    return (min(c1), max(c1)), (min(c2), max(c2))


def fmt(x):
    if x is None:
        return "-"
    return f"{x:.3g}" if x >= 1e-3 else f"{x:.2e}"


def print_main(results, label):
    print(f"\n### {label}: tracker {results.get('tracker_model', 'noise_only (not recorded)')}, "
          f"marginal process {results.get('marginal_process', 'stress (not recorded)')}")
    table = risk_table(results)
    print("\n| Stations | " + " | ".join(OBJECTIVES) + " | A1 / C |")
    print("|---" * (len(OBJECTIVES) + 2) + "|")
    for k, row in table.items():
        ratio = row["A1"] / row["C"] if "A1" in row and "C" in row else None
        print(f"| {k} | " + " | ".join(fmt(row.get(n)) for n in OBJECTIVES) + f" | {'-' if ratio is None else f'{ratio:.2f}'} |")
    print("\nStations needed to reach the risk C reaches:")
    print("| Risk at most | " + " | ".join(OBJECTIVES) + " |")
    print("|---" * (len(OBJECTIVES) + 1) + "|")
    for t, row in stations_to_reach(table).items():
        print(f"| {fmt(t)} | " + " | ".join("-" if row[n] is None else str(row[n]) for n in OBJECTIVES) + " |")
    print("\nUncertainty by cluster (u in um, min-max; cluster 1 high-capability, cluster 2 marginal):")
    for k in table:
        parts = []
        for name in ("A1", "T", "C"):
            if name in table[k]:
                (a, b), (c, d) = cluster_u(results, name, k)
                parts.append(f"{name}: {a:.1f}-{b:.1f} | {c:.1f}-{d:.1f}")
        print(f"  k={k}: " + ";  ".join(parts))
    print("\nTime proxy (min, by station count | by readings) and shots, C's layouts:")
    for k in table:
        if "C" in table[k]:
            e = results["layouts"][f"C|{k}"]
            print(f"  k={k}: {e['time_min']}  shots {e['n_shots']}")


def print_network(results, no_network):
    print("\n### Reference network: C's layout risk with and without the nests")
    a, b = risk_table(results), risk_table(no_network)
    print("| Stations | with nests | without | ratio |")
    print("|---|---|---|---|")
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k, {}).get("C"), b.get(k, {}).get("C")
        print(f"| {k} | {fmt(x)} | {fmt(y)} | {'-' if not (x and y) else f'{y / x:.0f}'} |")
    for k in sorted(b):
        if "C" in b[k]:
            (p, q), (r, s) = cluster_u(no_network, "C", k)
            print(f"  without nests k={k}: u {min(p, r):.1f}-{max(q, s):.1f} um")
    for k in sorted(a):
        if "C" in a[k]:
            (p, q), (r, s) = cluster_u(results, "C", k)
            print(f"  with nests k={k}: u {min(p, r):.1f}-{max(q, s):.1f} um")


def print_decision(results, k):
    print(f"\n### Decision rule and process knowledge at {k} stations")
    builds = results["builds"]
    unmeasured = results["unmeasured_risk"]
    print("| Builds | not measured | A1 plan, simple acceptance | A1 plan, conformance rule | R<n> plan and rule | share removed by R<n> |")
    print("|---|---|---|---|---|---|")
    for n in builds:
        none = unmeasured[f"best|n{n}"]
        a1 = results["layouts"][f"A1|{k}"]["risk"]
        own = results["layouts"].get(f"R{n}|{k}")
        r = own["risk"][f"best|n{n}"] if own and own.get("feasible") else None
        removed = None if r is None else 1 - r / none
        print(f"| {n} | {fmt(none)} | {fmt(a1[f'simple|n{n}'])} | {fmt(a1[f'best|n{n}'])} | {fmt(r)} | "
              f"{'-' if removed is None else f'{100 * removed:.0f}%'} |")
    none = unmeasured["best|known"]
    a1 = results["layouts"][f"A1|{k}"]["risk"]
    print(f"| known | {fmt(none)} | {fmt(a1['simple|known'])} | {fmt(a1['best|known'])} | - | - |")


def print_sensitivity(sens):
    print(f"\n### Sensitivity (tracker {sens.get('tracker_model', 'noise_only (not recorded)')})")
    print("| Case | A1 / C at " + ", ".join(str(k) for k in sens["counts"]) + " | A0 / C | stations to reach (A0, A1, C) |")
    print("|---|---|---|---|")
    for case, entry in sens["cases"].items():
        r1 = entry["risk_ratio_to_C"]["A1"]
        r0 = entry["risk_ratio_to_C"]["A0"]
        reach = "; ".join(f"{t}: {v['A0']}, {v['A1']}, {v['C']}" for t, v in entry["stations_to_reach"].items())
        print(f"| {case} | " + ", ".join(f"{r1[str(k)] if str(k) in r1 else r1[k]:.2f}" for k in sens["counts"])
              + " | " + ", ".join(f"{r0[str(k)] if str(k) in r0 else r0[k]:.2f}" for k in sens["counts"]) + f" | {reach} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", help="cell_results*.json files (datum frame, with the network)")
    parser.add_argument("--no-network", help="the matching no-network file")
    parser.add_argument("--sensitivity", help="a cell_sensitivity*.json file")
    parser.add_argument("--decision-stations", type=int, default=4)
    args = parser.parse_args()
    for path in args.results:
        results = load(path)
        print_main(results, Path(path).name)
        print_decision(results, args.decision_stations)
    if args.no_network:
        print_network(load(args.results[0]), load(args.no_network))
    if args.sensitivity:
        print_sensitivity(load(args.sensitivity))


if __name__ == "__main__":
    main()
