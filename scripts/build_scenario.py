#!/usr/bin/env python3
"""Build the SUMO scenario of the studied freeway corridor.

The corridor is a schematic (1-D) model of a chain of five consecutive
PeMS stations of PEMS08.  Inter-station distances come from the dataset's
``distance.csv``; between every pair of stations one off-ramp (diverge) and
one on-ramp (merge with a 100 m acceleration lane) are modelled, because the
observed flows are not conserved between stations.

Outputs (all under scenario/):
  network/corridor.nod.xml, corridor.edg.xml, corridor.net.xml
  detectors/detectors.add.xml      -- E1 induction loops on every lane
  routes/routes.rou.xml            -- all origin->destination routes
  routes/vtypes.add.xml            -- default vehicle type
  mapping/detector_mapping.csv     -- real detector -> SUMO edge/lanes/loops
  scenario.json                    -- machine-readable scenario description
"""
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SC = ROOT / "scenario"

DETECTORS = ["PEMS08_005", "PEMS08_018", "PEMS08_006", "PEMS08_014", "PEMS08_076"]
PEMS_IDS = [5, 18, 6, 14, 76]
MAIN_LANES = 4
SPEED_MAIN = 29.06      # 65 mph
SPEED_RAMP = 16.67      # 60 km/h
UPSTREAM = 600.0
DOWNSTREAM = 400.0
ACC_LEN = 100.0


def read_gaps():
    gaps = {}
    with open(ROOT / "data/raw/distance.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gaps[(int(r["from"]), int(r["to"]))] = float(r["cost"])
    return [gaps[(a, b)] for a, b in zip(PEMS_IDS[:-1], PEMS_IDS[1:])]


def main():
    gaps = read_gaps()
    det_x = [UPSTREAM]
    for g in gaps:
        det_x.append(det_x[-1] + g)
    end_x = det_x[-1] + DOWNSTREAM

    # mainline nodes
    nodes = [("n_start", 0.0, 0.0, "priority")]
    ramps = []
    for i, g in enumerate(gaps):
        x0 = det_x[i]
        xd, xm = x0 + 0.30 * g, x0 + 0.55 * g
        xa = xm + min(ACC_LEN, 0.30 * g)
        nodes += [(f"div{i}", xd, 0.0, "priority"), (f"mrg{i}", xm, 0.0, "priority"),
                  (f"acc{i}", xa, 0.0, "priority")]
        ramps.append(dict(i=i, xd=xd, xm=xm, xa=xa))
    nodes.append(("n_end", end_x, 0.0, "priority"))
    for r in ramps:
        nodes += [(f"offEnd{r['i']}", r["xd"] + 150, -60.0, "priority"),
                  (f"onStart{r['i']}", r["xm"] - 200, -60.0, "priority")]

    main_nodes = [n for n in nodes if n[2] == 0.0]
    edges = []
    for a, b in zip(main_nodes[:-1], main_nodes[1:]):
        lanes = MAIN_LANES + 1 if a[0].startswith("mrg") else MAIN_LANES
        edges.append((f"m_{a[0]}", a[0], b[0], lanes, SPEED_MAIN, a[1], b[1]))
    for r in ramps:
        i = r["i"]
        edges.append((f"off{i}", f"div{i}", f"offEnd{i}", 1, SPEED_RAMP, None, None))
        edges.append((f"on{i}", f"onStart{i}", f"mrg{i}", 1, SPEED_RAMP, None, None))

    (SC / "network").mkdir(parents=True, exist_ok=True)
    with open(SC / "network/corridor.nod.xml", "w", encoding="utf-8") as f:
        f.write("<nodes>\n")
        for nid, x, y, t in nodes:
            f.write(f'    <node id="{nid}" x="{x:.2f}" y="{y:.2f}" type="{t}"/>\n')
        f.write("</nodes>\n")
    with open(SC / "network/corridor.edg.xml", "w", encoding="utf-8") as f:
        f.write("<edges>\n")
        for eid, a, b, lanes, sp, *_ in edges:
            prio = 10 if eid.startswith("m_") else 5
            f.write(f'    <edge id="{eid}" from="{a}" to="{b}" numLanes="{lanes}" '
                    f'speed="{sp:.2f}" priority="{prio}"/>\n')
        f.write("</edges>\n")
    subprocess.run(["netconvert", "-n", str(SC / "network/corridor.nod.xml"),
                    "-e", str(SC / "network/corridor.edg.xml"),
                    "-o", str(SC / "network/corridor.net.xml"),
                    "--no-turnarounds", "true", "--offset.disable-normalization", "true",
                    "--no-internal-links", "false"], check=True)

    # detectors: locate the mainline edge that contains every station position
    main_edges = [e for e in edges if e[0].startswith("m_")]
    mapping, loops = [], []
    for d, x, pid in zip(DETECTORS, det_x, PEMS_IDS):
        e = next(e for e in main_edges if e[5] <= x < e[6])
        pos = x - e[5]
        lane_ids = [f"{e[0]}_{k}" for k in range(e[3])]
        loop_ids = [f"e1_{d}_{k}" for k in range(e[3])]
        for lid, loid in zip(lane_ids, loop_ids):
            loops.append((loid, lid, pos))
        mapping.append(dict(detector_id=d, pems_station=pid, sumo_edge=e[0], position_m=round(pos, 2),
                            x_m=round(x, 2), lanes=";".join(lane_ids), sumo_loops=";".join(loop_ids)))
    (SC / "detectors").mkdir(exist_ok=True)
    with open(SC / "detectors/detectors.add.xml", "w", encoding="utf-8") as f:
        f.write("<additional>\n")
        for loid, lid, pos in loops:
            f.write(f'    <inductionLoop id="{loid}" lane="{lid}" pos="{pos:.2f}" period="300" '
                    f'file="NUL"/>\n')
        f.write("</additional>\n")
    (SC / "mapping").mkdir(exist_ok=True)
    with open(SC / "mapping/detector_mapping.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mapping[0]))
        w.writeheader()
        w.writerows(mapping)

    # routes: origins = mainline entry + on-ramps, destinations = exit + off-ramps
    main_seq = [e[0] for e in main_edges]
    def main_from(node):  # mainline edges starting at node
        idx = next(k for k, e in enumerate(main_edges) if e[1] == node)
        return main_seq[idx:]
    origins = {"entry": main_seq}
    for r in ramps:
        origins[f"on{r['i']}"] = [f"on{r['i']}"] + main_from(f"mrg{r['i']}")
    routes = []
    for o, seq in origins.items():
        # destinations: off-ramps whose diverge node lies downstream on seq, and the exit
        for r in ramps:
            i = r["i"]
            if f"m_div{i}" in seq or any(s == f"m_div{i}" for s in seq):
                pass
            cut = next((k for k, s in enumerate(seq) if s == f"m_div{i}"), None)
            if cut is not None:
                routes.append((f"r_{o}_off{i}", seq[:cut] + [f"off{i}"], o, f"off{i}"))
        routes.append((f"r_{o}_exit", seq, o, "exit"))
    (SC / "routes").mkdir(exist_ok=True)
    with open(SC / "routes/routes.rou.xml", "w", encoding="utf-8") as f:
        f.write("<routes>\n")
        for rid, seq, *_ in routes:
            f.write(f'    <route id="{rid}" edges="{" ".join(seq)}"/>\n')
        # calibrator routes (baseline): from each detector edge to the exit
        for m in mapping:
            k = main_seq.index(m["sumo_edge"])
            f.write(f'    <route id="cal_{m["detector_id"]}" edges="{" ".join(main_seq[k:])}"/>\n')
        f.write("</routes>\n")
    with open(SC / "routes/vtypes.add.xml", "w", encoding="utf-8") as f:
        f.write('<additional>\n    <vType id="car" vClass="passenger" carFollowModel="Krauss" '
                'accel="2.6" decel="4.5" sigma="0.5" tau="1.0" minGap="2.5" length="5.0" '
                'speedFactor="1.0" speedDev="0.1" lcStrategic="1.0"/>\n</additional>\n')

    desc = dict(
        name="PEMS08 corridor (stations 5-18-6-14-76)",
        net="scenario/network/corridor.net.xml",
        routes="scenario/routes/routes.rou.xml",
        vtypes="scenario/routes/vtypes.add.xml",
        detectors_add="scenario/detectors/detectors.add.xml",
        mapping="scenario/mapping/detector_mapping.csv",
        detectors=DETECTORS,
        gaps_m=gaps, detector_x_m=det_x, length_m=end_x,
        origins=list(origins), routes_od=[dict(id=r[0], origin=r[2], dest=r[3]) for r in routes],
        diverges=[dict(i=r["i"], after_detector=DETECTORS[r["i"]], edge=f"off{r['i']}") for r in ramps],
        merges=[dict(i=r["i"], before_detector=DETECTORS[r["i"] + 1], edge=f"on{r['i']}") for r in ramps],
        main_edges=main_seq,
        speed_limit_mps=SPEED_MAIN, main_lanes=MAIN_LANES,
    )
    with open(SC / "scenario.json", "w", encoding="utf-8") as f:
        json.dump(desc, f, indent=2)
    print(json.dumps(dict(gaps=gaps, det_x=det_x, n_routes=len(routes)), indent=1))


if __name__ == "__main__":
    main()
