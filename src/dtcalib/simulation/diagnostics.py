"""Native SUMO counters; cumulative values must not be summed over steps."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

PROTOCOL_VERSION = "safety-daily-v2"
COUNTERS = ("inserted", "collisions", "teleports", "discarded")


def read_diagnostics(summary_path, collision_path, statistic_path,
                     begin_s, warmup_end_s, end_s, step_length):
    phases = {
        name: dict(inserted=0, collisions=0, teleports=0, discarded=0,
                   waiting_end=0, waiting_peak=0, running_end=0)
        for name in ("warmup", "evaluation")
    }
    previous = dict.fromkeys(COUNTERS, 0)
    count = 0
    # summary time denotes the start of the simulated microstep. The row
    # already includes what happened in [time, time + step_length).
    for _, elem in ET.iterparse(summary_path, events=("end",)):
        if elem.tag != "step":
            continue
        t = float(elem.attrib["time"])
        expected = begin_s + count * step_length
        if not math.isclose(t, expected, abs_tol=1e-6):
            raise ValueError(f"Incomplete SUMO summary: expected {expected}, got {t}")
        if not begin_s <= t < end_s:
            raise ValueError(f"SUMO summary outside the run window: {t}")
        phase = phases["warmup" if t < warmup_end_s else "evaluation"]
        for key in COUNTERS:
            current = int(elem.attrib[key])
            delta = current - previous[key]
            if delta < 0:
                raise ValueError(f"SUMO counter decreased: {key}")
            phase[key] += delta
            previous[key] = current
        phase["waiting_end"] = int(elem.attrib["waiting"])
        phase["waiting_peak"] = max(phase["waiting_peak"], phase["waiting_end"])
        phase["running_end"] = int(elem.attrib["running"])
        count += 1
        elem.clear()
    expected_count = round((end_s - begin_s) / step_length)
    if count != expected_count:
        raise ValueError(f"Incomplete SUMO summary: {count}/{expected_count} steps")

    collision_counts = dict(warmup=0, evaluation=0)
    first_collision = None
    for _, elem in ET.iterparse(collision_path, events=("end",)):
        if elem.tag != "collision":
            continue
        t = float(elem.attrib["time"])
        if not begin_s <= t < end_s:
            raise ValueError(f"Collision outside the run window: {t}")
        collision_counts["warmup" if t < warmup_end_s else "evaluation"] += 1
        if first_collision is None:
            first_collision = dict(elem.attrib)
        elem.clear()
    for name in phases:
        if collision_counts[name] != phases[name]["collisions"]:
            raise ValueError(f"Collision counters disagree in {name}")

    root = ET.parse(statistic_path).getroot()
    checks = {
        "inserted": ("vehicles", "inserted"),
        "collisions": ("safety", "collisions"),
        "teleports": ("teleports", "total"),
    }
    for key, (tag, attr) in checks.items():
        if int(root.find(tag).attrib[attr]) != previous[key]:
            raise ValueError(f"SUMO statistic and summary disagree: {key}")
    return dict(protocol_version=PROTOCOL_VERSION, phases=phases,
                total=previous, first_collision=first_collision,
                microsteps=count, begin_s=begin_s, warmup_end_s=warmup_end_s,
                end_s=end_s, step_length=step_length)


def add_demand_diagnostics(diagnostics, tripinfo_path, scheduled_departures, pending_counts):
    """Count the injector's unique vehicles, excluding failed calibrator trials.

    SUMO's native discarded counter also includes failed internal Calibrator
    insertion attempts. It is not the count of lost input-demand vehicles.
    """
    cut, end = diagnostics["warmup_end_s"], diagnostics["end_s"]
    departed = dict(warmup=0, evaluation=0)
    seen = set()
    for _, elem in ET.iterparse(tripinfo_path, events=("end",)):
        if elem.tag != "tripinfo":
            continue
        vehicle_id = elem.attrib["id"]
        depart = float(elem.attrib["depart"])
        if vehicle_id in scheduled_departures and depart >= 0:
            if vehicle_id in seen or depart >= end:
                raise ValueError(f"Invalid or duplicate demand departure: {vehicle_id}")
            seen.add(vehicle_id)
            departed["warmup" if depart < cut else "evaluation"] += 1
        elem.clear()
    # The last simulated step starts at boundary - step_length. A requested
    # departure between that instant and the boundary is not eligible yet.
    step_length = diagnostics["step_length"]
    due_warmup = sum(t <= cut - step_length + 1e-9 for t in scheduled_departures.values())
    due_total = sum(t <= end - step_length + 1e-9 for t in scheduled_departures.values())
    discarded_warmup = due_warmup - departed["warmup"] - pending_counts["warmup"]
    discarded_total = due_total - sum(departed.values()) - pending_counts["evaluation"]
    if discarded_warmup < 0 or discarded_total < discarded_warmup:
        raise ValueError("Demand accounting disagrees between tripinfo and pending-vehicle snapshots: "
                         f"due={due_warmup}/{due_total}, departed={departed}, "
                         f"pending={pending_counts}, discarded={discarded_warmup}/{discarded_total}")
    for name, scheduled, discarded in (
            ("warmup", due_warmup, discarded_warmup),
            ("evaluation", due_total - due_warmup, discarded_total - discarded_warmup)):
        phase = diagnostics["phases"][name]
        phase["discarded_native"] = phase.pop("discarded")
        phase.update(demand_due=scheduled, demand_inserted=departed[name],
                     demand_discarded=discarded, demand_waiting_end=pending_counts[name])
    diagnostics["total"]["discarded_native"] = diagnostics["total"].pop("discarded")
    diagnostics["total"].update(demand_due=due_total, demand_inserted=len(seen),
                                demand_discarded=discarded_total,
                                demand_waiting_end=pending_counts["evaluation"],
                                demand_not_due_end=len(scheduled_departures) - due_total)
    return diagnostics


def simulation_validity(diagnostics, limits):
    """Safety constraints apply to both phases; waiting is a queue snapshot."""
    if diagnostics.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Missing or obsolete simulation diagnostics")
    reasons = []
    checks = ("collisions", "teleports", "demand_discarded", "demand_waiting_end")
    for phase, values in diagnostics["phases"].items():
        for key in checks:
            if "max_" + key not in limits:
                raise ValueError(f"Missing safety limit: max_{key}")
            limit = limits["max_" + key]
            if key == "demand_waiting_end" and limit is None:
                continue  # A queue is recorded; it is not automatically a lost vehicle.
            if limit is None or not isinstance(limit, (int, float)) or limit < 0:
                raise ValueError(f"Invalid safety limit: max_{key}")
            if values[key] > limit:
                reasons.append(f"{phase}.{key}={values[key]} > {limit}")
    return dict(valid=not reasons, reasons=reasons, limits=dict(limits))