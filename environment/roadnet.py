"""Shared parsing of CityFlow road geometry, signal phases and movements."""
import json
import math


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def road_length(road):
    points = road.get("points", [])
    return sum(
        math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        for a, b in zip(points, points[1:])
    )


def parse_network(roadnet, lane_capacity=25, vehicle_length=5.0, min_gap=2.5):
    """Estimate storage per lane from road length and nominal stopped spacing."""
    if lane_capacity <= 0 or vehicle_length <= 0 or min_gap < 0:
        raise ValueError("Invalid lane capacity or vehicle spacing")
    spacing = vehicle_length + min_gap
    lengths = {}
    capacities = {}
    for road in roadnet.get("roads", []):
        length = road_length(road)
        for index, _ in enumerate(road.get("lanes", [])):
            lane = "{}_{}".format(road["id"], index)
            lengths[lane] = length
            capacities[lane] = max(1, int(length / spacing)) if length else lane_capacity

    network = {}
    for intersection in roadnet["intersections"]:
        if intersection.get("virtual", False):
            continue
        road_links = intersection.get("roadLinks", [])
        link_movements = []
        for link in road_links:
            pairs = [
                ("{}_{}".format(link["startRoad"], lane["startLaneIndex"]),
                 "{}_{}".format(link["endRoad"], lane["endLaneIndex"]))
                for lane in link.get("laneLinks", [])
            ]
            link_movements.append(list(dict.fromkeys(pairs)))
        movements = list(dict.fromkeys(pair for pairs in link_movements for pair in pairs))
        incoming = list(dict.fromkeys(pair[0] for pair in movements))
        outgoing = list(dict.fromkeys(pair[1] for pair in movements))
        lanes = incoming + outgoing
        phases = intersection.get("trafficLight", {}).get("lightphases", [])
        phase_movements = {
            index: list(dict.fromkeys(
                pair for link_id in phase.get("availableRoadLinks", [])
                for pair in link_movements[link_id]
            ))
            for index, phase in enumerate(phases) if index != 0
        }
        network[intersection["id"]] = {
            "in_lanes": incoming,
            "out_lanes": outgoing,
            "movements": movements,
            "lane_capacity": lane_capacity,
            "lane_capacities": {lane: capacities.get(lane, lane_capacity) for lane in lanes},
            "lane_lengths": {lane: lengths.get(lane, 0.0) for lane in lanes},
            "phase_movements": phase_movements,
        }
    return network
