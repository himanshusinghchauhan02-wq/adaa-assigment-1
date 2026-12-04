"""
INTELLIGENT COURIER PLANNING SYSTEM
BCA Competitive Coding / DSA Capstone Project

Algorithms:
1. Merge Sort: prioritize parcels by deadline, then priority.
2. 0/1 Knapsack (dynamic programming): maximize parcel priority score
   without exceeding vehicle capacity.
3. Dijkstra (adjacency list + heap): shortest paths between locations.
4. Nearest Neighbor TSP approximation: construct a delivery route.
5. Performance testing: benchmark sorting, packing, and route planning.

Run:
    python courier_planner.py

No external packages are required.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import heapq
import random
import time


@dataclass
class Parcel:
    parcel_id: str
    destination: str
    weight: int                 # Capacity units (for example, kg * 10)
    priority: int               # Higher means more important
    deadline: int               # Earlier integer means an earlier deadline


# --------------------------- PHASE 2: SORTING ---------------------------

def parcel_sort_key(parcel: Parcel) -> Tuple[int, int, str]:
    """Earlier deadline first, then higher priority, then parcel ID."""
    return (parcel.deadline, -parcel.priority, parcel.parcel_id)


def merge_sort_parcels(parcels: List[Parcel]) -> List[Parcel]:
    """Stable Merge Sort: O(n log n) time and O(n) auxiliary space."""
    if len(parcels) <= 1:
        return parcels[:]

    middle = len(parcels) // 2
    left = merge_sort_parcels(parcels[:middle])
    right = merge_sort_parcels(parcels[middle:])

    merged = []
    i = j = 0

    while i < len(left) and j < len(right):
        if parcel_sort_key(left[i]) <= parcel_sort_key(right[j]):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


# ---------------------- PHASE 2: DYNAMIC PROGRAMMING --------------------

def knapsack_select(parcels: List[Parcel], capacity: int):
    """
    0/1 Knapsack using a 2D DP table.
    Value = parcel priority. Weight = parcel weight.

    Returns:
        selected parcels, total weight, total priority, DP table
    Complexity: O(n * capacity) time and O(n * capacity) space.
    """
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        parcel = parcels[i - 1]
        for cap in range(capacity + 1):
            dp[i][cap] = dp[i - 1][cap]
            if parcel.weight <= cap:
                include = parcel.priority + dp[i - 1][cap - parcel.weight]
                dp[i][cap] = max(dp[i][cap], include)

    # Backtrack to identify which parcels were selected.
    selected = []
    cap = capacity
    for i in range(n, 0, -1):
        if dp[i][cap] != dp[i - 1][cap]:
            parcel = parcels[i - 1]
            selected.append(parcel)
            cap -= parcel.weight

    selected.reverse()
    total_weight = sum(p.weight for p in selected)
    total_priority = sum(p.priority for p in selected)
    return selected, total_weight, total_priority, dp


# --------------------------- PHASE 3: GRAPH -----------------------------

class RoadGraph:
    """Undirected weighted graph represented by an adjacency list."""

    def __init__(self):
        self.adjacency: Dict[str, List[Tuple[str, int]]] = {}

    def add_location(self, location: str):
        self.adjacency.setdefault(location, [])

    def add_road(self, a: str, b: str, distance: int):
        if distance < 0:
            raise ValueError("Dijkstra requires non-negative road distances.")
        self.add_location(a)
        self.add_location(b)
        self.adjacency[a].append((b, distance))
        self.adjacency[b].append((a, distance))

    def dijkstra(self, source: str):
        """Return shortest distances and predecessors from source."""
        if source not in self.adjacency:
            raise ValueError(f"Unknown starting location: {source}")

        distances = {node: float("inf") for node in self.adjacency}
        previous = {node: None for node in self.adjacency}
        distances[source] = 0
        heap = [(0, source)]

        while heap:
            current_distance, node = heapq.heappop(heap)
            if current_distance != distances[node]:
                continue

            for neighbor, weight in self.adjacency[node]:
                candidate = current_distance + weight
                if candidate < distances[neighbor]:
                    distances[neighbor] = candidate
                    previous[neighbor] = node
                    heapq.heappush(heap, (candidate, neighbor))

        return distances, previous

    @staticmethod
    def reconstruct_path(previous, destination: str):
        path = []
        current = destination
        while current is not None:
            path.append(current)
            current = previous[current]
        return list(reversed(path))


# ----------------------- PHASE 3: ROUTE PLANNING ------------------------

def nearest_neighbor_route(graph: RoadGraph, depot: str, destinations: List[str]):
    """
    Build a route using shortest-path distances from Dijkstra.
    At each step, visit the nearest unvisited delivery point.
    Return to the depot at the end.

    This is a heuristic/approximation, not a guaranteed optimal TSP route.
    """
    required = list(dict.fromkeys(destinations))
    if depot not in graph.adjacency:
        raise ValueError(f"Depot '{depot}' is not in the road graph.")

    for destination in required:
        if destination not in graph.adjacency:
            raise ValueError(f"Unknown delivery location: {destination}")

    route = [depot]
    route_segments = []
    total_distance = 0
    current = depot
    unvisited = set(required)
    unvisited.discard(depot)

    while unvisited:
        distances, previous = graph.dijkstra(current)
        reachable = [
            (distances[node], node)
            for node in unvisited
            if distances[node] != float("inf")
        ]
        if not reachable:
            raise ValueError("Some delivery locations are unreachable from the current route.")

        distance, next_stop = min(reachable)
        segment = graph.reconstruct_path(previous, next_stop)
        route_segments.append((segment, distance))
        route.extend(segment[1:])
        total_distance += distance
        current = next_stop
        unvisited.remove(next_stop)

    # Return to depot, unless the route already ends there.
    if current != depot:
        distances, previous = graph.dijkstra(current)
        if distances[depot] == float("inf"):
            raise ValueError("The depot cannot be reached from the final delivery point.")
        segment = graph.reconstruct_path(previous, depot)
        route_segments.append((segment, distances[depot]))
        route.extend(segment[1:])
        total_distance += distances[depot]

    return route, total_distance, route_segments


# ------------------------ SAMPLE INPUT DATA -----------------------------

def build_sample_graph():
    graph = RoadGraph()
    roads = [
        ("Depot", "A", 4),
        ("Depot", "B", 7),
        ("Depot", "C", 9),
        ("A", "B", 2),
        ("A", "D", 6),
        ("B", "C", 3),
        ("B", "D", 4),
        ("C", "D", 2),
        ("C", "E", 5),
        ("D", "E", 3),
    ]
    for a, b, distance in roads:
        graph.add_road(a, b, distance)
    return graph


def sample_parcels():
    return [
        Parcel("P101", "A", 4, 9, 2),
        Parcel("P102", "B", 3, 7, 1),
        Parcel("P103", "C", 5, 10, 3),
        Parcel("P104", "D", 2, 6, 1),
        Parcel("P105", "E", 6, 8, 4),
        Parcel("P106", "A", 3, 5, 2),
    ]


# ------------------------ PHASE 4: BENCHMARK ----------------------------

def benchmark():
    """
    Run repeatable synthetic tests at increasing input sizes.
    These measurements are illustrative and depend on the computer.
    """
    print("\nPERFORMANCE TESTING")
    print("-" * 72)
    print(f"{'Parcels':>10} {'Sort (ms)':>14} {'Knapsack (ms)':>17} {'Locations':>12}")
    rng = random.Random(42)

    for size in (10, 30, 60, 100):
        parcels = [
            Parcel(f"T{i}", f"L{rng.randint(1, 15)}",
                   rng.randint(1, 10), rng.randint(1, 20), rng.randint(1, 10))
            for i in range(size)
        ]

        start = time.perf_counter()
        sorted_parcels = merge_sort_parcels(parcels)
        sort_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        knapsack_select(sorted_parcels, capacity=100)
        pack_ms = (time.perf_counter() - start) * 1000

        print(f"{size:>10} {sort_ms:>14.3f} {pack_ms:>17.3f} {15:>12}")


# ----------------------------- MAIN -------------------------------------

def main():
    print("=" * 72)
    print("          INTELLIGENT COURIER PLANNING SYSTEM")
    print("=" * 72)

    parcels = sample_parcels()
    vehicle_capacity = 12
    depot = "Depot"

    # Step 1: Sort all parcels by deadline and priority.
    start = time.perf_counter()
    sorted_parcels = merge_sort_parcels(parcels)
    sort_time = time.perf_counter() - start

    print("\n1. SORTED PARCELS (deadline ascending, priority descending)")
    for parcel in sorted_parcels:
        print(
            f"{parcel.parcel_id}: destination={parcel.destination}, "
            f"weight={parcel.weight}, priority={parcel.priority}, "
            f"deadline={parcel.deadline}"
        )

    # Step 2: Choose the highest-priority feasible parcel combination.
    start = time.perf_counter()
    selected, total_weight, total_priority, dp_table = knapsack_select(
        sorted_parcels, vehicle_capacity
    )
    packing_time = time.perf_counter() - start

    print(f"\n2. OPTIMAL PACKING PLAN (capacity={vehicle_capacity})")
    for parcel in selected:
        print(f"Load {parcel.parcel_id} -> {parcel.destination} "
              f"(weight={parcel.weight}, priority={parcel.priority})")
    print(f"Total loaded weight: {total_weight}/{vehicle_capacity}")
    print(f"Total priority score: {total_priority}")
    print(f"DP optimum value: {dp_table[len(sorted_parcels)][vehicle_capacity]}")

    # Step 3: Build graph and show Dijkstra shortest paths from depot.
    graph = build_sample_graph()
    print("\n3. DIJKSTRA SHORTEST PATHS FROM DEPOT")
    distances, previous = graph.dijkstra(depot)
    destinations = sorted({p.destination for p in selected})

    for destination in destinations:
        path = graph.reconstruct_path(previous, destination)
        print(f"{depot} -> {destination}: distance={distances[destination]}, "
              f"path={' -> '.join(path)}")

    # Step 4: Approximate route through selected parcel destinations.
    start = time.perf_counter()
    route, route_distance, segments = nearest_neighbor_route(
        graph, depot, [p.destination for p in selected]
    )
    route_time = time.perf_counter() - start

    print("\n4. NEAREST-NEIGHBOR DELIVERY ROUTE")
    print(" -> ".join(route))
    print(f"Total route distance (including return to depot): {route_distance}")

    # Step 5: Report timings.
    print("\n5. EXECUTION TIMES")
    print(f"Merge Sort:       {sort_time * 1000:.3f} ms")
    print(f"Knapsack DP:      {packing_time * 1000:.3f} ms")
    print(f"Route planning:   {route_time * 1000:.3f} ms")

    benchmark()

    print("\n6. COMPLEXITY SUMMARY")
    print("Merge Sort: O(n log n) time, O(n) auxiliary space")
    print("Knapsack DP: O(nW) time and O(nW) space")
    print("Dijkstra: O((V + E) log V) with adjacency list and heap")
    print("Nearest Neighbor: O(k^2) selection steps, plus shortest-path runs")
    print("  where k is the number of distinct delivery locations.")
    print("\nNote: This prototype optimizes total priority within capacity.")
    print("It does not yet enforce deadline feasibility against travel time.")


if __name__ == "__main__":
    main()
