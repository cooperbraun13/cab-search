import json
import heapq
import math
from pathlib import Path


def load_graph():
    path = (Path(__file__).resolve().parent/"data"/"processed"/"zone_graph.json")
    with open(path, "r") as file:
        graph = json.load(file)

    return {
        int(zone): {
            int(neighbor) : float(travel_time)
            for neighbor, travel_time in neighbors.items()
        }
        for zone, neighbors in graph.items()
    }


def get_successors(graph, zone):
    successors = []
    for neighbor, travel_time in graph[zone].items():
        successors.append((neighbor, travel_time))
    
    return successors


def heuristic(zone, goal):
    return 0; 

    return distance / max_speed

def reconstruct_path(parent, start, goal):
    path = []
    current = goal
    while current != start:
        path.append(current)
        current = parent[current]

    path.append(start)
    path.reverse()

    return path
def ASTAR(graph,start,goal):
    frontier = []
    heapq.heappush(frontier, (heuristic(start,goal), start))

    g_cost = {start:0}
    parent = {}

    while frontier:
        f_cost, current = heapq.heappop(frontier)

        if f_cost > g_cost[current] + heuristic(current,goal):
            continue

        if current == goal:
            path = reconstruct_path(parent, start, goal)
            return path, g_cost[current]

        for neighbor, travel_time in get_successors(graph, current):
            new_cost = g_cost[current] + travel_time

            if neighbor not in g_cost or new_cost < g_cost[neighbor]:
                g_cost[neighbor] = new_cost
                parent[neighbor] = current

                f_cost = new_cost + heuristic(neighbor,goal)

                heapq.heappush(frontier, (f_cost, neighbor))

    # if no path exists
    return None, float("inf")

if __name__ == "__main__":
    graph = load_graph()
    start_zone = 78
    goal_zone = 153

    path, travel_time = ASTAR(graph, start_zone, goal_zone)

    print("Total zones:", len(graph))
    print("Starting zone:", start_zone)
    print("Destination zone:", goal_zone)
    print("Path:", path)
    print(f"Travel time: {travel_time:.2f} minutes")