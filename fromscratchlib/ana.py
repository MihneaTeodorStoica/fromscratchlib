import heapq
from collections import deque
from itertools import count


def _path(parent, start, goal):
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path[::-1]


def bfs(graph, start, goal):
    """Return a shortest path by edge count, or None."""
    parent = {start: start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            return _path(parent, start, goal)
        for neighbor in graph.get(node, ()):
            if neighbor not in parent:
                parent[neighbor] = node
                queue.append(neighbor)
    return None


def dfs(graph, start, goal):
    """Return the first depth-first path, or None."""
    parent = {}
    stack = [(start, start)]
    while stack:
        node, predecessor = stack.pop()
        if node in parent:
            continue
        parent[node] = predecessor
        if node == goal:
            return _path(parent, start, goal)
        for neighbor in reversed(graph.get(node, ())):
            if neighbor not in parent:
                stack.append((neighbor, node))
    return None


def astar(graph, start, goal, heuristic):
    """Return a minimum-cost path using heuristic(node, goal), or None."""
    if start == goal:
        return [start]

    parent = {start: start}
    best_cost = {start: 0}
    order = count()
    heap = [(heuristic(start, goal), next(order), 0, start)]
    while heap:
        _, _, cost, node = heapq.heappop(heap)
        # A cheaper route can leave an older entry in the heap.
        if cost != best_cost[node]:
            continue
        if node == goal:
            return _path(parent, start, goal)
        for neighbor, edge_cost in graph.get(node, ()):
            if edge_cost < 0:
                raise ValueError("A* requires nonnegative edge costs")
            new_cost = cost + edge_cost
            if new_cost < best_cost.get(neighbor, float("inf")):
                best_cost[neighbor] = new_cost
                parent[neighbor] = node
                priority = new_cost + heuristic(neighbor, goal)
                heapq.heappush(heap, (priority, next(order), new_cost, neighbor))
    return None
