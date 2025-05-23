# -------------------------------------------------------------------
# PLEASE UPDATE THIS FILE.
# Greedy maze solver for all entrance, exit pairs
#
# __author__ = Mohammed Danish Alam S4065642
# __copyright__ = 'Copyright 2025, RMIT University'
# -------------------------------------------------------------------


from maze.util import Coordinates
from maze.maze import Maze

from knapsack.knapsack import Knapsack
from itertools import permutations

from typing import List, Dict, Optional

from collections import deque

import heapq
from itertools import count
from typing import Tuple


class TaskDSolver:
    def __init__(self, knapsack:Knapsack):
        self.m_solverPath: List[Coordinates] = []
        self.m_cellsExplored = 0 # count of UNIQUE cells visited. i.e. final count should equal len(set(self.m_solverPath))
        self.m_entranceUsed = None
        self.m_exitUsed = None
        self.m_knapsack = knapsack
        self.m_value = 0
        self.m_reward = float('-inf') # initial reward should be terrible
        self.counter = count()
        # you may which to add more parameters here, such as probabilities, etc
        # you may update these parameters using the Maze object in SolveMaze

    def reward(self):
        return self.m_knapsack.optimalValue - self.m_cellsExplored
    
    def find_best_item(self, current, items, maze):
        # Initialize the best gain and placeholders for the best item and path
        best_gain = float('-inf')
        best_item = None
        best_path = None

        # Loop through each available treasure: (i, j) is location, (w, v) is (weight, value)
        for (i, j), (w, v) in items:
            # Skip this item if it would exceed the knapsack capacity
            if self.m_knapsack.optimalWeight + w > self.m_knapsack.capacity:
                continue

            # Convert (i, j) into a Coordinates object
            goal = Coordinates(i, j)

            # Use A* to find the shortest path from the current location to the item
            path, _ = self.a_star(maze, current, goal)

            # If no valid path was found, skip this item
            if not path:
                continue

            # Compute path cost as the number of steps to reach the item
            path_cost = len(path) - 1

            # Calculate gain using the given heuristic:
            # Higher value, shorter path, and lighter weight increases gain
            gain = (v ** 1.2) / ((w + 1) * (path_cost + 1))

            # If this item has the best gain so far, remember it
            if gain > best_gain:
                best_gain = gain
                best_item = ((i, j), (w, v))
                best_path = path

        # Return the most rewarding item and its path
        return best_item, best_path


    def isValidPath(self, maze: Maze, entrance: Coordinates, exit: Coordinates):
        # Check if the solver path is empty
        if not self.m_solverPath:
            raise ValueError("Illegal path: Path is empty.")

        # Check if the path starts at the designated entrance
        if self.m_solverPath[0] != entrance:
            raise ValueError("Illegal path: Path does not start at entrance.")

        # Check if the path ends at the designated exit
        if self.m_solverPath[-1] != exit:
            raise ValueError("Illegal path: Path does not end at exit.")

        # Check that each pair of consecutive steps is valid:
        # They must be adjacent and not separated by a wall
        for i in range(1, len(self.m_solverPath)):
            prev = self.m_solverPath[i - 1]
            curr = self.m_solverPath[i]

            # If the current step is not a neighbor of the previous one,
            # or there is a wall between them, the path is invalid
            if curr not in maze.neighbours(prev) or maze.hasWall(prev, curr):
                raise ValueError(f"Illegal path between {prev} and {curr}.")

        # If all checks pass, confirm that the path is legal
        print("Path is legal.")



    # Heuristic: Manhattan distance
    def manhattan(self, a: Coordinates, b: Coordinates):
        
        return abs(a.getRow() - b.getRow()) + abs(a.getCol() - b.getCol())


    # A* Algorithm
    def a_star(self, maze: Maze, start: Coordinates, goal: Coordinates) -> Tuple[List[Coordinates], List[Coordinates]]:
        # If the start and goal are the same, return the trivial path
        if start == goal:
            return [start], [start]

        # visited = set()
        # Dictionary to store the path: node -> predecessor
        predecessors: Dict[Coordinates, Optional[Coordinates]] = {start: None}

        # List to track all visited nodes (for optional analysis/logging)
        visited = []
        open_set = []

        # Priority queue (min-heap) for A* open set: (f_score, counter, g_score, node)
        # The counter is used to break ties between nodes with equal f_score
        heapq.heappush(open_set, (self.manhattan(start, goal),next(self.counter), 0, start))

        # Dictionary to track the cheapest known cost to reach each node
        g_score = {start: 0}

        # A* main loop: process nodes with the lowest f = g + h
        while open_set:
            f_score, _, g, curr = heapq.heappop(open_set)
            visited.append(curr)

            # If we reached the goal, reconstruct and return the path
            if curr == goal:
                # Reconstruct path
                path = []
                while curr is not None:
                    path.append(curr)
                    curr = predecessors[curr]
                return list(reversed(path)), visited
            
            # Explore neighbors
            for neighbor in maze.neighbours(curr):
                tentative_g = g + 1 # Distance from start to neighbor

                # If this path to neighbor is better, record it
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    if not maze.hasWall(curr, neighbor): # Only proceed if no wall
                        g_score[neighbor] = tentative_g
                        f_score = tentative_g + self.manhattan(neighbor, goal)
                        heapq.heappush(open_set, (f_score,next(self.counter), tentative_g, neighbor))
                        predecessors[neighbor] = curr # Remember path

        # If we exhaust the open set and never reach the goal
        return [], visited # No path found

    def stitch_visited_path(self, maze):
        # Start the stitched path with the first visited coordinate
        path = [self.visited_order[0]]

        # Iterate through the visited nodes in order
        for i in range(1, len(self.visited_order)):
            prev = path[-1]               # Last node in the current path
            curr = self.visited_order[i]  # Next node to stitch

            # If the current node is directly adjacent and there's no wall, append it
            if maze.areNeighbours(prev, curr) and not maze.hasWall(prev, curr):
                path.append(curr)
            else:
                # If not directly connected, find the shortest legal segment between them
                segment = self.bfs_path(maze, prev, curr)

                # If no path found, raise an error (invalid stitching)
                if not segment:
                    raise ValueError(f"Cannot stitch from {prev} to {curr}")

                # Append all but the first node in the segment (to avoid duplication)
                path.extend(segment[1:])

        # Return the fully stitched, legal, walkable path
        return path



    def solveMaze(self, maze: Maze, entrance: Coordinates, exit: Coordinates):
        """
        Solution for Task D goes here.

        Be sure to increase self.m_cellsExplored whenever you visit a NEW cell
        Be sure to increase the knapsack_value whenever you find an item and put it in your knapsack.
        You may use the maze object to check if a cell you visit has an item
        maze.m_itemParams can be used to calculate things like predicted reward, etc. But you can only use
        maze.m_items to check if your current cell contains an item (and if so, what is its weight and value)

        Code in this function will be rigorously tested. An honest but bad solution will still gain quite a few marks.
        A cheated solution will gain 0 marks for all of Task D.
        Args:
            maze: maze object
            entrance: initial entrance coord
            exit: exit coord

        Returns: Nothing, but updates variables
        """
        # set up initial condition for knapsack. It should be empty
        self.m_solverPath = []
        self.m_knapsack.optimalCells = []
        self.m_knapsack.optimalValue = 0
        self.m_knapsack.optimalWeight = 0
        self.m_entranceUsed = entrance
        self.m_exitUsed = exit
        self.visited = set()
        self.visited_order = []

        # get intial knowledge base of the maze items. This is the only occasion we can use maze.m_items
        # get the number of items in the maze from the paramaters
        items_in_maze = maze.m_itemParams[0]
        # calculate total weight in maze form item list
        maze_item_weight = sum(weight_value[0] for weight_value in maze.m_items.values())
        # calculate total value in maze from item list
        maze_item_value = sum(weight_value[1] for weight_value in maze.m_items.values())
        
        # Prepare fallback: direct path from entrance to exit
        direct_path, _ = self.a_star(maze, entrance, exit)
        direct_reward = -len(direct_path) if direct_path else float('-inf')
        
        # Start from entrance
        current = entrance
        self.m_solverPath.append(current)
        self.visited.add((current.getRow(), current.getCol()))
        items = list(maze.m_items.items())  # Convert item dict to list of ((i,j), (w,v))

        # === Greedy loop: repeatedly pick the best-gain reachable treasure ===

        while items:
            # Stop if knapsack is full
            if self.m_knapsack.optimalWeight >= self.m_knapsack.capacity:
                break
            
            # Evaluate best next item based on gain function
            best_item, path = self.find_best_item(current, items, maze)
            if not best_item or not path:
                break # No reachable treasure or dead end

            # Traverse to item (excluding current position to avoid duplicate)
            for step in path[1:]:  # exclude current
                self.m_solverPath.append(step)
                self.visited.add((step.getRow(), step.getCol()))

            # Collect the item
            (i, j), (w, v) = best_item
            self.m_knapsack.optimalCells.append((i, j))
            self.m_knapsack.optimalWeight += w
            self.m_knapsack.optimalValue += v
            current = Coordinates(i, j)

            # Remove collected item from list
            items = [item for item in items if not (item[0] == (i, j) and item[1] == (w, v))]

        # Final move to exit
        exit_path, _ = self.a_star(maze, current, exit)
        for step in exit_path[1:]: # Skip current to avoid duplication
            self.m_solverPath.append(step)
            self.visited.add((step.getRow(), step.getCol()))

        # Compute reward and compare with direct-only path
        self.m_cellsExplored = len(set((c.getRow(), c.getCol()) for c in self.m_solverPath))
        greedy_reward = self.reward()

        

        # set up some intitial values for the TaskDSolver object. As you calculate a solution, you will need
        # to change the solver path and recalculate your reward.
        if direct_path and direct_reward > greedy_reward:
            # Fallback to direct exit route
            self.m_solverPath = direct_path
            self.m_knapsack.optimalCells = []
            self.m_knapsack.optimalValue = 0
            self.m_knapsack.optimalWeight = 0
            self.visited = set((c.getRow(), c.getCol()) for c in direct_path)
            self.m_cellsExplored = len(self.visited)
            self.m_reward = direct_reward
        else:
            self.m_reward = greedy_reward

        print("Final collected item positions:")
        for cell in self.m_knapsack.optimalCells:
            print(cell)
        print("\nWalked Path:")
        for step in self.m_solverPath:
            print(f"({step.getRow()}, {step.getCol()})")
        print(f"[Task D] Value: {self.m_knapsack.optimalValue}, "
            f"Weight: {self.m_knapsack.optimalWeight}, "
            f"Explored: {self.m_cellsExplored}, Reward: {self.m_reward}")

        # === Validate the final path ===
        self.isValidPath(maze, entrance, exit)



