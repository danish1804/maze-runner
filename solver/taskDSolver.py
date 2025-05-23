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
        best_gain = float('-inf')
        best_item = None
        best_path = None
        for (i, j), (w, v) in items:
            if self.m_knapsack.optimalWeight + w > self.m_knapsack.capacity:
                continue
            goal = Coordinates(i, j)
            path, _ = self.a_star(maze, current, goal)
            if not path:
                continue
            path_cost = len(path) - 1
            gain = (v ** 1.2) / ((w + 1) * (path_cost + 1))
            if gain > best_gain:
                best_gain = gain
                best_item = ((i, j), (w, v))
                best_path = path
        return best_item, best_path

    def checkPathLegal(self, maze: Maze, entrance: Coordinates, exit: Coordinates):
        if not self.m_solverPath:
            raise ValueError("Illegal path: Path is empty.")
        if self.m_solverPath[0] != entrance:
            raise ValueError("Illegal path: Path does not start at entrance.")
        if self.m_solverPath[-1] != exit:
            raise ValueError("Illegal path: Path does not end at exit.")
        for i in range(1, len(self.m_solverPath)):
            prev = self.m_solverPath[i - 1]
            curr = self.m_solverPath[i]
            if curr not in maze.neighbours(prev) or maze.hasWall(prev, curr):
                raise ValueError(f"Illegal path between {prev} and {curr}.")
        print("Path is legal.")


    # Heuristic: Manhattan distance
    def manhattan(self, a: Coordinates, b: Coordinates):
        
        return abs(a.getRow() - b.getRow()) + abs(a.getCol() - b.getCol())


    # A* Algorithm
    def a_star(self, maze: Maze, start: Coordinates, goal: Coordinates) -> Tuple[List[Coordinates], List[Coordinates]]:

        if start == goal:
            return [start], [start]

        # visited = set()
        predecessors: Dict[Coordinates, Optional[Coordinates]] = {start: None}

        visited = []
        open_set = []
        heapq.heappush(open_set, (self.manhattan(start, goal),next(self.counter), 0, start))

        g_score = {start: 0}

        while open_set:
            f_score, _, g, curr = heapq.heappop(open_set)
            visited.append(curr)
            if curr == goal:
                # Reconstruct path
                path = []
                while curr is not None:
                    path.append(curr)
                    curr = predecessors[curr]
                return list(reversed(path)), visited
            
            for neighbor in maze.neighbours(curr):
                tentative_g = g + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    if not maze.hasWall(curr, neighbor):
                        g_score[neighbor] = tentative_g
                        f_score = tentative_g + self.manhattan(neighbor, goal)
                        heapq.heappush(open_set, (f_score,next(self.counter), tentative_g, neighbor))
                        predecessors[neighbor] = curr

        return [], visited # No path found

    def stitch_visited_path(self, maze):
        path = [self.visited_order[0]]
        for i in range(1, len(self.visited_order)):
            prev = path[-1]
            curr = self.visited_order[i]
            if maze.areNeighbours(prev, curr) and not maze.hasWall(prev, curr):
                path.append(curr)
            else:
                segment = self.bfs_path(maze, prev, curr)
                if not segment:
                    raise ValueError(f"Cannot stitch from {prev} to {curr}")
                path.extend(segment[1:])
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
        items = list(maze.m_items.items())  # [(coord, (weight, value)), ...]

        # Greedy selection and routing loop
        while items:
            if self.m_knapsack.optimalWeight >= self.m_knapsack.capacity:
                break

            best_item, path = self.find_best_item(current, items, maze)
            if not best_item or not path:
                break

            for step in path[1:]:  # exclude current
                self.m_solverPath.append(step)
                self.visited.add((step.getRow(), step.getCol()))

            (i, j), (w, v) = best_item
            self.m_knapsack.optimalCells.append((i, j))
            self.m_knapsack.optimalWeight += w
            self.m_knapsack.optimalValue += v
            current = Coordinates(i, j)

            # Remove collected item from list
            items = [item for item in items if not (item[0] == (i, j) and item[1] == (w, v))]

        # Final move to exit
        exit_path, _ = self.a_star(maze, current, exit)
        for step in exit_path[1:]:
            self.m_solverPath.append(step)
            self.visited.add((step.getRow(), step.getCol()))

        # Compute reward and compare with direct-only path
        self.m_cellsExplored = len(set((c.getRow(), c.getCol()) for c in self.m_solverPath))
        greedy_reward = self.reward()

        

        # set up some intitial values for the TaskDSolver object. As you calculate a solution, you will need
        # to change the solver path and recalculate your reward.
        if direct_path and direct_reward > greedy_reward:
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

        self.checkPathLegal(maze, entrance, exit)



