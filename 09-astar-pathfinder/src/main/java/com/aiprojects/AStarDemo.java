package com.aiprojects;

import java.util.*;

/**
 * Project 9: A* Pathfinding Algorithm
 * Finds the shortest path through a maze using the A* search algorithm.
 */
public class AStarDemo {

    record Point(int row, int col) {}

    static class AStarPathfinder {
        private final char[][] grid;
        private final int rows, cols;

        AStarPathfinder(char[][] grid) {
            this.grid = grid;
            this.rows = grid.length;
            this.cols = grid[0].length;
        }

        private double heuristic(Point a, Point b) {
            // Manhattan distance
            return Math.abs(a.row() - b.row()) + Math.abs(a.col() - b.col());
        }

        Optional<List<Point>> findPath(Point start, Point goal) {
            Map<Point, Double> gScore = new HashMap<>();
            Map<Point, Double> fScore = new HashMap<>();
            Map<Point, Point> cameFrom = new HashMap<>();
            Set<Point> visited = new HashSet<>();

            gScore.put(start, 0.0);
            fScore.put(start, heuristic(start, goal));

            PriorityQueue<Point> open = new PriorityQueue<>(
                    Comparator.comparingDouble(p -> fScore.getOrDefault(p, Double.MAX_VALUE)));
            open.add(start);

            while (!open.isEmpty()) {
                Point current = open.poll();

                if (current.equals(goal)) return Optional.of(reconstructPath(cameFrom, current));
                if (!visited.add(current)) continue;

                for (Point neighbor : getNeighbors(current)) {
                    if (visited.contains(neighbor)) continue;

                    double tentativeG = gScore.getOrDefault(current, Double.MAX_VALUE) + 1;
                    if (tentativeG < gScore.getOrDefault(neighbor, Double.MAX_VALUE)) {
                        cameFrom.put(neighbor, current);
                        gScore.put(neighbor, tentativeG);
                        fScore.put(neighbor, tentativeG + heuristic(neighbor, goal));
                        open.add(neighbor);
                    }
                }
            }
            return Optional.empty();
        }

        private List<Point> getNeighbors(Point p) {
            List<Point> neighbors = new ArrayList<>();
            int[][] dirs = {{-1,0},{1,0},{0,-1},{0,1}};
            for (int[] d : dirs) {
                int r = p.row() + d[0], c = p.col() + d[1];
                if (r >= 0 && r < rows && c >= 0 && c < cols && grid[r][c] != '#')
                    neighbors.add(new Point(r, c));
            }
            return neighbors;
        }

        private List<Point> reconstructPath(Map<Point, Point> cameFrom, Point current) {
            List<Point> path = new ArrayList<>();
            while (cameFrom.containsKey(current)) {
                path.add(0, current);
                current = cameFrom.get(current);
            }
            path.add(0, current);
            return path;
        }

        void printMaze(List<Point> path, Point start, Point goal) {
            Set<Point> pathSet = new HashSet<>(path);
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    Point p = new Point(r, c);
                    if (p.equals(start))      System.out.print("S ");
                    else if (p.equals(goal))  System.out.print("G ");
                    else if (pathSet.contains(p)) System.out.print(". ");
                    else System.out.print(grid[r][c] + " ");
                }
                System.out.println();
            }
        }
    }

    public static void main(String[] args) {
        System.out.println("=== A* Pathfinding Algorithm ===\n");

        char[][] maze1 = {
            {'.','.','#','.','.','.','.'},
            {'.','#','#','.','#','#','.'},
            {'.','#','.','.','.','#','.'},
            {'.','.','.',  '#','.','.','.'},
            {'#','#','.','#','.','#','#'},
            {'.','.','.','.','.','.','#'},
            {'.','#','#','#','#','.','.'},
        };

        Point start1 = new Point(0, 0), goal1 = new Point(6, 6);
        AStarPathfinder finder1 = new AStarPathfinder(maze1);

        System.out.println("Maze 1 (7x7)  S=Start, G=Goal, .=Open, #=Wall");
        System.out.println("-".repeat(30));

        Optional<List<Point>> result1 = finder1.findPath(start1, goal1);
        if (result1.isPresent()) {
            finder1.printMaze(result1.get(), start1, goal1);
            System.out.println("\nPath length: " + result1.get().size() + " steps");
            System.out.print("Route: ");
            result1.get().forEach(p -> System.out.print("(" + p.row() + "," + p.col() + ") "));
            System.out.println();
        } else {
            System.out.println("No path found!");
        }

        // Larger maze
        char[][] maze2 = {
            {'.','.','.','.','.','#','.','.','.','.'},
            {'#','#','.',  '#','.','#','.','#','#','.'},
            {'.','.','.',  '#','.','.','.','.','.', '.'},
            {'.','#','#','#','#','#','#','#','.','.'},
            {'.','.','.','.','.','.','#','.','.','#'},
            {'#','#','#','.',  '#','.','#','.','#','.'},
            {'.','.','.','.','#','.','.','.','.', '.'},
            {'.','#','#','.',  '#','#','#','#','#','.'},
            {'.','.','.','.','.','.','.','.','#', '.'},
            {'.','#','#','#','.',  '#','.','.','.','.'},
        };

        Point start2 = new Point(0, 0), goal2 = new Point(9, 9);
        AStarPathfinder finder2 = new AStarPathfinder(maze2);

        System.out.println("\n\nMaze 2 (10x10)  S=Start, G=Goal, .=Path, #=Wall");
        System.out.println("-".repeat(35));

        Optional<List<Point>> result2 = finder2.findPath(start2, goal2);
        if (result2.isPresent()) {
            finder2.printMaze(result2.get(), start2, goal2);
            System.out.println("\nPath length: " + result2.get().size() + " steps");
        } else {
            System.out.println("No path found!");
        }

        // Blocked maze
        char[][] blockedMaze = {
            {'.','#','.'},
            {'#','#','#'},
            {'.','#','.'},
        };
        Point bStart = new Point(0, 0), bGoal = new Point(2, 2);
        AStarPathfinder blockedFinder = new AStarPathfinder(blockedMaze);
        Optional<List<Point>> blocked = blockedFinder.findPath(bStart, bGoal);
        System.out.println("\n\nBlocked maze test: " +
                (blocked.isPresent() ? "Path found (unexpected!)" : "Correctly detected: no path exists"));
    }
}
