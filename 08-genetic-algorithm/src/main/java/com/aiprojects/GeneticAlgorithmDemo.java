package com.aiprojects;

import java.util.*;
import java.util.stream.IntStream;

/**
 * Project 8: Genetic Algorithm for Travelling Salesman Problem (TSP)
 * Evolves routes to find a near-optimal path visiting all cities.
 */
public class GeneticAlgorithmDemo {

    record City(String name, double x, double y) {
        double distanceTo(City other) {
            return Math.sqrt(Math.pow(x - other.x, 2) + Math.pow(y - other.y, 2));
        }
    }

    static class GeneticAlgorithm {
        private final List<City> cities;
        private final int populationSize;
        private final double mutationRate;
        private final double crossoverRate;
        private final int generations;
        private final Random rng;

        private List<int[]> population;
        private double bestDistance;
        private int[] bestRoute;

        GeneticAlgorithm(List<City> cities, int popSize, double mutRate, double crossRate, int gens, long seed) {
            this.cities = cities;
            this.populationSize = popSize;
            this.mutationRate = mutRate;
            this.crossoverRate = crossRate;
            this.generations = gens;
            this.rng = new Random(seed);
        }

        private double routeDistance(int[] route) {
            double total = 0;
            for (int i = 0; i < route.length; i++)
                total += cities.get(route[i]).distanceTo(cities.get(route[(i + 1) % route.length]));
            return total;
        }

        private double fitness(int[] route) { return 1.0 / routeDistance(route); }

        private List<int[]> initPopulation() {
            List<int[]> pop = new ArrayList<>();
            int[] base = IntStream.range(0, cities.size()).toArray();
            for (int i = 0; i < populationSize; i++) {
                int[] route = base.clone();
                shuffleArray(route);
                pop.add(route);
            }
            return pop;
        }

        private void shuffleArray(int[] arr) {
            for (int i = arr.length - 1; i > 0; i--) {
                int j = rng.nextInt(i + 1);
                int tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp;
            }
        }

        private int[] tournamentSelect(List<int[]> pop, int tournamentSize) {
            int[] best = null;
            double bestFit = -1;
            for (int i = 0; i < tournamentSize; i++) {
                int[] candidate = pop.get(rng.nextInt(pop.size()));
                double f = fitness(candidate);
                if (f > bestFit) { bestFit = f; best = candidate; }
            }
            return best;
        }

        private int[] orderCrossover(int[] parent1, int[] parent2) {
            int n = parent1.length;
            int start = rng.nextInt(n), end = rng.nextInt(n);
            if (start > end) { int t = start; start = end; end = t; }

            int[] child = new int[n];
            Arrays.fill(child, -1);
            for (int i = start; i <= end; i++) child[i] = parent1[i];

            Set<Integer> used = new HashSet<>();
            for (int i = start; i <= end; i++) used.add(parent1[i]);

            int pos = (end + 1) % n;
            for (int i = 0; i < n; i++) {
                int val = parent2[(end + 1 + i) % n];
                if (!used.contains(val)) {
                    child[pos] = val;
                    used.add(val);
                    pos = (pos + 1) % n;
                }
            }
            return child;
        }

        private void mutate(int[] route) {
            if (rng.nextDouble() < mutationRate) {
                int i = rng.nextInt(route.length), j = rng.nextInt(route.length);
                int tmp = route[i]; route[i] = route[j]; route[j] = tmp;
            }
        }

        int[] evolve() {
            population = initPopulation();
            bestDistance = Double.MAX_VALUE;
            bestRoute = population.get(0).clone();

            for (int gen = 0; gen < generations; gen++) {
                // Update best
                for (int[] route : population) {
                    double d = routeDistance(route);
                    if (d < bestDistance) { bestDistance = d; bestRoute = route.clone(); }
                }

                // Evolve
                List<int[]> nextGen = new ArrayList<>();
                nextGen.add(bestRoute.clone()); // elitism

                while (nextGen.size() < populationSize) {
                    int[] p1 = tournamentSelect(population, 5);
                    int[] p2 = tournamentSelect(population, 5);
                    int[] child = rng.nextDouble() < crossoverRate ? orderCrossover(p1, p2) : p1.clone();
                    mutate(child);
                    nextGen.add(child);
                }
                population = nextGen;

                if ((gen + 1) % 100 == 0)
                    System.out.printf("  Generation %4d | Best distance: %.2f%n", gen + 1, bestDistance);
            }
            return bestRoute;
        }

        double getBestDistance() { return bestDistance; }
    }

    public static void main(String[] args) {
        System.out.println("=== Genetic Algorithm: Travelling Salesman Problem ===\n");

        List<City> cities = List.of(
            new City("New York",    74, 40),
            new City("Los Angeles", 118, 34),
            new City("Chicago",     87, 41),
            new City("Houston",     95, 29),
            new City("Phoenix",     112, 33),
            new City("Philadelphia",75, 39),
            new City("San Antonio", 98, 29),
            new City("San Diego",   117, 32),
            new City("Dallas",      96, 32),
            new City("San Jose",    121, 37)
        );

        System.out.println("Cities: " + cities.size());
        System.out.println("Population: 100 | Generations: 500 | Mutation rate: 10%\n");

        GeneticAlgorithm ga = new GeneticAlgorithm(cities, 100, 0.1, 0.9, 500, 42);
        int[] bestRoute = ga.evolve();

        System.out.println("\nBest Route Found:");
        System.out.println("-".repeat(40));
        for (int i = 0; i < bestRoute.length; i++) {
            City c = cities.get(bestRoute[i]);
            System.out.printf("  %2d. %s%n", i + 1, c.name());
        }
        City first = cities.get(bestRoute[0]);
        System.out.printf("  Return to %s%n", first.name());
        System.out.printf("%nBest distance: %.2f units%n", ga.getBestDistance());

        // Compare with a greedy solution
        System.out.println("\nGreedy nearest-neighbor comparison:");
        boolean[] visited = new boolean[cities.size()];
        int[] greedy = new int[cities.size()];
        greedy[0] = 0; visited[0] = true;
        for (int i = 1; i < cities.size(); i++) {
            double minD = Double.MAX_VALUE; int next = -1;
            for (int j = 0; j < cities.size(); j++) {
                if (!visited[j]) {
                    double d = cities.get(greedy[i-1]).distanceTo(cities.get(j));
                    if (d < minD) { minD = d; next = j; }
                }
            }
            greedy[i] = next; visited[next] = true;
        }
        double greedyDist = 0;
        for (int i = 0; i < greedy.length; i++)
            greedyDist += cities.get(greedy[i]).distanceTo(cities.get(greedy[(i+1) % greedy.length]));

        System.out.printf("  Greedy distance: %.2f%n", greedyDist);
        System.out.printf("  GA improvement:  %.1f%%%n", (greedyDist - ga.getBestDistance()) / greedyDist * 100);
    }
}
