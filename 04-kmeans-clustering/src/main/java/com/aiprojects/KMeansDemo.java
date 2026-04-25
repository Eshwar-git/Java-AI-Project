package com.aiprojects;

import java.util.*;
import java.util.stream.IntStream;

/**
 * Project 4: K-Means Clustering
 * Groups data points into K clusters using Euclidean distance.
 */
public class KMeansDemo {

    record Point(double x, double y, String label) {
        Point(double x, double y) { this(x, y, ""); }
    }

    static class KMeans {
        private final int k;
        private final int maxIterations;
        private double[][] centroids;
        private int[] assignments;
        private final Random rng;

        KMeans(int k, int maxIterations, long seed) {
            this.k = k;
            this.maxIterations = maxIterations;
            this.rng = new Random(seed);
        }

        int[] fit(List<Point> points) {
            int n = points.size();
            assignments = new int[n];
            centroids = initCentroids(points);

            for (int iter = 0; iter < maxIterations; iter++) {
                int[] newAssignments = assignClusters(points);
                boolean changed = !Arrays.equals(assignments, newAssignments);
                assignments = newAssignments;
                updateCentroids(points);
                if (!changed) {
                    System.out.println("  Converged at iteration " + (iter + 1));
                    break;
                }
            }
            return assignments;
        }

        private double[][] initCentroids(List<Point> points) {
            List<Point> shuffled = new ArrayList<>(points);
            Collections.shuffle(shuffled, rng);
            double[][] c = new double[k][2];
            for (int i = 0; i < k; i++) {
                c[i][0] = shuffled.get(i).x();
                c[i][1] = shuffled.get(i).y();
            }
            return c;
        }

        private int[] assignClusters(List<Point> points) {
            int[] result = new int[points.size()];
            for (int i = 0; i < points.size(); i++) {
                Point p = points.get(i);
                int nearest = 0;
                double minDist = Double.MAX_VALUE;
                for (int j = 0; j < k; j++) {
                    double d = euclidean(p.x(), p.y(), centroids[j][0], centroids[j][1]);
                    if (d < minDist) { minDist = d; nearest = j; }
                }
                result[i] = nearest;
            }
            return result;
        }

        private void updateCentroids(List<Point> points) {
            double[][] sums = new double[k][2];
            int[] counts = new int[k];
            for (int i = 0; i < points.size(); i++) {
                int c = assignments[i];
                sums[c][0] += points.get(i).x();
                sums[c][1] += points.get(i).y();
                counts[c]++;
            }
            for (int j = 0; j < k; j++) {
                if (counts[j] > 0) {
                    centroids[j][0] = sums[j][0] / counts[j];
                    centroids[j][1] = sums[j][1] / counts[j];
                }
            }
        }

        private double euclidean(double x1, double y1, double x2, double y2) {
            return Math.sqrt(Math.pow(x1 - x2, 2) + Math.pow(y1 - y2, 2));
        }

        double inertia(List<Point> points) {
            double total = 0;
            for (int i = 0; i < points.size(); i++) {
                int c = assignments[i];
                total += Math.pow(euclidean(points.get(i).x(), points.get(i).y(),
                        centroids[c][0], centroids[c][1]), 2);
            }
            return total;
        }

        double[][] getCentroids() { return centroids; }
    }

    public static void main(String[] args) {
        System.out.println("=== K-Means Clustering ===\n");

        Random rng = new Random(42);
        List<Point> points = new ArrayList<>();

        // Generate 3 synthetic clusters
        double[][] centers = {{2, 2}, {8, 3}, {5, 8}};
        String[] trueLabels = {"A", "B", "C"};
        int perCluster = 20;

        for (int c = 0; c < centers.length; c++) {
            for (int i = 0; i < perCluster; i++) {
                double x = centers[c][0] + rng.nextGaussian() * 0.8;
                double y = centers[c][1] + rng.nextGaussian() * 0.8;
                points.add(new Point(x, y, trueLabels[c]));
            }
        }

        System.out.println("Dataset: " + points.size() + " points from 3 true clusters\n");

        KMeans kmeans = new KMeans(3, 100, 7);
        System.out.println("Running K-Means (K=3)...");
        int[] assignments = kmeans.fit(points);

        double[][] centroids = kmeans.getCentroids();
        System.out.println("\nFinal centroids:");
        for (int i = 0; i < centroids.length; i++)
            System.out.printf("  Cluster %d: (%.3f, %.3f)%n", i, centroids[i][0], centroids[i][1]);

        System.out.printf("%nInertia (within-cluster sum of squares): %.4f%n", kmeans.inertia(points));

        // Count cluster compositions
        Map<Integer, Map<String, Integer>> composition = new TreeMap<>();
        for (int i = 0; i < points.size(); i++) {
            composition.computeIfAbsent(assignments[i], x -> new TreeMap<>())
                    .merge(points.get(i).label(), 1, Integer::sum);
        }

        System.out.println("\nCluster composition (shows alignment with true labels):");
        for (Map.Entry<Integer, Map<String, Integer>> entry : composition.entrySet())
            System.out.println("  Cluster " + entry.getKey() + ": " + entry.getValue());

        // Elbow method visualization
        System.out.println("\nElbow Method (inertia vs K):");
        System.out.println("K  | Inertia");
        System.out.println("---|--------");
        for (int k = 1; k <= 6; k++) {
            KMeans km = new KMeans(k, 100, 7);
            km.fit(points);
            double inertia = km.inertia(points);
            int bars = (int)(inertia / 10);
            System.out.printf("%-3d| %8.2f  %s%n", k, inertia, "#".repeat(Math.min(bars, 40)));
        }
    }
}
