package com.aiprojects;

import java.util.*;
import java.util.stream.Collectors;

/**
 * Project 6: Collaborative Filtering Recommendation System
 * Uses user-based collaborative filtering with cosine similarity.
 */
public class RecommendationDemo {

    static class RecommendationEngine {
        private final Map<String, Map<String, Double>> userRatings = new LinkedHashMap<>();

        void addRating(String user, String item, double rating) {
            userRatings.computeIfAbsent(user, k -> new LinkedHashMap<>()).put(item, rating);
        }

        private double cosineSimilarity(Map<String, Double> u1, Map<String, Double> u2) {
            Set<String> common = new HashSet<>(u1.keySet());
            common.retainAll(u2.keySet());
            if (common.isEmpty()) return 0;

            double dot = 0, norm1 = 0, norm2 = 0;
            for (String item : common) dot += u1.get(item) * u2.get(item);
            for (double v : u1.values()) norm1 += v * v;
            for (double v : u2.values()) norm2 += v * v;

            return (norm1 == 0 || norm2 == 0) ? 0 : dot / (Math.sqrt(norm1) * Math.sqrt(norm2));
        }

        private double pearsonCorrelation(Map<String, Double> u1, Map<String, Double> u2) {
            Set<String> common = new HashSet<>(u1.keySet());
            common.retainAll(u2.keySet());
            if (common.size() < 2) return 0;

            double mean1 = common.stream().mapToDouble(u1::get).average().orElse(0);
            double mean2 = common.stream().mapToDouble(u2::get).average().orElse(0);

            double num = 0, d1 = 0, d2 = 0;
            for (String item : common) {
                double diff1 = u1.get(item) - mean1;
                double diff2 = u2.get(item) - mean2;
                num += diff1 * diff2;
                d1 += diff1 * diff1;
                d2 += diff2 * diff2;
            }
            return (d1 == 0 || d2 == 0) ? 0 : num / (Math.sqrt(d1) * Math.sqrt(d2));
        }

        List<Map.Entry<String, Double>> getSimilarUsers(String targetUser, int topN) {
            Map<String, Double> target = userRatings.get(targetUser);
            return userRatings.entrySet().stream()
                    .filter(e -> !e.getKey().equals(targetUser))
                    .map(e -> Map.entry(e.getKey(), pearsonCorrelation(target, e.getValue())))
                    .sorted(Map.Entry.<String, Double>comparingByValue().reversed())
                    .limit(topN)
                    .collect(Collectors.toList());
        }

        List<Map.Entry<String, Double>> recommend(String targetUser, int topN) {
            Map<String, Double> target = userRatings.get(targetUser);
            Set<String> seen = target.keySet();

            Map<String, Double> target2 = userRatings.get(targetUser);
        List<Map.Entry<String, Double>> similarUsers = userRatings.entrySet().stream()
                .filter(e -> !e.getKey().equals(targetUser))
                .map(e -> Map.entry(e.getKey(), cosineSimilarity(target2, e.getValue())))
                .filter(e -> e.getValue() > 0)
                .sorted(Map.Entry.<String, Double>comparingByValue().reversed())
                .collect(Collectors.toList());

            Map<String, Double> scoreSum = new HashMap<>();
            Map<String, Double> simSum = new HashMap<>();

            for (Map.Entry<String, Double> simEntry : similarUsers) {
                double sim = simEntry.getValue();
                if (sim < 0) continue;
                Map<String, Double> ratings = userRatings.get(simEntry.getKey());
                for (Map.Entry<String, Double> r : ratings.entrySet()) {
                    if (!seen.contains(r.getKey())) {
                        scoreSum.merge(r.getKey(), sim * r.getValue(), Double::sum);
                        simSum.merge(r.getKey(), sim, Double::sum);
                    }
                }
            }

            return scoreSum.entrySet().stream()
                    .map(e -> Map.entry(e.getKey(), e.getValue() / simSum.get(e.getKey())))
                    .sorted(Map.Entry.<String, Double>comparingByValue().reversed())
                    .limit(topN)
                    .collect(Collectors.toList());
        }
    }

    public static void main(String[] args) {
        System.out.println("=== Collaborative Filtering Recommendation System ===\n");

        RecommendationEngine engine = new RecommendationEngine();

        // Movie ratings dataset (user -> movie -> rating out of 5)
        Object[][] data = {
            {"Alice",   "The Matrix", 5.0, "Inception", 4.5, "Interstellar", 4.0, "Avatar", 2.0, "Titanic", 1.0},
            {"Bob",     "The Matrix", 4.0, "Inception", 4.0, "Interstellar", 5.0, "Dune", 4.5},
            {"Charlie", "Avatar", 5.0, "Titanic", 4.5, "La La Land", 4.0, "The Matrix", 2.0},
            {"Diana",   "Inception", 5.0, "Interstellar", 4.0, "Dune", 3.5, "The Matrix", 4.0},
            {"Eve",     "Avatar", 4.0, "Titanic", 3.5, "La La Land", 5.0, "Inception", 2.0},
            {"Frank",   "The Matrix", 4.5, "Dune", 5.0, "Interstellar", 4.5, "Inception", 3.5},
            {"Grace",   "Titanic", 5.0, "La La Land", 4.5, "Avatar", 4.0, "Inception", 1.0},
        };

        for (Object[] row : data) {
            String user = (String) row[0];
            for (int i = 1; i + 1 < row.length; i += 2)
                engine.addRating(user, (String) row[i], (Double) row[i + 1]);
        }

        // Print ratings matrix
        List<String> allItems = engine.userRatings.values().stream()
                .flatMap(m -> m.keySet().stream()).distinct().sorted().toList();
        List<String> allUsers = new ArrayList<>(engine.userRatings.keySet());

        System.out.println("Ratings Matrix (? = not rated):");
        System.out.printf("%-10s", "");
        allItems.forEach(item -> System.out.printf("%-15s", item.length() > 13 ? item.substring(0, 12) : item));
        System.out.println();
        System.out.println("-".repeat(10 + 15 * allItems.size()));

        for (String user : allUsers) {
            System.out.printf("%-10s", user);
            for (String item : allItems) {
                Double r = engine.userRatings.get(user).get(item);
                System.out.printf("%-15s", r != null ? String.format("%.1f", r) : "?");
            }
            System.out.println();
        }

        // Recommendations for Alice
        System.out.println("\nSimilar users to Alice (Pearson correlation):");
        engine.getSimilarUsers("Alice", 3).forEach(e ->
                System.out.printf("  %-10s similarity: %+.4f%n", e.getKey(), e.getValue()));

        System.out.println("\nTop recommendations for Alice:");
        List<Map.Entry<String, Double>> recs = engine.recommend("Alice", 5);
        if (recs.isEmpty()) {
            System.out.println("  No new recommendations found.");
        } else {
            for (int i = 0; i < recs.size(); i++)
                System.out.printf("  %d. %-20s predicted rating: %.2f%n",
                        i + 1, recs.get(i).getKey(), recs.get(i).getValue());
        }

        System.out.println("\nTop recommendations for Charlie:");
        engine.recommend("Charlie", 3).forEach(e ->
                System.out.printf("  %-20s predicted rating: %.2f%n", e.getKey(), e.getValue()));
    }
}
