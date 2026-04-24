package com.aiprojects;

import java.util.*;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Project 3: ID3 Decision Tree Classifier
 * Builds a decision tree using information gain (entropy-based).
 */
public class DecisionTreeDemo {

    record DataPoint(String[] features, String label) {}

    static class TreeNode {
        String featureName;
        int featureIndex;
        String label;         // leaf label
        Map<String, TreeNode> children = new LinkedHashMap<>();

        boolean isLeaf() { return label != null; }
    }

    static class DecisionTree {
        private TreeNode root;
        private final String[] featureNames;

        DecisionTree(String[] featureNames) {
            this.featureNames = featureNames;
        }

        void fit(List<DataPoint> data) {
            root = buildTree(data, new ArrayList<>(List.of(
                    IntStream.range(0, featureNames.length).boxed().toList().toArray(Integer[]::new))));
        }

        private TreeNode buildTree(List<DataPoint> data, List<Integer> features) {
            TreeNode node = new TreeNode();

            // All same class -> leaf
            Set<String> classes = data.stream().map(DataPoint::label).collect(Collectors.toSet());
            if (classes.size() == 1) {
                node.label = classes.iterator().next();
                return node;
            }
            if (features.isEmpty()) {
                node.label = majorityClass(data);
                return node;
            }

            int bestFeature = chooseBestFeature(data, features);
            node.featureIndex = bestFeature;
            node.featureName = featureNames[bestFeature];

            List<Integer> remaining = new ArrayList<>(features);
            remaining.remove(Integer.valueOf(bestFeature));

            Set<String> values = data.stream()
                    .map(d -> d.features()[bestFeature])
                    .collect(Collectors.toSet());

            for (String value : values) {
                List<DataPoint> subset = data.stream()
                        .filter(d -> d.features()[bestFeature].equals(value))
                        .toList();
                node.children.put(value, subset.isEmpty()
                        ? leafNode(majorityClass(data))
                        : buildTree(subset, remaining));
            }
            return node;
        }

        private int chooseBestFeature(List<DataPoint> data, List<Integer> features) {
            double baseEntropy = entropy(data);
            int best = features.get(0);
            double bestGain = Double.NEGATIVE_INFINITY;
            for (int f : features) {
                double gain = baseEntropy - conditionalEntropy(data, f);
                if (gain > bestGain) { bestGain = gain; best = f; }
            }
            return best;
        }

        private double entropy(List<DataPoint> data) {
            Map<String, Long> counts = data.stream()
                    .collect(Collectors.groupingBy(DataPoint::label, Collectors.counting()));
            double e = 0, n = data.size();
            for (long c : counts.values()) {
                double p = c / n;
                if (p > 0) e -= p * Math.log(p) / Math.log(2);
            }
            return e;
        }

        private double conditionalEntropy(List<DataPoint> data, int feature) {
            Map<String, List<DataPoint>> groups = data.stream()
                    .collect(Collectors.groupingBy(d -> d.features()[feature]));
            double ce = 0, n = data.size();
            for (List<DataPoint> group : groups.values())
                ce += (group.size() / n) * entropy(group);
            return ce;
        }

        private String majorityClass(List<DataPoint> data) {
            return data.stream()
                    .collect(Collectors.groupingBy(DataPoint::label, Collectors.counting()))
                    .entrySet().stream()
                    .max(Map.Entry.comparingByValue())
                    .map(Map.Entry::getKey).orElse("unknown");
        }

        private TreeNode leafNode(String label) {
            TreeNode n = new TreeNode();
            n.label = label;
            return n;
        }

        String predict(String[] features) {
            TreeNode node = root;
            while (!node.isLeaf()) {
                String val = features[node.featureIndex];
                node = node.children.getOrDefault(val, leafNode(majorityClass(List.of())));
                if (node == null) break;
            }
            return node != null ? node.label : "unknown";
        }

        void printTree(TreeNode node, String indent) {
            if (node.isLeaf()) {
                System.out.println(indent + "=> " + node.label);
                return;
            }
            for (Map.Entry<String, TreeNode> entry : node.children.entrySet()) {
                System.out.println(indent + node.featureName + " = " + entry.getKey());
                printTree(entry.getValue(), indent + "  ");
            }
        }
    }

    private static final int[] range(int n) {
        return java.util.stream.IntStream.range(0, n).toArray();
    }

    public static void main(String[] args) {
        System.out.println("=== ID3 Decision Tree Classifier ===\n");

        // Weather dataset: Outlook, Temperature, Humidity, Wind -> Play?
        String[] features = {"Outlook", "Temperature", "Humidity", "Wind"};
        List<DataPoint> data = List.of(
            new DataPoint(new String[]{"Sunny","Hot","High","Weak"}, "No"),
            new DataPoint(new String[]{"Sunny","Hot","High","Strong"}, "No"),
            new DataPoint(new String[]{"Overcast","Hot","High","Weak"}, "Yes"),
            new DataPoint(new String[]{"Rain","Mild","High","Weak"}, "Yes"),
            new DataPoint(new String[]{"Rain","Cool","Normal","Weak"}, "Yes"),
            new DataPoint(new String[]{"Rain","Cool","Normal","Strong"}, "No"),
            new DataPoint(new String[]{"Overcast","Cool","Normal","Strong"}, "Yes"),
            new DataPoint(new String[]{"Sunny","Mild","High","Weak"}, "No"),
            new DataPoint(new String[]{"Sunny","Cool","Normal","Weak"}, "Yes"),
            new DataPoint(new String[]{"Rain","Mild","Normal","Weak"}, "Yes"),
            new DataPoint(new String[]{"Sunny","Mild","Normal","Strong"}, "Yes"),
            new DataPoint(new String[]{"Overcast","Mild","High","Strong"}, "Yes"),
            new DataPoint(new String[]{"Overcast","Hot","Normal","Weak"}, "Yes"),
            new DataPoint(new String[]{"Rain","Mild","High","Strong"}, "No")
        );

        DecisionTree tree = new DecisionTree(features);
        tree.fit(data);

        System.out.println("Decision Tree Structure:");
        System.out.println("-".repeat(40));
        tree.printTree(tree.root, "");

        System.out.println("\nPredictions on training data:");
        System.out.printf("%-40s %-10s %-10s%n", "Sample", "Actual", "Predicted");
        System.out.println("-".repeat(60));

        int correct = 0;
        for (DataPoint dp : data) {
            String pred = tree.predict(dp.features());
            if (pred.equals(dp.label())) correct++;
            System.out.printf("%-40s %-10s %-10s%n",
                Arrays.toString(dp.features()), dp.label(), pred);
        }
        System.out.printf("%nAccuracy: %d/%d = %.1f%%%n", correct, data.size(),
                100.0 * correct / data.size());

        // New prediction
        String[] newDay = {"Sunny", "Mild", "Normal", "Weak"};
        System.out.printf("%nNew day %s -> Play: %s%n",
                Arrays.toString(newDay), tree.predict(newDay));
    }
}
