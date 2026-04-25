package com.aiprojects;

import java.util.*;

/**
 * Project 1: Naive Bayes Sentiment Analyzer
 * Classifies text as POSITIVE, NEGATIVE, or NEUTRAL using Naive Bayes.
 */
public class SentimentAnalyzer {

    enum Sentiment { POSITIVE, NEGATIVE, NEUTRAL }

    private final Map<Sentiment, Map<String, Integer>> wordCounts = new EnumMap<>(Sentiment.class);
    private final Map<Sentiment, Integer> classCounts = new EnumMap<>(Sentiment.class);
    private final Set<String> vocabulary = new HashSet<>();

    public SentimentAnalyzer() {
        for (Sentiment s : Sentiment.values()) {
            wordCounts.put(s, new HashMap<>());
            classCounts.put(s, 0);
        }
    }

    public void train(String text, Sentiment sentiment) {
        classCounts.merge(sentiment, 1, Integer::sum);
        for (String word : tokenize(text)) {
            vocabulary.add(word);
            wordCounts.get(sentiment).merge(word, 1, Integer::sum);
        }
    }

    public Sentiment classify(String text) {
        int totalDocs = classCounts.values().stream().mapToInt(i -> i).sum();
        Sentiment best = Sentiment.NEUTRAL;
        double bestScore = Double.NEGATIVE_INFINITY;

        for (Sentiment s : Sentiment.values()) {
            double score = Math.log((double) classCounts.get(s) / totalDocs);
            Map<String, Integer> counts = wordCounts.get(s);
            int totalWords = counts.values().stream().mapToInt(i -> i).sum();

            for (String word : tokenize(text)) {
                int count = counts.getOrDefault(word, 0);
                // Laplace smoothing
                score += Math.log((count + 1.0) / (totalWords + vocabulary.size()));
            }

            if (score > bestScore) {
                bestScore = score;
                best = s;
            }
        }
        return best;
    }

    private List<String> tokenize(String text) {
        return Arrays.stream(text.toLowerCase().split("[^a-z]+"))
                .filter(w -> !w.isEmpty())
                .toList();
    }

    public static void main(String[] args) {
        SentimentAnalyzer analyzer = new SentimentAnalyzer();

        // Training data
        String[][] trainingData = {
            {"I love this product, it is amazing and fantastic!", "POSITIVE"},
            {"Great quality, wonderful experience, highly recommend!", "POSITIVE"},
            {"Excellent service, very happy with my purchase!", "POSITIVE"},
            {"Best product ever, absolutely brilliant!", "POSITIVE"},
            {"Outstanding performance, exceeded all expectations!", "POSITIVE"},
            {"This is terrible, worst product I have ever bought.", "NEGATIVE"},
            {"Horrible quality, complete waste of money.", "NEGATIVE"},
            {"Awful experience, very disappointed and frustrated.", "NEGATIVE"},
            {"Never buying again, broken after one day.", "NEGATIVE"},
            {"Terrible service, rude staff, avoid at all costs.", "NEGATIVE"},
            {"The product arrived on time.", "NEUTRAL"},
            {"It is okay, nothing special about it.", "NEUTRAL"},
            {"Average quality for the price paid.", "NEUTRAL"},
            {"Does what it says, no complaints.", "NEUTRAL"},
            {"Standard product, meets basic requirements.", "NEUTRAL"},
        };

        for (String[] entry : trainingData) {
            analyzer.train(entry[0], Sentiment.valueOf(entry[1]));
        }

        // Test sentences
        String[] testSentences = {
            "This is absolutely wonderful, I love it!",
            "Terrible quality, very disappointed.",
            "It arrived yesterday and works fine.",
            "Amazing product, best purchase ever!",
            "Broken and useless, horrible experience.",
            "Okay product, nothing to write home about.",
        };

        System.out.println("=== Sentiment Analyzer (Naive Bayes) ===\n");
        System.out.printf("%-50s %s%n", "Text", "Sentiment");
        System.out.println("-".repeat(65));

        for (String sentence : testSentences) {
            Sentiment result = analyzer.classify(sentence);
            String display = sentence.length() > 48 ? sentence.substring(0, 45) + "..." : sentence;
            System.out.printf("%-50s %s%n", display, result);
        }

        System.out.println("\nTraining complete with " + trainingData.length + " examples.");
        System.out.println("Vocabulary size: " + analyzer.vocabulary.size() + " unique words.");
    }
}
