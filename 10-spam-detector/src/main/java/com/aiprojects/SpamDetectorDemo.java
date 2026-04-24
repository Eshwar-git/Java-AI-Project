package com.aiprojects;

import java.util.*;
import java.util.stream.Collectors;

/**
 * Project 10: Email Spam Detector
 * Uses Multinomial Naive Bayes with TF-IDF weighting to classify emails.
 */
public class SpamDetectorDemo {

    enum Category { SPAM, HAM }

    static class SpamDetector {
        private final Map<Category, Map<String, Integer>> wordFreq = new EnumMap<>(Category.class);
        private final Map<Category, Integer> docCount = new EnumMap<>(Category.class);
        private final Map<Category, Integer> totalWords = new EnumMap<>(Category.class);
        private final Set<String> vocabulary = new HashSet<>();
        private final Set<String> stopWords = Set.of(
            "the","a","an","and","or","but","in","on","at","to","for","of","with","is","was","are"
        );

        SpamDetector() {
            for (Category c : Category.values()) {
                wordFreq.put(c, new HashMap<>());
                docCount.put(c, 0);
                totalWords.put(c, 0);
            }
        }

        void train(String email, Category category) {
            docCount.merge(category, 1, Integer::sum);
            for (String word : tokenize(email)) {
                vocabulary.add(word);
                wordFreq.get(category).merge(word, 1, Integer::sum);
                totalWords.merge(category, 1, Integer::sum);
            }
        }

        private List<String> tokenize(String text) {
            return Arrays.stream(text.toLowerCase().split("[^a-z]+"))
                    .filter(w -> w.length() > 2 && !stopWords.contains(w))
                    .toList();
        }

        Category classify(String email) {
            int total = docCount.values().stream().mapToInt(i -> i).sum();
            Category best = Category.HAM;
            double bestScore = Double.NEGATIVE_INFINITY;

            for (Category c : Category.values()) {
                double score = Math.log((double) docCount.get(c) / total);
                Map<String, Integer> freq = wordFreq.get(c);
                int tw = totalWords.get(c);

                for (String word : tokenize(email))
                    score += Math.log((freq.getOrDefault(word, 0) + 1.0) / (tw + vocabulary.size()));

                if (score > bestScore) { bestScore = score; best = c; }
            }
            return best;
        }

        double confidence(String email) {
            int total = docCount.values().stream().mapToInt(i -> i).sum();
            double[] scores = new double[2];
            Category[] cats = Category.values();

            for (int k = 0; k < cats.length; k++) {
                Category c = cats[k];
                scores[k] = Math.log((double) docCount.get(c) / total);
                Map<String, Integer> freq = wordFreq.get(c);
                int tw = totalWords.get(c);
                for (String word : tokenize(email))
                    scores[k] += Math.log((freq.getOrDefault(word, 0) + 1.0) / (tw + vocabulary.size()));
            }

            double max = Math.max(scores[0], scores[1]);
            double sum = Math.exp(scores[0] - max) + Math.exp(scores[1] - max);
            int spamIdx = Arrays.asList(cats).indexOf(Category.SPAM);
            return Math.exp(scores[spamIdx] - max) / sum;
        }

        List<String> getTopSpamWords(int n) {
            Map<String, Integer> spamWords = wordFreq.get(Category.SPAM);
            return spamWords.entrySet().stream()
                    .sorted(Map.Entry.<String, Integer>comparingByValue().reversed())
                    .limit(n)
                    .map(Map.Entry::getKey)
                    .toList();
        }

        Map<String, Integer> getStats() {
            return Map.of(
                "spam_docs", docCount.get(Category.SPAM),
                "ham_docs", docCount.get(Category.HAM),
                "vocabulary", vocabulary.size()
            );
        }
    }

    public static void main(String[] args) {
        System.out.println("=== Email Spam Detector (Naive Bayes) ===\n");

        SpamDetector detector = new SpamDetector();

        // Training data
        String[][] trainingEmails = {
            // SPAM
            {"Congratulations! You won a free iPhone! Click here to claim now!", "SPAM"},
            {"URGENT: Your bank account has been compromised. Verify now!", "SPAM"},
            {"Make $5000 a day working from home! No experience needed!", "SPAM"},
            {"Free Viagra! Cheap medications! Best prices! Buy now!", "SPAM"},
            {"You have been selected for a $1,000,000 lottery prize!", "SPAM"},
            {"Click here to enlarge! Special offer expires tonight!", "SPAM"},
            {"Nigerian prince needs help transferring millions, share profit!", "SPAM"},
            {"Get rich quick! Invest now! Guaranteed returns 500%!", "SPAM"},
            {"FREE credit card! No fees! Apply now! Instant approval!", "SPAM"},
            {"Lose 30 pounds in 30 days! Miracle diet pill! Order now!", "SPAM"},
            {"Hot singles in your area! Click here to meet them tonight!", "SPAM"},
            {"Your PayPal account is suspended! Verify your details immediately!", "SPAM"},
            // HAM
            {"Hi John, can we reschedule our meeting to 3pm tomorrow?", "HAM"},
            {"Please find attached the quarterly report for your review.", "HAM"},
            {"Your Amazon order has shipped. Expected delivery: Friday.", "HAM"},
            {"Team standup is moved to 10am. Conference room B.", "HAM"},
            {"Happy birthday! Hope you have a wonderful day!", "HAM"},
            {"The project deadline has been extended to next Monday.", "HAM"},
            {"I enjoyed our lunch meeting. Looking forward to next time.", "HAM"},
            {"Your flight reservation is confirmed. Check-in opens 24h before.", "HAM"},
            {"Could you please review the pull request when you get a chance?", "HAM"},
            {"Reminder: dentist appointment tomorrow at 2:30pm.", "HAM"},
            {"The code review comments have been addressed. Ready to merge.", "HAM"},
            {"Monthly newsletter: team updates and upcoming events inside.", "HAM"},
        };

        for (String[] email : trainingEmails)
            detector.train(email[0], Category.valueOf(email[1]));

        Map<String, Integer> stats = detector.getStats();
        System.out.println("Training complete:");
        System.out.println("  SPAM emails: " + stats.get("spam_docs"));
        System.out.println("  HAM  emails: " + stats.get("ham_docs"));
        System.out.println("  Vocabulary:  " + stats.get("vocabulary") + " unique words");

        System.out.println("\nTop spam indicator words: " + detector.getTopSpamWords(8));

        // Test emails
        String[][] testEmails = {
            {"Win a brand new car! Limited time offer! Click now!", "SPAM"},
            {"Hey, are you free for a call this afternoon?", "HAM"},
            {"WINNER! Claim your free gift card now! Expires soon!", "SPAM"},
            {"The budget spreadsheet is attached. Please review by EOD.", "HAM"},
            {"Buy cheap meds online! No prescription needed! 90% off!", "SPAM"},
            {"Can you share the meeting notes from yesterday?", "HAM"},
            {"Your account is blocked! Confirm details to restore access!", "SPAM"},
            {"Great work on the presentation! The client loved it.", "HAM"},
        };

        System.out.println("\n" + "=".repeat(70));
        System.out.printf("%-45s %-8s %-8s %s%n", "Email", "Actual", "Pred", "Spam%");
        System.out.println("=".repeat(70));

        int correct = 0;
        for (String[] email : testEmails) {
            String text = email[0];
            Category actual = Category.valueOf(email[1]);
            Category predicted = detector.classify(text);
            double spamConf = detector.confidence(text) * 100;
            if (actual == predicted) correct++;

            String display = text.length() > 43 ? text.substring(0, 40) + "..." : text;
            String mark = actual == predicted ? "" : " ✗";
            System.out.printf("%-45s %-8s %-8s %.1f%%%s%n",
                    display, actual, predicted, spamConf, mark);
        }

        System.out.printf("%n%nAccuracy: %d/%d = %.1f%%%n",
                correct, testEmails.length, 100.0 * correct / testEmails.length);

        // Interactive classification
        System.out.println("\nCustom email classification:");
        String[] customEmails = {
            "Please join us for a team lunch on Friday at noon.",
            "EARN MONEY FAST! Work from home! $$$! Click here NOW!",
        };
        for (String email : customEmails) {
            Category c = detector.classify(email);
            double conf = detector.confidence(email) * 100;
            System.out.printf("  [%s] (spam: %.1f%%)  \"%s\"%n", c, conf,
                    email.length() > 60 ? email.substring(0, 57) + "..." : email);
        }
    }
}
