package com.aiprojects;

import java.util.*;

/**
 * Project 7: Linear & Polynomial Regression with Gradient Descent
 * Fits a line (or polynomial curve) to data and makes predictions.
 */
public class LinearRegressionDemo {

    static class LinearRegression {
        private double weight, bias;
        private final double learningRate;
        private final int epochs;
        private final List<Double> lossHistory = new ArrayList<>();

        LinearRegression(double learningRate, int epochs) {
            this.learningRate = learningRate;
            this.epochs = epochs;
        }

        void fit(double[] x, double[] y) {
            weight = 0; bias = 0;
            int n = x.length;
            for (int epoch = 0; epoch < epochs; epoch++) {
                double dw = 0, db = 0, loss = 0;
                for (int i = 0; i < n; i++) {
                    double pred = weight * x[i] + bias;
                    double err = pred - y[i];
                    dw += err * x[i];
                    db += err;
                    loss += err * err;
                }
                weight -= learningRate * dw / n;
                bias -= learningRate * db / n;
                lossHistory.add(loss / n);
            }
        }

        double predict(double x) { return weight * x + bias; }
        double getWeight() { return weight; }
        double getBias() { return bias; }

        double r2Score(double[] x, double[] y) {
            double mean = Arrays.stream(y).average().orElse(0);
            double ssTot = 0, ssRes = 0;
            for (int i = 0; i < x.length; i++) {
                ssTot += Math.pow(y[i] - mean, 2);
                ssRes += Math.pow(y[i] - predict(x[i]), 2);
            }
            return 1 - ssRes / ssTot;
        }
    }

    static class PolynomialRegression {
        private double[] coefficients;
        private final int degree;
        private final double learningRate;
        private final int epochs;

        PolynomialRegression(int degree, double learningRate, int epochs) {
            this.degree = degree;
            this.learningRate = learningRate;
            this.epochs = epochs;
            this.coefficients = new double[degree + 1];
        }

        private double[] expand(double x) {
            double[] features = new double[degree + 1];
            for (int d = 0; d <= degree; d++) features[d] = Math.pow(x, d);
            return features;
        }

        void fit(double[] x, double[] y) {
            int n = x.length;
            for (int epoch = 0; epoch < epochs; epoch++) {
                double[] grads = new double[degree + 1];
                for (int i = 0; i < n; i++) {
                    double[] f = expand(x[i]);
                    double pred = 0;
                    for (int d = 0; d <= degree; d++) pred += coefficients[d] * f[d];
                    double err = pred - y[i];
                    for (int d = 0; d <= degree; d++) grads[d] += err * f[d];
                }
                for (int d = 0; d <= degree; d++)
                    coefficients[d] -= learningRate * grads[d] / n;
            }
        }

        double predict(double x) {
            double result = 0;
            for (int d = 0; d <= degree; d++) result += coefficients[d] * Math.pow(x, d);
            return result;
        }

        double r2Score(double[] x, double[] y) {
            double mean = Arrays.stream(y).average().orElse(0);
            double ssTot = 0, ssRes = 0;
            for (int i = 0; i < x.length; i++) {
                ssTot += Math.pow(y[i] - mean, 2);
                ssRes += Math.pow(y[i] - predict(x[i]), 2);
            }
            return 1 - ssRes / ssTot;
        }
    }

    public static void main(String[] args) {
        System.out.println("=== Linear & Polynomial Regression ===\n");

        // House price dataset: size (sqft/100) -> price ($1000s)
        double[] sizes  = {5, 7, 8, 10, 12, 14, 15, 16, 18, 20, 22, 25};
        double[] prices = {150, 200, 220, 280, 320, 380, 410, 430, 500, 560, 620, 700};

        // Linear Regression
        LinearRegression lr = new LinearRegression(0.001, 5000);
        lr.fit(sizes, prices);

        System.out.println("LINEAR REGRESSION (House Prices)");
        System.out.println("-".repeat(40));
        System.out.printf("Equation: price = %.4f * size + %.4f%n", lr.getWeight(), lr.getBias());
        System.out.printf("R² Score: %.4f%n%n", lr.r2Score(sizes, prices));

        System.out.printf("%-15s %-15s %-15s%n", "Size (sqft*100)", "Actual ($K)", "Predicted ($K)");
        System.out.println("-".repeat(45));
        for (int i = 0; i < sizes.length; i++)
            System.out.printf("%-15.0f %-15.0f %-15.1f%n",
                    sizes[i] * 100, prices[i], lr.predict(sizes[i]));

        System.out.println("\nNew predictions:");
        double[] newSizes = {11, 17, 30};
        for (double s : newSizes)
            System.out.printf("  %4.0f sqft -> $%.1fK%n", s * 100, lr.predict(s));

        // Non-linear data for polynomial regression
        System.out.println("\n\nPOLYNOMIAL REGRESSION (Degree 2)");
        System.out.println("-".repeat(40));
        double[] polyX = {-3, -2, -1, 0, 1, 2, 3, 4, 5};
        double[] polyY = {18, 9, 2, 1, 2, 5, 10, 17, 26};  // approx y = x^2 - 2x + 1

        PolynomialRegression pr = new PolynomialRegression(2, 0.01, 10000);
        pr.fit(polyX, polyY);

        System.out.printf("R² Score: %.4f%n%n", pr.r2Score(polyX, polyY));
        System.out.printf("%-10s %-10s %-10s%n", "X", "Actual Y", "Predicted");
        System.out.println("-".repeat(30));
        for (int i = 0; i < polyX.length; i++)
            System.out.printf("%-10.0f %-10.0f %-10.2f%n", polyX[i], polyY[i], pr.predict(polyX[i]));

        // Loss curve summary
        System.out.println("\nLinear Regression Training Loss (every 1000 epochs):");
        List<Double> losses = lr.lossHistory;
        for (int i = 999; i < losses.size(); i += 1000)
            System.out.printf("  Epoch %4d: Loss = %.2f%n", i + 1, losses.get(i));
    }
}
