package com.aiprojects;

import java.util.Random;

/**
 * Project 2: Feedforward Neural Network from Scratch
 * Implements backpropagation to learn XOR and other functions.
 */
public class NeuralNetworkDemo {

    static class NeuralNetwork {
        private final double[][] weightsIH; // input -> hidden
        private final double[][] weightsHO; // hidden -> output
        private final double[] biasH;
        private final double[] biasO;
        private final int inputSize, hiddenSize, outputSize;
        private final double learningRate;
        private final Random rng = new Random(42);

        NeuralNetwork(int inputSize, int hiddenSize, int outputSize, double learningRate) {
            this.inputSize = inputSize;
            this.hiddenSize = hiddenSize;
            this.outputSize = outputSize;
            this.learningRate = learningRate;

            weightsIH = initWeights(hiddenSize, inputSize);
            weightsHO = initWeights(outputSize, hiddenSize);
            biasH = new double[hiddenSize];
            biasO = new double[outputSize];
        }

        private double[][] initWeights(int rows, int cols) {
            double[][] w = new double[rows][cols];
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                    w[i][j] = (rng.nextDouble() - 0.5) * 2;
            return w;
        }

        private double sigmoid(double x) { return 1.0 / (1.0 + Math.exp(-x)); }
        private double sigmoidDeriv(double x) { return x * (1 - x); }

        double[] forward(double[] input) {
            double[] hidden = new double[hiddenSize];
            for (int i = 0; i < hiddenSize; i++) {
                double sum = biasH[i];
                for (int j = 0; j < inputSize; j++) sum += weightsIH[i][j] * input[j];
                hidden[i] = sigmoid(sum);
            }
            double[] output = new double[outputSize];
            for (int i = 0; i < outputSize; i++) {
                double sum = biasO[i];
                for (int j = 0; j < hiddenSize; j++) sum += weightsHO[i][j] * hidden[j];
                output[i] = sigmoid(sum);
            }
            return output;
        }

        void train(double[] input, double[] target) {
            // Forward pass
            double[] hidden = new double[hiddenSize];
            for (int i = 0; i < hiddenSize; i++) {
                double sum = biasH[i];
                for (int j = 0; j < inputSize; j++) sum += weightsIH[i][j] * input[j];
                hidden[i] = sigmoid(sum);
            }
            double[] output = new double[outputSize];
            for (int i = 0; i < outputSize; i++) {
                double sum = biasO[i];
                for (int j = 0; j < hiddenSize; j++) sum += weightsHO[i][j] * hidden[j];
                output[i] = sigmoid(sum);
            }

            // Output layer error
            double[] outputError = new double[outputSize];
            double[] outputDelta = new double[outputSize];
            for (int i = 0; i < outputSize; i++) {
                outputError[i] = target[i] - output[i];
                outputDelta[i] = outputError[i] * sigmoidDeriv(output[i]);
            }

            // Hidden layer error
            double[] hiddenError = new double[hiddenSize];
            double[] hiddenDelta = new double[hiddenSize];
            for (int i = 0; i < hiddenSize; i++) {
                for (int j = 0; j < outputSize; j++) hiddenError[i] += outputDelta[j] * weightsHO[j][i];
                hiddenDelta[i] = hiddenError[i] * sigmoidDeriv(hidden[i]);
            }

            // Update weights
            for (int i = 0; i < outputSize; i++) {
                biasO[i] += learningRate * outputDelta[i];
                for (int j = 0; j < hiddenSize; j++)
                    weightsHO[i][j] += learningRate * outputDelta[i] * hidden[j];
            }
            for (int i = 0; i < hiddenSize; i++) {
                biasH[i] += learningRate * hiddenDelta[i];
                for (int j = 0; j < inputSize; j++)
                    weightsIH[i][j] += learningRate * hiddenDelta[i] * input[j];
            }
        }
    }

    public static void main(String[] args) {
        System.out.println("=== Neural Network from Scratch ===\n");

        // XOR problem
        double[][] xorInputs = {{0,0},{0,1},{1,0},{1,1}};
        double[][] xorTargets = {{0},{1},{1},{0}};

        NeuralNetwork nn = new NeuralNetwork(2, 4, 1, 0.5);

        System.out.println("Training XOR classifier (10,000 epochs)...");
        for (int epoch = 0; epoch < 10000; epoch++) {
            double loss = 0;
            for (int i = 0; i < xorInputs.length; i++) {
                nn.train(xorInputs[i], xorTargets[i]);
                double pred = nn.forward(xorInputs[i])[0];
                loss += Math.pow(xorTargets[i][0] - pred, 2);
            }
            if ((epoch + 1) % 2000 == 0)
                System.out.printf("  Epoch %5d | Loss: %.6f%n", epoch + 1, loss / 4);
        }

        System.out.println("\nXOR Predictions:");
        System.out.printf("%-12s %-12s %-12s%n", "Input", "Expected", "Predicted");
        System.out.println("-".repeat(36));
        for (int i = 0; i < xorInputs.length; i++) {
            double pred = nn.forward(xorInputs[i])[0];
            System.out.printf("[%.0f, %.0f]    %-12.0f %.4f (%s)%n",
                xorInputs[i][0], xorInputs[i][1],
                xorTargets[i][0], pred,
                pred > 0.5 ? "1" : "0");
        }

        // AND problem
        System.out.println("\nTraining AND classifier (5,000 epochs)...");
        double[][] andInputs = {{0,0},{0,1},{1,0},{1,1}};
        double[][] andTargets = {{0},{0},{0},{1}};
        NeuralNetwork nn2 = new NeuralNetwork(2, 3, 1, 0.5);
        for (int epoch = 0; epoch < 5000; epoch++)
            for (int i = 0; i < andInputs.length; i++)
                nn2.train(andInputs[i], andTargets[i]);

        System.out.println("\nAND Predictions:");
        System.out.printf("%-12s %-12s %-12s%n", "Input", "Expected", "Predicted");
        System.out.println("-".repeat(36));
        for (int i = 0; i < andInputs.length; i++) {
            double pred = nn2.forward(andInputs[i])[0];
            System.out.printf("[%.0f, %.0f]    %-12.0f %.4f (%s)%n",
                andInputs[i][0], andInputs[i][1],
                andTargets[i][0], pred,
                pred > 0.5 ? "1" : "0");
        }
    }
}
