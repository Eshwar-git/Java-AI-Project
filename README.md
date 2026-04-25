# Java AI Projects

10 Java AI/ML projects implemented from scratch — covering classical machine learning algorithms, search AI, and Claude API integration.

## Projects

| # | Project | Algorithm | Description |
|---|---------|-----------|-------------|
| 01 | [Sentiment Analyzer](01-sentiment-analyzer/) | Naive Bayes | Classifies text as POSITIVE / NEGATIVE / NEUTRAL |
| 02 | [Neural Network](02-neural-network/) | Backpropagation | Feedforward NN trained to solve XOR and AND |
| 03 | [Decision Tree](03-decision-tree/) | ID3 (Information Gain) | Builds and traverses a decision tree for classification |
| 04 | [K-Means Clustering](04-kmeans-clustering/) | K-Means | Groups data points into K clusters; includes elbow method |
| 05 | [AI Chatbot](05-ai-chatbot/) | Claude API (Haiku) | Multi-turn chatbot powered by the Anthropic Claude API |
| 06 | [Recommendation System](06-recommendation-system/) | Collaborative Filtering | User-based recommendations via cosine + Pearson similarity |
| 07 | [Linear Regression](07-linear-regression/) | Gradient Descent | Linear and polynomial regression for prediction |
| 08 | [Genetic Algorithm](08-genetic-algorithm/) | Evolutionary Computation | Solves the Travelling Salesman Problem via evolution |
| 09 | [A* Pathfinder](09-astar-pathfinder/) | A* Search | Finds shortest paths through mazes using heuristic search |
| 10 | [Spam Detector](10-spam-detector/) | Multinomial Naive Bayes | Classifies emails as spam or ham with confidence scores |

## Requirements

- Java 17+
- Maven 3.6+
- `ANTHROPIC_API_KEY` environment variable (Project 05 only)

## Quick Start

Each project is a self-contained Maven module. To build and run any project:

```bash
cd 01-sentiment-analyzer
mvn package -q
java -jar target/sentiment-analyzer-1.0.0.jar
```

## Sample Outputs

**Sentiment Analyzer**
```
Text                                               Sentiment
-----------------------------------------------------------------
This is absolutely wonderful, I love it!           POSITIVE
Terrible quality, very disappointed.               NEGATIVE
It arrived yesterday and works fine.               NEUTRAL
```

**Neural Network (XOR)**
```
[0, 0]  Expected: 0  Predicted: 0.017 (0)
[0, 1]  Expected: 1  Predicted: 0.984 (1)
[1, 0]  Expected: 1  Predicted: 0.984 (1)
[1, 1]  Expected: 0  Predicted: 0.017 (0)
```

**Decision Tree**
```
Outlook = Sunny
  Humidity = High   => No
  Humidity = Normal => Yes
Outlook = Overcast  => Yes
Outlook = Rain
  Wind = Weak       => Yes
  Wind = Strong     => No
```

**A* Pathfinder**
```
S . # . . . .
. # # . # # .
. # . . . # .
. . . # . . .
# # . # . # #
. . . . . . #
. # # # # . G
Path: 13 steps
```

**Spam Detector**
```
[SPAM] 94.9%  "Win a brand new car! Limited time offer! Click now!"
[HAM]   3.1%  "The budget spreadsheet is attached. Please review..."
[SPAM] 99.7%  "EARN MONEY FAST! Work from home! $$$! Click here NOW!"
```

## Project Structure

```
Java-AI-Project/
├── 01-sentiment-analyzer/
│   ├── pom.xml
│   └── src/main/java/com/aiprojects/SentimentAnalyzer.java
├── 02-neural-network/
│   ├── pom.xml
│   └── src/main/java/com/aiprojects/NeuralNetworkDemo.java
├── 03-decision-tree/
│   ├── pom.xml
│   └── src/main/java/com/aiprojects/DecisionTreeDemo.java
├── 04-kmeans-clustering/
│   ├── pom.xml
│   └── src/main/java/com/aiprojects/KMeansDemo.java
├── 05-ai-chatbot/
│   ├── pom.xml
│   └── src/main/java/com/aiprojects/AIChatbot.java
├── 06-recommendation-system/
│   ├── pom.xml
│   └── src/main/java/com/aiprojects/RecommendationDemo.java
├── 07-linear-regression/
│   ├── pom.xml
│   └── src/main/java/com/aiprojects/LinearRegressionDemo.java
├── 08-genetic-algorithm/
│   ├── pom.xml
│   └── src/main/java/com/aiprojects/GeneticAlgorithmDemo.java
├── 09-astar-pathfinder/
│   ├── pom.xml
│   └── src/main/java/com/aiprojects/AStarDemo.java
└── 10-spam-detector/
    ├── pom.xml
    └── src/main/java/com/aiprojects/SpamDetectorDemo.java
```
