package com.aiprojects;

import com.google.gson.*;
import okhttp3.*;

import java.io.IOException;
import java.util.*;

/**
 * Project 5: AI Chatbot using Claude API
 * A conversational chatbot powered by Claude claude-haiku-4-5-20251001 with multi-turn memory.
 */
public class AIChatbot {

    private static final String API_URL = "https://api.anthropic.com/v1/messages";
    private static final String MODEL = "claude-haiku-4-5-20251001";
    private static final MediaType JSON = MediaType.get("application/json; charset=utf-8");

    private final OkHttpClient client = new OkHttpClient();
    private final Gson gson = new Gson();
    private final List<Map<String, String>> conversationHistory = new ArrayList<>();
    private final String systemPrompt;
    private final String apiKey;

    public AIChatbot(String apiKey, String systemPrompt) {
        this.apiKey = apiKey;
        this.systemPrompt = systemPrompt;
    }

    public String chat(String userMessage) throws IOException {
        conversationHistory.add(Map.of("role", "user", "content", userMessage));

        JsonObject requestBody = new JsonObject();
        requestBody.addProperty("model", MODEL);
        requestBody.addProperty("max_tokens", 1024);
        requestBody.addProperty("system", systemPrompt);

        JsonArray messages = new JsonArray();
        for (Map<String, String> msg : conversationHistory) {
            JsonObject m = new JsonObject();
            m.addProperty("role", msg.get("role"));
            m.addProperty("content", msg.get("content"));
            messages.add(m);
        }
        requestBody.add("messages", messages);

        Request request = new Request.Builder()
                .url(API_URL)
                .post(RequestBody.create(gson.toJson(requestBody), JSON))
                .addHeader("x-api-key", apiKey)
                .addHeader("anthropic-version", "2023-06-01")
                .addHeader("content-type", "application/json")
                .build();

        try (Response response = client.newCall(request).execute()) {
            if (!response.isSuccessful()) {
                throw new IOException("API error " + response.code() + ": " + response.body().string());
            }
            JsonObject resp = gson.fromJson(response.body().string(), JsonObject.class);
            String assistantMessage = resp.getAsJsonArray("content")
                    .get(0).getAsJsonObject()
                    .get("text").getAsString();

            conversationHistory.add(Map.of("role", "assistant", "content", assistantMessage));
            return assistantMessage;
        }
    }

    public void resetConversation() {
        conversationHistory.clear();
    }

    public int getMessageCount() {
        return conversationHistory.size();
    }

    public static void main(String[] args) {
        String apiKey = System.getenv("ANTHROPIC_API_KEY");
        if (apiKey == null || apiKey.isEmpty()) {
            System.out.println("=== AI Chatbot (Claude-powered) ===");
            System.out.println("\nDemo Mode: ANTHROPIC_API_KEY not set.");
            System.out.println("Set the environment variable to enable live API calls.\n");
            System.out.println("Features:");
            System.out.println("  - Multi-turn conversation with memory");
            System.out.println("  - Customizable system prompt / persona");
            System.out.println("  - Powered by Claude claude-haiku-4-5-20251001");
            System.out.println("  - Conversation history management");
            System.out.println("\nUsage:");
            System.out.println("  export ANTHROPIC_API_KEY=your_key_here");
            System.out.println("  java -jar target/ai-chatbot-1.0.0.jar");
            demoWithoutApi();
            return;
        }

        String persona = "You are a helpful Java programming assistant. You help developers " +
                "write better Java code, explain concepts, and debug issues. " +
                "Keep responses concise and include code examples when relevant.";

        AIChatbot chatbot = new AIChatbot(apiKey, persona);
        Scanner scanner = new Scanner(System.in);

        System.out.println("=== AI Chatbot (Claude claude-haiku-4-5-20251001) ===");
        System.out.println("Java Programming Assistant");
        System.out.println("Commands: 'quit' to exit, 'reset' to clear history");
        System.out.println("=".repeat(45) + "\n");

        while (true) {
            System.out.print("You: ");
            String input = scanner.nextLine().trim();

            if (input.equalsIgnoreCase("quit") || input.equalsIgnoreCase("exit")) {
                System.out.println("Goodbye! Conversation had " + chatbot.getMessageCount() / 2 + " exchanges.");
                break;
            }
            if (input.equalsIgnoreCase("reset")) {
                chatbot.resetConversation();
                System.out.println("[Conversation reset]\n");
                continue;
            }
            if (input.isEmpty()) continue;

            try {
                System.out.println("\nAssistant: " + chatbot.chat(input) + "\n");
            } catch (IOException e) {
                System.out.println("Error: " + e.getMessage() + "\n");
            }
        }
    }

    private static void demoWithoutApi() {
        System.out.println("\nSimulated conversation demo:");
        System.out.println("-".repeat(45));

        Map<String, String> responses = new LinkedHashMap<>();
        responses.put("What is Java?", "Java is a high-level, object-oriented programming language...");
        responses.put("What is a neural network?", "A neural network is a computational model inspired by the brain...");
        responses.put("How does K-Means work?", "K-Means groups data into K clusters by minimizing inertia...");

        for (Map.Entry<String, String> entry : responses.entrySet()) {
            System.out.println("User: " + entry.getKey());
            System.out.println("Bot:  " + entry.getValue());
            System.out.println();
        }
    }
}
