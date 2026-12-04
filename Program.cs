using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.AI;
using OpenAI;
using System.ClientModel;
using System.Numerics.Tensors;

// Get credentials
IConfiguration config = new ConfigurationBuilder()
.AddUserSecrets<Program>()
.Build();

var credential = new ApiKeyCredential(config["OpenAi:ApiKey"] ?? throw new InvalidOperationException("Api Key not available in user secrets."));

var options = new OpenAIClientOptions();

#region Function Calling
/*
// Create an IChatClient
IChatClient client = new ChatClientBuilder(new OpenAIClient(credential, options).GetChatClient("gpt-5.4-mini").AsIChatClient())
.UseFunctionInvocation()
.Build();

var chatOptions = new ChatOptions
{
    Tools = [AIFunctionFactory.Create((string location, string unit) => {
        var temperature = Random.Shared.Next(5, 20);
        var condition = Random.Shared.Next(0, 1) == 0 ? "Sunny" : "Rainy";
        return $"The weather at {location} is {temperature} degree {unit} an d{condition}.";
    },
    "get_current_weather",
    "Get the current weather in a given location"
    )]
};

List<ChatMessage> chatHistory = [
    new ChatMessage(ChatRole.System, """
    You are a hiking enthusiast who helps people discover fun hikes in their area.
    You are upbeat and friendly.
    """)
];

chatHistory.Add(new(ChatRole.User, """
I live in LA and I'm looking for a moderate intensity hike.
What's the current weather like?
"""));

Console.WriteLine($"{chatHistory.Last().Role} >>> {chatHistory.Last()}");

ChatResponse response = await client.GetResponseAsync(chatHistory, chatOptions);

chatHistory.Add(new(ChatRole.Assistant, response.Text));

Console.WriteLine($"{chatHistory.Last().Role} >>> {chatHistory.Last()}");
*/
#endregion

#region Embeddings
// create a chat client
IChatClient client = new OpenAIClient(credential, options)
    .GetChatClient("gpt-5.4-mini")
    .AsIChatClient();

// create an embedding generator (text-embedding-3-small is an example)
IEmbeddingGenerator<string, Embedding<float>> embeddingGenerator = 
    new OpenAIClient(credential, options)
    .GetEmbeddingClient("text-embedding-3-small")
    .AsIEmbeddingGenerator();

// Generate a single enbedding
var embedding = await embeddingGenerator.GenerateVectorAsync("Hello, world!");
Console.WriteLine($"Embedding dimensions: {embedding.Span.Length}");
foreach (var value in embedding.Span)
{
    Console.Write("{0:0.00}, ", value);
}

var catVector = await embeddingGenerator.GenerateVectorAsync("Cat");
var dogVector = await embeddingGenerator.GenerateVectorAsync("Dog");
var kittenVector = await embeddingGenerator.GenerateVectorAsync("Kitten");

Console.WriteLine($"cat-dog similarity: {TensorPrimitives.CosineSimilarity(catVector.Span, dogVector.Span):F2}");
Console.WriteLine($"cat-kitten similarity: {TensorPrimitives.CosineSimilarity(catVector.Span, kittenVector.Span):F2}");
Console.WriteLine($"dog-kitten similarity: {TensorPrimitives.CosineSimilarity(dogVector.Span, kittenVector.Span):F2}");
#endregion
