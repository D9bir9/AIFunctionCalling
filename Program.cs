using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.AI;
using OpenAI;
using System.ClientModel;

// Get Credentials
IConfiguration config = new ConfigurationBuilder()
.AddUserSecrets<Program>()
.Build();

var credential = new ApiKeyCredential(config["OpenAi:ApiKey"] ?? throw new InvalidOperationException("Api Key not available in user secrets."));

var options = new OpenAIClientOptions();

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
