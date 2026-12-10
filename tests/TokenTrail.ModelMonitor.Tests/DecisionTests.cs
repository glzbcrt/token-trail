using System.Text;

namespace TokenTrail.ModelMonitor.Tests;

public class DecisionTests
{
    private static TraceRecord Record(string name, params (string Key, string Value)[] fields) =>
        new(DateTime.UtcNow, 0, 1, 1, Guid.NewGuid(), Guid.Empty, name,
            fields.ToDictionary(pair => pair.Key, pair => pair.Value));

    private static TraceRecord Chunk(int index, string kind, string text) => Record("DecisionTextChunk",
        ("QuestionIndex", $"{index}"), ("Kind", kind), ("OriginalBytes", $"{Encoding.UTF8.GetByteCount(text)}"),
        ("CapturedBytes", $"{Encoding.UTF8.GetByteCount(text)}"), ("Offset", "0"),
        ("Bytes", Convert.ToHexString(Encoding.UTF8.GetBytes(text))), ("Truncated", "False"));

    [Fact]
    public void ReconstructsOutOfOrderMaterialsAndKeepsQuestionsSeparate()
    {
        var capture = new DecisionCapture();
        capture.Add(Chunk(1, "definition", "{\"name\":\"second\"}"));
        capture.Add(Chunk(0, "definition", "{\"name\":\"first\"}"));
        capture.Add(Chunk(0, "prompt", "first\0prompt"));
        capture.Add(Chunk(-1, "input", "evidence \u00e9"));
        capture.Add(Record("DecisionCandidate", ("QuestionIndex", "1"), ("OptionIndex", "1"),
            ("TokenId", "33"), ("Logit", "2"), ("Probability", "0.8"), ("RawProbability", "0.01"),
            ("Selected", "True")));
        capture.Add(Record("DecisionQuestionStart", ("QuestionIndex", "1"), ("Type", "choice"), ("Options", "2")));
        Assert.Equal("evidence \u00e9", capture.Input.Text);
        Assert.Equal("first\\0prompt", capture.Questions[0].Prompt.DisplayText);
        Assert.Contains("second", capture.Questions[1].Definition.Text);
        var row = Assert.Single(capture.Questions[1].Rows);
        Assert.Equal("B", row.AnswerToken);
        Assert.Equal(0.8, row.Probability);
        Assert.True(row.Selected);
        Assert.Empty(capture.Questions[0].Candidates);
        Assert.StartsWith("Question object\n{\"name\":\"second\"}", capture.Questions[1].Details);
        Assert.Contains("No rendered question prompt captured.", capture.Questions[1].Details);
    }

    [Fact]
    public void QuestionDetailsOnlyShowTheQuestionObjectAndRenderedPrompt()
    {
        var question = new DecisionQuestionCapture(0);
        const string definition = "{\"type\":\"predicate\",\"name\":\"replacement_offered\"}";
        const string prompt = "<|im_start|>user\nWas a replacement offered?<|im_end|>\n<|im_start|>assistant\n";
        question.Add(Chunk(0, "definition", definition));
        question.Add(Chunk(0, "prompt", prompt));
        question.Add(Record("DecisionQuestionStart", ("Type", "predicate"), ("PromptTokens", "104")));
        question.Add(Record("DecisionQuestionStop", ("Success", "True"), ("Value", "0.75")));
        Assert.Equal($"Question object\n{definition}\n\nRendered prompt sent to the model\n{prompt}", question.Details);
    }

    [Fact]
    public void RejectsUnboundedIndicesAndDoesNotTreatUnknownTextAsInput()
    {
        var capture = new DecisionCapture();
        foreach (int index in new[] { -2, -1, 16, int.MaxValue })
            capture.Add(Record("DecisionQuestionStart", ("QuestionIndex", $"{index}")));
        capture.Add(Chunk(-1, "unknown", "not evidence"));
        capture.Add(Chunk(0, "unknown", "not a prompt"));
        capture.Add(Record("DecisionCandidate", ("QuestionIndex", "0"), ("OptionIndex", "26")));
        capture.Add(Record("DecisionCandidate", ("QuestionIndex", "0"), ("OptionIndex", "-1")));
        Assert.False(capture.Input.Available);
        var question = Assert.Single(capture.Questions).Value;
        Assert.False(question.Prompt.Available);
        Assert.False(question.Definition.Available);
        Assert.Empty(question.Candidates);
    }

    [Fact]
    public void ConflictingQuestionChunksAreExplicitlyMalformedAndRejectedPathsHaveNoTokens()
    {
        var capture = new DecisionCapture();
        capture.Add(Chunk(0, "definition", "first"));
        capture.Add(Chunk(0, "definition", "other"));
        Assert.True(capture.Questions[0].Definition.Malformed);
        Assert.False(capture.Questions[0].Definition.Complete);
        Assert.Contains("Inconsistent question definition data", capture.Questions[0].Details);
        var request = new RequestTrace(Guid.NewGuid(), 1, DateTime.UtcNow)
        {
            HttpStart = Record("HttpRequestStart", ("Path", "/v1/decisions"))
        };
        Assert.True(request.IsDecision);
        Assert.False(request.IsHead);
        Assert.Null(request.FirstTokenMs);
        Assert.Null(request.OutputTokens);
        Assert.Empty(request.Tokens);
        Assert.Contains("not a trained decision head", request.Warning);
    }
}
