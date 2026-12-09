using System.Globalization;

namespace TokenTrail.ModelMonitor;

public sealed record DecisionCandidateRow(int Index, string AnswerToken, int? TokenId,
    double? Logit, double? RawProbability, double? Probability, bool Selected);

public sealed class DecisionQuestionCapture(int index)
{
    public int Index { get; } = index;
    public TraceRecord? Start { get; private set; }
    public TraceRecord? Prefill { get; private set; }
    public TraceRecord? Stop { get; private set; }
    public PromptCapture Definition { get; } = new("question definition");
    public PromptCapture Prompt { get; } = new("rendered question prompt");
    public KvCacheTrace Cache { get; } = new();
    public SortedDictionary<int, TraceRecord> Candidates { get; } = [];
    public string Display => $"{Index}: {Start?.Get("Type") ?? "?"} | " +
        (Stop is null ? "incomplete" : !Stop.Flag("Success") ? "failed" :
            $"value={Stop.Get("Value")}, selected={Stop.Get("SelectedIndex")}");
    public IEnumerable<DecisionCandidateRow> Rows => Candidates.Select(pair => new DecisionCandidateRow(
        pair.Key, ((char)('A' + pair.Key)).ToString(), pair.Value.Integer("TokenId"),
        pair.Value.Number("Logit"), pair.Value.Number("RawProbability"),
        pair.Value.Number("Probability"), pair.Value.Flag("Selected")));
    public string Details => string.Join("\n\n", new[]
    {
        "Experimental constrained LM scoring; not a trained decision head or calibrated confidence. " +
        "No sampler, seed, random draw, generated explanation or autoregressive decoding. " +
        "Predicate value = p(true); choice value = selected probability; score value = expected level index.",
        $"Question {Index.ToString(CultureInfo.InvariantCulture)}\n" +
            $"Type: {Start?.Get("Type") ?? "(not captured)"}\n" +
            $"Options: {Start?.Get("Options") ?? "?"}; candidates captured: {Candidates.Count}\n" +
            $"Prompt tokens: {Start?.Get("PromptTokens") ?? "?"}\n" +
            $"Reused: {Prefill?.Get("ReusedTokens") ?? "?"}; computed: {Prefill?.Get("ComputedTokens") ?? "?"}\n" +
            $"Prefill ms: {Prefill?.Get("ElapsedMs") ?? "?"}\n" +
            $"Scoring ms: {Stop?.Get("ScoringElapsedMs") ?? "?"}\n" +
            $"Total ms: {Stop?.Get("ElapsedMs") ?? "?"}\n" +
            $"Success: {Stop?.Get("Success") ?? "?"}; error: {Stop?.Get("Error") ?? ""}\n" +
            $"Selected index: {Stop?.Get("SelectedIndex") ?? "?"}\n" +
            $"Value: {(Stop?.Flag("ValueAvailable") == true ? Stop.Get("Value") : "(unavailable)")}\n" +
            $"Allowed probability mass: {Stop?.Get("AllowedProbabilityMass") ?? "?"}\n" +
            $"Entropy (nats): {Stop?.Get("EntropyNats") ?? "?"}",
        $"Question definition\n{Definition.Status}\n{Definition.DisplayText}",
        $"Rendered question prompt\n{Prompt.Status}\n{Prompt.DisplayText}"
    });

    public void Add(TraceRecord record)
    {
        switch (record.Name)
        {
            case "DecisionQuestionStart": Start = record; break;
            case "DecisionPrefillStop": Prefill = record; break;
            case "DecisionQuestionStop": Stop = record; break;
            case "DecisionCandidate":
                if (record.Integer("OptionIndex") is int option && option is >= 0 and < 26)
                    Candidates[option] = record;
                break;
            case "DecisionTextChunk":
                if (record.Get("Kind") == "definition") Definition.Add(record);
                else if (record.Get("Kind") == "prompt") Prompt.Add(record);
                break;
        }
        if (record.Name.StartsWith("KvCache", StringComparison.Ordinal)) Cache.Add(record);
    }
}

public sealed class DecisionCapture
{
    public bool Seen { get; private set; }
    public TraceRecord? Start { get; private set; }
    public TraceRecord? Stop { get; private set; }
    public PromptCapture Input { get; } = new("decision input");
    public SortedDictionary<int, DecisionQuestionCapture> Questions { get; } = [];

    public void Add(TraceRecord record)
    {
        Seen = true;
        if (record.Name == "DecisionStart") Start = record;
        else if (record.Name == "DecisionStop") Stop = record;
        else if (record.Name == "DecisionTextChunk" && record.Integer("QuestionIndex") == -1 &&
                 record.Get("Kind") == "input") Input.Add(record);
        else if ((record.Integer("DecisionQuestionIndex") ?? record.Integer("QuestionIndex")) is int index &&
                 index is >= 0 and < 16)
        {
            if (!Questions.TryGetValue(index, out var question)) Questions[index] = question = new(index);
            question.Add(record);
        }
    }
}
