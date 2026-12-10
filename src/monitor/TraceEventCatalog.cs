namespace TokenTrail.ModelMonitor;

public static class TraceEventCatalog
{
    public static IReadOnlyDictionary<string, string[]> Groups { get; } = new Dictionary<string, string[]>
    {
        ["HTTP"] = ["HttpRequestStart", "HttpRequestStop"],
        ["Model loading"] =
        [
            "ModelLoadStart", "ModelLoadStop", "TensorReadStart", "TensorReadStop",
            "TensorGpuAllocated", "TensorGpuAllocationFailed", "TensorCopyStart", "TensorCopyStop"
        ],
        ["Generation"] =
        [
            "GenerationStart", "GenerationStop", "PrefillStart", "PrefillStop", "DecodeStart", "DecodeStop",
            "SamplingStart", "SamplingStop", "TokenCandidate", "TokenText", "PromptChunk"
        ],
        ["KV cache"] =
        [
            "KvCachePrefixReuse", "KvCacheEntryAdded", "KvCacheUsed",
            "KvCachePromptTokenText", "KvCacheGeneratedTokenText"
        ],
        ["Thinking"] = ["ThinkingStart", "ThinkingToken", "ThinkingBudgetReached", "ThinkingStop"],
        ["Text heads"] =
        [
            "TextHeadStart", "TextHeadPrefillStart", "TextHeadPrefillStop", "TextHeadApplyStart",
            "TextHeadApplyStop", "TextHeadOutputChunk", "TextHeadInputChunk", "TextHeadStop"
        ],
        ["Decisions"] =
        [
            "DecisionStart", "DecisionQuestionStart", "DecisionPrefillStop", "DecisionCandidate",
            "DecisionQuestionStop", "DecisionTextChunk", "DecisionStop"
        ],
        ["Windows File I/O"] = ["FileOpen", "FileRead"]
    };
}
