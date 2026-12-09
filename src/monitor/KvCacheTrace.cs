using System.IO;
using System.Text;

namespace TokenTrail.ModelMonitor;

public sealed record CachedTextRange(string Text, string Status);

public sealed class KvCacheTrace
{
    private sealed record Token(int Id, bool Prompt, int Captured, PromptCapture Bytes);
    private readonly Dictionary<int, Token> tokens = [];
    private readonly Dictionary<int, (int Id, bool Prompt)> entries = [];
    private readonly HashSet<int> inconsistent = [];
    private int reservedBytes;
    public int Revision { get; private set; }
    public TraceRecord? PrefixReuse { get; private set; }

    public void Add(TraceRecord record)
    {
        if (record.Name == "KvCachePrefixReuse")
        {
            PrefixReuse = record;
            Revision++;
            return;
        }
        if (record.Integer("Position") is not int position || position < 0 || position >= 40960 ||
            record.Integer("TokenId") is not int id || id < 0 || id >= 151936) return;
        if (record.Name == "KvCacheEntryAdded")
        {
            if (record.Get("Origin") is not ("prompt" or "generated")) return;
            var entry = (id, record.Get("Origin") == "prompt");
            if (entries.TryGetValue(position, out var previous) && previous != entry ||
                tokens.TryGetValue(position, out var text) && (text.Id, text.Prompt) != entry)
                inconsistent.Add(position);
            entries[position] = entry;
            Revision++;
            return;
        }
        if (record.Name is not ("KvCachePromptTokenText" or "KvCacheGeneratedTokenText")) return;
        bool prompt = record.Name == "KvCachePromptTokenText";
        Revision++;
        if (record.Get("Representation") != "tokenizer_bytes_nfc" ||
            record.Integer("CapturedBytes") is not int captured || captured < 0 || captured > 262144)
        {
            inconsistent.Add(position);
            return;
        }
        if (!tokens.TryGetValue(position, out var token))
        {
            if (captured > 262144 - reservedBytes)
            {
                inconsistent.Add(position);
                return;
            }
            reservedBytes += captured;
            tokens[position] = token = new(id, prompt, captured, new("cached token"));
        }
        if (token.Id != id || token.Prompt != prompt || token.Captured != captured ||
            entries.TryGetValue(position, out var expected) && expected != (id, prompt))
        {
            inconsistent.Add(position);
            return;
        }
        token.Bytes.Add(record);
        if (token.Bytes.Malformed) inconsistent.Add(position);
    }

    public CachedTextRange Text(int first, int count, bool prompt)
    {
        if (first < 0 || count < 0 || first > 40960 - count)
            return new("", "Invalid token range; no text reconstructed.");
        if (count == 0) return new("", "None.");
        using var buffer = new MemoryStream();
        int complete = 0;
        for (int position = first; position < first + count; position++)
        {
            if (!tokens.TryGetValue(position, out var token) || token.Prompt != prompt ||
                inconsistent.Contains(position)) break;
            token.Bytes.CopyPrefixTo(buffer);
            if (!token.Bytes.Complete || token.Bytes.Truncated) break;
            complete++;
        }
        string text = Encoding.UTF8.GetString(buffer.GetBuffer(), 0, (int)buffer.Length).Replace("\0", "\\0");
        return new(text, complete == count ? $"Complete token-byte coverage for positions [{first}, {first + count})."
            : $"Incomplete text: {complete}/{count} full tokens; only the contiguous captured prefix is shown. " +
              $"First missing, truncated or inconsistent position: {first + complete}. " +
              (prompt ? "Enable Rendered prompt / input (0x20)." : "Enable Token bytes (0x10).") +
              " Include diagnostics (0x4); capture loss, retention or the 262,144-byte mapping limit may omit text.");
    }

    public IReadOnlyList<DetailSection> Describe(TraceRecord record)
    {
        List<DetailSection> sections =
        [
            new("KV cache interpretation",
            [
                new("Scope", "Token positions across all layers. Identical resident token prefixes can be reused between requests."),
                new("Observation", "Prefix matching or successful append completion, not the timestamp of individual GPU reads/writes."),
                new("Attention", "Ranges are the causal KV context, not attention weights or token importance."),
                new("Text representation", "Tokenizer bytes: prompt/input normalization is NFC, so raw prompt character offsets can differ. " +
                    "NUL is escaped as \\0. UTF-8 previews may end inside a character; exact bytes are in the token-text events.")
            ])
        ];
        if (record.Name == "KvCachePrefixReuse")
        {
            int? prompt = record.Integer("PromptTokens");
            int? reused = record.Integer("ReusedTokens");
            int? previous = record.Integer("PreviousCacheTokens");
            if (prompt is null || prompt < 1 || prompt > 40960 || reused is null || reused < 0 || reused > prompt ||
                previous is null || previous < reused || previous > 40960 ||
                record.Integer("ComputedTokens") != prompt - reused ||
                record.Integer("DiscardedTokens") != previous - reused ||
                record.Integer("FirstPosition") != 0)
            {
                sections.Add(new("Prefix cache", [new("Status", "Invalid prefix-cache ranges; no text reconstructed.")]));
                return sections;
            }
            sections.Add(new("Cross-request prefix cache",
            [
                new("Match", record.Get("Match")),
                new("Reused prompt/input range", $"[0, {reused}) from resident history; {reused}/{prompt} tokens reused."),
                new("New prefill range", $"[{reused}, {prompt}); {prompt - reused} tokens require backbone computation."),
                new("Discarded previous tail", $"[{reused}, {previous}); invalidated logically, not read as context."),
                new("Output source", reused == prompt
                    ? "Retained final normalized hidden state; no prompt backbone execution. Generation still applies the vocabulary projection."
                    : "Compute the missing suffix against the retained K/V prefix."),
                new("Retention", "One resident sequence, not a multi-entry prompt cache. Matching is by token IDs, independent of sampler seed.")
            ]));
            AddText(sections, "Prompt / input text reused across requests", 0, reused.Value, true);
        }
        else if (record.Name == "KvCacheEntryAdded" && record.Integer("Position") is int position &&
            record.Get("Origin") is "prompt" or "generated")
        {
            AddText(sections, "Added cache entry", position, 1, record.Get("Origin") == "prompt");
        }
        else if (record.Name == "KvCacheUsed")
        {
            int? query = record.Integer("QueryPosition");
            int? total = record.Integer("TokenCount");
            int? prompt = record.Integer("PromptTokenCount");
            int? reused = record.Integer("ReusedPrefixTokens");
            int? reusedPrompt = record.Integer("ReusedPromptTokens");
            int crossRequest = record.Integer("CrossRequestReusedTokens") ?? 0;
            if (query is null || query < 0 || query >= 40960 || total != query + 1 ||
                record.Integer("FirstPosition") != 0 || prompt is null || prompt < 0 || prompt > total ||
                reused is null || reused < 0 || reused > query || reusedPrompt != Math.Min(reused.Value, prompt.Value) ||
                record.Integer("GeneratedTokenCount") != total - prompt ||
                crossRequest < 0 || crossRequest > reusedPrompt)
            {
                sections.Add(new("Cache context", [new("Status", "Invalid cache-use ranges; no text reconstructed.")]));
                return sections;
            }
            sections.Add(new("Cache reuse",
            [
                new("Query position", $"{query}"),
                new("Causal KV range", $"[0, {total}) including the current query token's K/V."),
                new("Prior-append range reused", $"[0, {reused}); {reusedPrompt} prompt/input tokens reused."),
                new("Cross-request prefix", $"[0, {crossRequest}); {crossRequest} tokens retained from earlier requests."),
                new("Prompt/input token range", $"[0, {prompt})"),
                new("Generated token range", $"[{prompt}, {total})"),
                new("Prefill versus reuse", reused == 0
                    ? "No earlier append was reused; causal context was computed in this append."
                    : "The prior prefix was reused; only the newly appended token/span was computed.")
            ]));
            AddText(sections, "Prompt / input text read", 0, prompt.Value, true);
            if (reusedPrompt > 0 && reusedPrompt < prompt)
                AddText(sections, "Prompt text reused from prior append", 0, reusedPrompt.Value, true);
            AddText(sections, "Generated context read", prompt.Value, total!.Value - prompt.Value, false);
        }
        return sections;
    }

    private void AddText(List<DetailSection> sections, string title, int first, int count, bool prompt)
    {
        var range = Text(first, count, prompt);
        sections.Add(new(title,
        [
            new("Token positions", $"[{first}, {(long)first + count})"),
            new("Capture", range.Status),
            new("Text (tokenized UTF-8)", range.Text.Length > 0 ? range.Text : "(empty or not captured)")
        ]));
    }
}
