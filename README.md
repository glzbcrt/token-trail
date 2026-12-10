<p align="center">
  <img src="assets/logo.png" alt="TokenTrail logo" width="640">
</p>

Token Trail is a learning tool for understanding how language models work. Its inference server is implemented in C with CUDA, using NVTX and ETW to make inference observable. The accompanying Model Monitor lets you watch requests and explore the inference process in real time.

## Architecture

![Token Trail components, task endpoints, GPU execution, and ETW / NVTX telemetry flow](assets/architecture.svg)

## Task Heads

A **task head** turns the transformer's internal representation into the output
needed for a particular task. The shared transformer produces a contextual
**hidden state** for each token: a vector describing that token in the context
of the preceding tokens. A head reads those vectors and produces, for example,
next-token scores, a text embedding, or a single numerical score.

The shared transformer is often called the **backbone**. Different heads can
reuse the same backbone without loading another copy of its weights. A head
may contain learned parameters, but it can also be a simple transformation
such as selecting and normalizing a hidden state. Exposing an endpoint does
**not** mean its head has been trained for that task. Task heads are also
different from **attention heads**, which operate inside the transformer.

Token Trail provides the following output paths:

### Language-model head: generation and inspection

The trained **language-model (LM) head** projects a token's final
RMS-normalized, 1,024-dimensional hidden state into **151,936 logits**, one
score per vocabulary token. It shares its weight matrix with the model's input
token embeddings; this is called a **tied vocabulary projection**.

The projection runs on the GPU. For generation, the CPU applies the sampling
policy to choose the next token, then the server repeats the process
autoregressively. A logit is a score, not a probability; normalization and
sampling are separate from the head itself.

| Endpoint | Use of the LM head |
| --- | --- |
| `POST /v1/chat/completions` | Generates an assistant response, with optional reasoning. |
| `POST /v1/chat/logits` | Inspects prompt and generated-token logits, including top-20 candidates and probabilities. |
| `POST /v1/chat/kv-cache` | Generates a response and exports selected attention key/value cache data. The KV cache belongs to the backbone, not to a separate task head. |

### Embedding head: a vector representing the input

`POST /v1/embeddings` selects the **last input token's final RMS-normalized
hidden state** and L2-normalizes it into a **1,024-value unit-length vector**.
That state is contextual: it incorporates the preceding input, rather than
being just the token's initial embedding lookup.

This path skips the vocabulary projection and generates no tokens. The
transformer runs on the GPU; the final vector normalization runs on the CPU.
There is **no separately trained embedding or retrieval head**, so this is an
experimental representation for inspection, not a guarantee of useful
semantic-search similarity.

### Scalar head: an untrained scoring demonstration

`POST /v1/score` applies a linear projection to the last input token's final
RMS-normalized hidden state: `score = dot(weights, hidden_state) + bias`.
It returns **one number**, rather than a vocabulary distribution or embedding.

The projection runs on the CPU, using deterministic, **untrained** weights
initialized with seed **42** and a zero bias. The result is unbounded and is
**not a probability, calibrated quality judgment, or trained reward-model
score**. This head demonstrates how a scalar output can be attached to a
shared transformer.

### Decisions: constrained scoring with the existing LM head

`POST /v1/decisions` supports **predicate**, **choice**, and **rubric score**
questions. It is a task interface built on the **existing LM head**, not an
additional trained classification head. For each question, the server renders
the evidence and options into a prompt, obtains next-token logits, and
normalizes only the allowed single-token option labels.

Predicates return the probability of **true**; choices return the most likely
submitted value; rubric scores return the probability-weighted level index.
Every result also includes `selected_answer`: a boolean, choice value, or
rubric label identifying the most likely option. Internal labels such as `A`
and `B` are exposed as `internal_answer_token` for diagnostics, not as the
user-facing answer.

This path performs no random sampling or autoregressive answer generation.
Its probabilities are **experimental and uncalibrated**; constrained scoring
does not turn the base language model into a trained decision model.

All these paths share the resident model and prefix/KV cache, and emit ETW
events and NVTX annotations for inspection in Model Monitor and NVIDIA
Nsight Systems. `GET /health` is a server-health endpoint, not a task head.

## Screenshots

### Model Monitor overview

Model Monitor connects request-level behavior to individual inference steps.
The top table shows HTTP requests and server lifecycle activity, including
status, elapsed time, input/output token counts, and time to first token
(TTFT). Selecting a request fills the inspector with its ETW timeline and
captured prompt, while the output panel exposes token-selection details.
The toolbar opens saved ETL traces or starts live capture; **Clear events**
releases completed history without interrupting in-progress work. Footer
counters distinguish retained data, capture losses, and UI queue drops.

![Model Monitor showing requests, ETW events, and token selection](screenshots/token-trail01.jpg)

### Capture options

Capture options control which diagnostic categories are collected before
live capture starts. You can save the session to an ETL file, enable detailed
token/head/KV-cache diagnostics, and capture token bytes or rendered model
inputs. Text capture is sensitive: it can expose prompts and generated content.
System-wide **Windows File I/O** is optional and disabled by default.
Buffering presets trade additional memory for more capacity to absorb event
bursts; larger buffers do not guarantee loss-free capture.

![Capture options for ETL recording, diagnostics, token bytes, rendered prompts, and Windows File I/O](screenshots/token-trail02.jpg)

### Event filtering

The request inspector groups event types by area: HTTP, model loading,
generation, KV cache, thinking, text heads, decisions, and Windows File I/O.
Expand a group to show or hide individual event types, or use **Select all**
and **Clear selection** to change the displayed timeline quickly. The counter
shows visible events versus the selected row's total. Filtering only changes
the view: it does not disable capture, discard retained events, or alter the
prompt and token data available for inspection.

![Grouped event filters in the request inspector](screenshots/token-trail03.jpg)

### Token selection

Select a generated token to inspect its captured raw top-20 vocabulary
candidates, selected-token marker, text, and logits before and after applying
temperature. Additional columns expose raw and filtered sampling probabilities,
CDF values, and probability intervals. The details pane identifies thinking
tokens and reports sampler behavior; the prominent **Random draw (u)** value
shows the actual uniform draw when sampling uses one. Together with the seed
and sampler settings, these diagnostics help explain how a token was chosen.
The raw top-20 list is not the complete filtered sampling distribution.

![Token candidates with logits before and after temperature, thinking details, and the random draw](screenshots/token-trail04.jpg)

### Decisions

The question selector switches between predicate, choice, and rubric-score
questions within a decision request. The details pane shows only the submitted
**question object** and the **rendered prompt sent to the model**, making the
evidence, instructions, and internal answer labels inspectable. The table
below compares each option's label token, token ID, logit, full-vocabulary
probability, and probability normalized over the allowed options, with the
selected answer marked. This path scores allowed next-token labels without
random sampling or generating an explanation; its probabilities are experimental,
not calibrated confidence estimates.

![Decision question object, rendered prompt, and constrained option probabilities](screenshots/token-trail05.jpg)

### Embedding output

The embedding view pairs head configuration and capture status with a
dimension-by-dimension table of the output vector. It identifies the source
hidden state, pooling and normalization choices, model execution type, and
whether all output values were captured. Token Trail uses the final input
token's contextual hidden state and L2-normalizes it into a 1,024-value vector,
without vocabulary projection or token sampling. This is an experimental
representation for inspecting the transformer, not a separately trained
semantic-retrieval embedding model.

![Embedding head configuration and captured output vector values](screenshots/token-trail06.jpg)

## Build and run

Prerequisites:

- Visual Studio 2026 with Desktop development with C++, the v145 toolset,
  and a Windows 10/11 SDK.
- CUDA Toolkit 13.5, including its Visual Studio integration and NVTX headers.
- An NVIDIA CUDA GPU with sufficient memory for the FP32 model and KV cache.
  The default GPU target is compute capability 8.6, with PTX for newer devices.
- For Model Monitor: .NET 10 SDK and Visual Studio's .NET desktop development
  support. Its TraceEvent dependency is restored from NuGet.

Open **`token-trail.sln`**, select **x64 / Release**, and build.
F5 launches the server using `models\Qwen3-0.6B` on port 8080.
All configurations use the same server project and model directory:

| Configuration | CPU code | CUDA GPU debugging (`-G`) |
| --- | --- | --- |
| `Release` | Optimized | Disabled; optimized GPU kernels |
| `Debug` | Unoptimized, with host debugging | Disabled; optimized GPU kernels |
| `DebugCuda` | Unoptimized, with host debugging | Enabled; slower, GPU-debuggable kernels |

All three configurations require CUDA and run inference on the GPU. `Debug`
disables CUDA GPU debugging, not CUDA itself. Binaries and intermediate files
are kept in separate configuration directories under `out`.

Alternatively, in a Visual Studio Developer PowerShell:

```powershell
msbuild .\token-trail.sln /restore /m /p:Configuration=Release /p:Platform=x64
.\out\x64\Release\token-trail.exe --model-dir .\models\Qwen3-0.6B --port 8080
```

**FP32 remains the default.** Add `--bf16` at startup to select mixed BF16
inference for every endpoint:

```powershell
.\out\x64\Release\token-trail.exe --model-dir .\models\Qwen3-0.6B --bf16 --port 8080
```

| Data or computation | Default | With `--bf16` |
| --- | --- | --- |
| Resident weights, activation buffers and KV cache | FP32 | BF16 |
| CUDA dot-product accumulation, normalization and nonlinear arithmetic | FP32 | FP32 |
| Attention scores, softmax and final vocabulary logits | FP32 | FP32 |
| HTTP hidden-state and KV diagnostics | FP32 | Expanded to FP32 |

BF16 mode retains the checkpoint's original two-byte weights rather than
expanding whole host tensors to FP32. Dedicated CUDA template specializations
round activation outputs to BF16; arithmetic and reductions use FP32 registers.
HTTP responses keep their existing formats, including `dtype: "FP32"` for
exported KV values. ETW storage types/byte counts and NVTX upload labels reflect
the selected mode.

At the default 2,048-token capacity, explicit GPU allocations are approximately
**3.13 GiB in FP32 versus 1.69 GiB in BF16**, excluding CUDA/driver overhead.
The attention-score workspace remains FP32, so total memory is not halved.
BF16 requires Ampere-or-newer hardware; the supplied build still targets compute
capability **8.6 or newer**. These educational scalar kernels do not use Tensor
Cores, and lower memory use does not guarantee faster execution. BF16 rounding
can change logits, probabilities and generated tokens, even with the same seed.
There is no automatic precision fallback.

The total prompt-plus-output capacity defaults to **2,048 tokens**. Set it at
startup with `--context-size`, independently of the per-request `max_tokens`:

```powershell
.\out\x64\Release\token-trail.exe --model-dir .\models\Qwen3-0.6B --context-size 4096 --port 8080
```

Accepted values are integers from 1 to the pinned model's 40,960-position limit.
The selected capacity is printed at startup and applies to all inference endpoints.
Request validation and resident GPU buffers use that capacity; exceeding it
returns HTTP 400 without truncating history or reducing output budgets.

Capacity is allocated at startup, so it must fit available GPU memory. KV and
activation storage grow linearly; this educational implementation also reserves
an attention-score buffer of `context_size * 16 * context_size * 4` bytes:
256 MiB at 2,048, 1 GiB at 4,096, and 4 GiB at 8,192, **in addition to** weights,
KV caches and other workspaces. The model's position limit is not a promise that
the corresponding allocation fits your GPU. Allocation failure stops startup;
there is no automatic capacity reduction or CPU fallback.

The server binds only to `127.0.0.1`. Startup displays a simple
**Token Trail - Inference Server** banner, an educational inference server
description, and the available endpoints.
After the weights and GPU decoder are loaded and the listener has started,
the server prints `Model loaded successfully. Ready to accept requests.`
followed by its listening address. Each request logs its UTC completion
timestamp (ISO 8601 with milliseconds), method, path, and elapsed processing time
in milliseconds to standard output, including failed requests. Startup output
is plain text, with no ASCII artwork, color codes, or animation.
Use `--port 0` to request a free port, or
omit `--port` for the default 8080. Ctrl+C shuts down the listener and decoder.
Only one inference request (chat, embedding, scalar, or decisions) uses the decoder at a
time; overlapping work receives 503. Completed response transmission does not
hold the decoder slot.

The native server uses relative paths and vendored source; it does not depend on
another checkout, Git, Python, package downloads, or generated build files.
The `out` directory contains binaries and intermediate files and can be
recreated entirely by MSBuild.

To select another installed CUDA integration version, pass
`/p:CudaBuildVersion=VERSION`. To target a different supported GPU architecture,
pass, for example, `/p:CudaCodeGeneration=compute_89,sm_89`.
Both properties are also editable in `src\inference\inference.vcxproj`.

### GitHub Actions builds and releases

The **Build and release** workflow builds Windows x64 Release binaries on pushes
to `main` and pull requests only when files under `src/` change. Version tags
and manual runs still build regardless of changed paths. It uses Visual Studio
2026, CUDA 13.5, and .NET 10. CPU-only tests and non-interactive Model Monitor
tests run before packaging. The desktop-focus-dependent WPF navigation test
and model/GPU inference tests remain local checks, not release-runner checks.

Every successful run uploads the unpacked package as the `token-trail-win-x64`
workflow artifact, so downloading it produces one ZIP with no nested archive.
Pushing a version tag, for example `v0.1.0`, also creates a GitHub Release
and attaches `token-trail-v0.1.0-win-x64.zip`. Tags containing a hyphen, such as
`v0.1.0-rc.1`, create prereleases. Re-running a tag build replaces its ZIP asset.

The ZIP contains `token-trail.exe`, **one self-contained
`TokenTrail.ModelMonitor.exe`** (no separate .NET installation required),
app-local x64 MSVC runtime DLLs for the native server, documentation, both
telemetry atlases, and redistribution notices. Extract the entire ZIP into one
directory before running either application. The inference server statically
links the CUDA runtime, but still requires a compatible NVIDIA driver and GPU;
the release targets compute capability 8.6 with PTX for newer devices.
Model weights are **not included**: prepare/download the model separately and
pass its directory using `--model-dir`.

## Jupyter notebook examples

The `requests` directory contains four notebooks. Each imports the same
[`http_client.py`](requests/http_client.py) helper; HTTP requests use Python's
standard library, with no `requests` package dependency.

| Notebook | Sample request |
| --- | --- |
| [Generation](requests/generation.ipynb) | Generate an assistant response with `/v1/chat/completions`. |
| [Embedding](requests/embedding.ipynb) | Inspect a normalized text vector from `/v1/embeddings`. |
| [Decision](requests/decision.ipynb) | Ask predicate, choice, and rubric-score questions with `/v1/decisions`. |
| [Score](requests/score.ipynb) | Inspect the untrained scalar-head output from `/v1/score`. |

Start the inference server first:

```powershell
.\out\x64\Release\token-trail.exe --model-dir .\models\Qwen3-0.6B --port 8080
```

Open a notebook in VS Code with Jupyter support or in JupyterLab, select a
Python 3 kernel, and **Run All**. If the selected Python environment has no
notebook kernel, install it in that environment with
`python -m pip install ipykernel`. The examples support a kernel working
directory of either the repository root or `requests`.

The shared client defaults to `http://127.0.0.1:8080`. Set the
`TOKEN_TRAIL_URL` environment variable or pass `base_url=` to `post` to use
another address. `post` returns decoded JSON, uses a 120-second timeout
(overridable with `timeout=`), and raises an exception containing the server's
error body on HTTP failure. All four notebooks keep the full response in
`response` and display a task-specific summary.

Start Model Monitor's live capture before running cells to inspect ETW events,
or capture NVTX and CUDA activity with NVIDIA Nsight Systems. Notebook outputs
are intentionally not saved; embedding, decision, and scalar-head limitations
are explained in the notebooks and in **Task Heads** above.

## Model Monitor

Build and launch Model Monitor, the independent Windows ETW explorer:

```powershell
dotnet run --project .\src\monitor -c Release
```

To publish a standalone Windows executable:

```powershell
dotnet publish .\src\monitor -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -o .\out\ModelMonitor
```

Launch `out\ModelMonitor\TokenTrail.ModelMonitor.exe`.

Use **Open .etl** for recorded traces, or **Start live** to capture the local
`TokenTrail.Engine` provider. Live capture needs Windows tracing permissions
(usually run Model Monitor from an Administrator terminal); opening an accessible
ETL file does not. Start capture before the server to include model loading.
Model Monitor never starts, stops, or sends requests to the inference server.

Model Monitor uses a White appearance throughout the window, cards, tables, prompt
display and token details. It opens maximized, with the
Token Trail logo in the header, larger numbered section headings, and colored
vector icons with transparent backgrounds.
The top-right toolbar contains **Open .etl**, **Start live**, **Stop**,
**Capture options**, and **Help**. Open **Capture options** to toggle saving
to `.etl`, diagnostics, token bytes, rendered prompts/inputs, and Windows File
I/O. Capture categories keep their existing defaults; options cannot change during capture.
**Capture buffering** provides Standard (64 MiB per ETW session / 4,096 queued
events), Larger (128 MiB / 32,768 events, the default), and Large (256 MiB /
65,536 events) presets. The queue uses additional, payload-dependent memory.
Saving an ETL starts a second session with its own ETW buffer pool, so the
default requests 256 MiB of ETW buffers when recording. Windows may adjust the
actual pool allocation.
The workspace opens directly without a separate Inference tab; capture status
and retention/loss counters remain visible in the footer.

Use **Help** in the top-right corner to open the bundled [ETW event atlas](etw.html)
in your default browser without interrupting capture. The single static page
works offline: select a component in the left menu, search events and properties,
and inspect complete payload descriptions and embedded production source excerpts.
The same page is embedded in the standalone Model Monitor executable.

The top panel lists HTTP requests and separate model-loading activities. A
loading row shows the full absolute safetensors filename in **Path**;
select its `ModelLoadStart` event for the **WeightsPath** property. Start capture
before the server; this uses the existing loading keyword and does not require
Windows File I/O collection. Relative paths are expanded and Unicode is preserved.

Select a request for its events/properties in the left-hand request inspector. Select a sampling or
decode event to inspect that output index below; clicking a token selects its
sampling event. The right-hand token selection panel shows the raw top 20, selected-token details
(even outside that top 20), seed, sampling policy, and actual PRNG transitions.
Candidate columns include the sampling CDF and each token's inclusive-start,
exclusive-end probability interval, plus logits before and after temperature
scaling (`raw logit / temperature`). Scaled logits are reconstructed from the
captured generation settings; missing settings, greedy (`temperature = 0`),
and forced selections show an unavailable/not-applied value. Displayed logits
truncate to at most five decimal places without changing the recorded values.
CDF and intervals use filtered sampling probabilities
without renormalizing the displayed top 20; missing earlier ranks leave later
intervals unavailable. The actual uniform random draw appears below the selected
token's details, or reports that no draw was used/captured.
The panel 02 event filter always lists all supported event types in component
submenus, even before capture or when the selected request contains none of
them. Additional event types observed anywhere in the capture appear under
**Other**. Selections persist across requests; **Select all** and **Clear
selection** apply to every group. This filter changes only the displayed timeline,
not capture keywords or retained data.
Raw and sampling probabilities are distinct; forced tokens report that the
sampler was not applied. The top 20 are not the complete distribution.
The selected event's details in panel **02** have **General** and **Event** tabs.
**General** contains the event name/source, timestamps, process/thread IDs and
activity correlation. **Event** is selected by default and contains the event's
payload properties and any reconstructed KV-cache context.

**Save capture to .etl** is off by default; enable it to choose a destination.
Press **Stop** or close Model Monitor to flush and close its uniquely named sessions.
TraceEvent uses separate owned live/file sessions because its file sessions do
not expose a real-time reader. The file receives provider events independently
of live UI queue drops. Files grow until capture stops; monitor available disk
space. No unrelated ETW session is attached to or stopped.

**Token / head diagnostics** enables verbose sampling/candidates and numerical
embedding/scalar output chunks. Disable it for
lower-overhead request and phase summaries. **Token bytes (sensitive)**
is on by default. When enabled, trace files include exact selected-token bytes,
and candidate bytes when token diagnostics are also enabled. Model Monitor shows
hex bytes alongside a lossy UTF-8 preview; individual tokens can split a Unicode
character. Each byte payload is capped at 512 bytes and reports truncation.
Raw HTTP bodies, headers and query strings are not added to ETW.
Token IDs alone can still reveal generated content.

Enable **Rendered prompt / input (sensitive)** before starting live capture to record
the actual UTF-8 prompt **after chat-template processing**, including system
instructions, conversation history, tool definitions/results, template markers
and assistant prefix. This is separate from token-byte capture and is **on by
default**. It applies to all three generation endpoints and records the original
decoded input string for embedding/score requests, without a chat template.

Select a request and open **Rendered prompt** in the request inspector to read
or copy it. Prompt events work for both live and recorded traces. They are
chunked into at most 4 KiB per event, capped at 256 KiB per generation.
Model Monitor reassembles bytes before decoding UTF-8, reports truncation or missing
chunks, and displays only a contiguous prefix if capture is incomplete. Embedded
NUL bytes are preserved in ETW and displayed/copied as `\0`. Older files without
the new events cannot recover prompts; collect a new trace.

For embedding/score rows, **03** switches to **EMBEDDING OUTPUT** or
**SCALAR SCORE**. Inspect all 1,024 embedding dimensions, the scalar, source
norm, model/head settings, weight-initialization seed, prefill/application
timings, KV size, and explicit untrained warnings. **Input text** replaces
**Rendered prompt** for these rows. Numerical chunks are reconstructed by
dimension/offset, including reordered chunks; missing dimensions are not
replaced with zero. Summary-only traces still include a successful scalar,
but not the full embedding. There are no generated tokens or TTFT for these
requests. The existing event dropdown and keyboard navigation also work here.

For `logman`, **all events now requires `0x3F` at level `5`**, including prompts
and token bytes. The old `0x1F` omits prompts. Use `0x2B` for loading, HTTP,
inference summaries and prompts/inputs without verbose diagnostics. Prompt
capture does not change the HTTP `debug.raw_model_input` responses.

### Windows file opens and reads

In **Inference**, select a **LOAD** row in **01 REQUESTS & SERVER LIFECYCLE**.
The **02 REQUEST INSPECTOR** event list interleaves Windows file-open/create
attempts and reads with `TensorReadStart`, `TensorReadStop`, and the other loading
events, ordered by trace timestamp. Only model tensor files identified by the
selected row's `ModelLoadStart` paths are shown, with known process IDs checked.
Select a file event for its UTC timestamp, process/thread IDs when known, file
path, requested read size (readable units plus exact bytes), and full unsigned
64-bit byte offset. There is no separate File I/O tab.

Use the event-type dropdown above the inspector's event list to check one or
more event types. **Select all** restores the full timeline; **Clear selection**
hides every type. The counter shows visible/total events for the selected row.
Choices remain in effect when changing rows or receiving live events, and reset
to all events when opening another trace or starting a new capture. Filtering
does not change capture, retained history, token selection, or prompt content.

In the request and inspector event grids, use **Up/Down** to select the previous
or next record and **Home/End** to jump to the first or last record.
**Left/Right** moves between columns. Both grids have horizontal scrollbars,
and live refreshes preserve the selected record, column and keyboard focus.
Only opens and reads are displayed; writes, closes and naming events are not
listed. An open is not proof of success, and read size is the requested size,
not a confirmed completed transfer.

Recorded ETLs can contain classic Windows kernel File I/O events or
`Microsoft-Windows-Kernel-File` events (versions 0 and 1). The reader uses open
and filename metadata to resolve read paths. Full paths are matched against
`WeightsPath` and `WeightsNativePath`, with known process IDs also checked.
Unrelated files, same-named files in other directories, and unknown paths are
hidden. Paths can use Windows device notation. Older traces without these
Windows events cannot recover file operations. Token Trail's `0x3F` mask alone
does **not** capture Windows File I/O.

For live collection, enable **Windows File I/O (sensitive)** before **Start
live**. It is off by default, needs Windows tracing permissions, and adds
system-wide Windows file events to Model Monitor's owned live/recording sessions.
Paths may expose sensitive information and tracing can increase overhead.
The selected LOAD row narrows the displayed model paths/process, not collection. See
[Windows File I/O capture](etw.html#windows-file-io-capture) for a `logman` example.
Start capture before the server and include loading keyword `0x1` (already in
`0x3F`). If model paths were not captured, the inspector shows an explanatory message,
not unrelated system-wide operations. Fresh captures include the opened file's
native device path to support matching without the Model Monitor machine's drive
mappings, including resolved symlink/junction targets.

Windows does not supply Token Trail's request activity IDs for file operations.
The merged timeline is a model-file path/process association, not proof that a
particular tensor or HTTP request caused a read. Original event activity IDs,
timestamps, and issuing-process uncertainty are preserved; unknown issuing PIDs
are not replaced with the LOAD row's PID.
All identified model-file operations stay available until another trace or
capture is opened or **Clear events** removes their completed load, including
after loading or capture finishes. Their history
can grow with the number of model operations. A separate recent-event buffer
retains up to 10,000 system-wide operations for late-arriving model metadata;
evicting from that buffer does not remove identified model-file entries.
Each manifest-provider filename/object lookup cache is
limited to 20,000 entries; missing or evicted mappings cannot match the filter.
Model identification retains up to 512 path/process associations independently
of request-row eviction. An unknown issuing PID is shown only when its full
file path matches; it is not assigned to a request or process.

Both sources share one reconstruction model. Request history retains at most
200 active request/lifecycle rows, 50,000 active detail events globally and 10,000 per row,
evicting entire oldest detail rows. LOAD summaries remain selectable after detail
eviction so their retained file history stays accessible; omitted native loading
details are marked as truncated. Oversized rows keep summary completion data while
omitting further details. It batches UI updates, virtualizes tables, and reports
retention omissions, ETW loss and live queue drops separately. Offline reading
uses backpressure rather than dropping events before reconstruction. Partial or
older generation-only captures are explicitly identified; missing values are
not fabricated. See [the ETW reference](etw.html) for all events and filters.

Use **Clear events** in the top bar to release completed request and LOAD rows,
including their prompts, token/head/KV details and associated file operations.
In-progress requests and loads remain available, and capture continues normally.
After capture ends, incomplete rows can also be cleared. Saved ETL files are unchanged.

Larger capture buffers absorb bursts; they do not guarantee loss-free tracing
or increase the retention limits above. Check the footer: **ETW lost events**
reports Windows session/source losses (combined across live and recording
sessions), **live UI queue drops** means the bounded input queue filled, and
**omitted details** means reconstruction retention limits were reached. The
footer also shows queue occupancy/capacity and the requested ETW pool size.
Saving an ETL is independent of UI queue drops and in-memory retention, but
its own ETW session can still lose events. If system-wide File I/O is not
needed, disabling it reduces capture traffic.

Focused model, native-provider and Windows-schema ETL replay, and WPF navigation checks:

```powershell
dotnet test .\tests\TokenTrail.ModelMonitor.Tests -c Release
```

These include private in-process native ETW fixtures, so they do not require
administrator access, a GPU or model files (the C++ build tools are required).
Windows-schema fixtures are synthetic; they do not enable OS kernel collection.
To build only the native server without restoring Model Monitor packages, build
`src\inference\inference.vcxproj` instead of the solution.

## Model assets

The complete prepared model is in `models\Qwen3-0.6B`, including its upstream
license and SHA-256 asset manifest. Assets are ignored by Git because the
original BF16 weights alone occupy approximately 1.5 GB.

The fixed model revision is `c1899de289a04d12100db370d81485cdf75e47ca`.
To prepare the same assets in a fresh checkout, use Python 3.10+:

```powershell
python .\tools\prepare_assets.py --model-dir .\models\Qwen3-0.6B
```

This optional download helper uses only Python's standard library. Python is
not used for building or serving inference. The GPU executes the original
model with weights expanded to FP32; no quantization or CPU fallback is used.

## HTTP interface

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Resident server health |
| POST | `/v1/chat/completions` | Assistant answer and optional reasoning |
| POST | `/v1/chat/logits` | Prompt/output tokens with raw top-20 logits and probabilities |
| POST | `/v1/chat/kv-cache` | Bounded, request-scoped key/value cache capture |
| POST | `/v1/embeddings` | Experimental 1,024-dimensional, last-token text embedding |
| POST | `/v1/score` | Experimental scalar from an untrained, fixed-seed linear head |
| POST | `/v1/decisions` | Experimental text predicates, choices and rubric scores using constrained LM labels |

### Chat generation and inspection

```powershell
$body = @{
    messages = @(@{ role = 'user'; content = 'What is 17 times 23?' })
    enable_thinking = $true
    max_reasoning_tokens = 32
    max_tokens = 128
    seed = 7
} | ConvertTo-Json -Depth 5

Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions `
    -Method Post -ContentType application/json -Body $body
```

`messages` supplies the complete system/user/assistant/tool history and must end
with a user message or a completed group of tool results. The optional `model`
is exactly `Qwen/Qwen3-0.6B`. Function tools are supported as described below.
Multimodal content, streaming, unknown/duplicate fields, and malformed settings
are rejected. `stream:false` is accepted.

`enable_thinking` defaults to false. `max_tokens` defaults to 256 and caps the
entire output, including reasoning, markers, and EOS. Fully formatted prompt
tokens plus the reserved output budget cannot exceed `--context-size` (2,048 by
default); history is never silently truncated. The default output reservation
remains 256, so a small context may require an explicit smaller `max_tokens`.

When `enable_thinking` is true, optional `max_reasoning_tokens` must be an
integer of at least 2 and strictly less than `max_tokens`; invalid requests
return HTTP 400. Both `<think>` and `</think>` count toward both budgets.
The engine reserves one reasoning slot for `</think>` and forces that marker
when necessary, then continues answering within `max_tokens`. A reasoning
budget of 2 permits only the two markers. Omission leaves reasoning bounded
only by the overall output budget, so a short total budget can leave an
unfinished thinking block. When thinking is disabled, `max_reasoning_tokens`
is ignored entirely, including its type and range.

Sampling accepts `temperature`, `top_k`, `top_p`, and `seed`. Defaults are
0.7/20/0.8 without thinking and 0.6/20/0.95 with thinking. Temperature zero is
greedy; top-k zero disables that filter, and top-p one disables nucleus
filtering. An omitted seed is generated by Windows and returned in the response.

Every successful response from `/v1/chat/completions`, `/v1/chat/logits`, and
`/v1/chat/kv-cache` includes `debug.raw_model_input`: the full chat-template-rendered string
passed to the tokenizer, including system/history messages, special markers and
the assistant generation prefix. Newlines and embedded NULs are preserved through
JSON escaping. Responses do not include a `prompt` object or prompt-token
inspection arrays. `/health` does not process a prompt; its response and error
responses omit the generation debug fields.

Every successful generation response includes `usage.prompt_tokens`,
`usage.completion_tokens`, `usage.reasoning_tokens`, and `usage.total_tokens`.
Reasoning tokens include both thinking markers but exclude EOS and are already included in completion
tokens. The count includes unfinished reasoning and is zero for non-thinking
output. Completion finish reasons are `tool_calls` for complete parsed calls,
`stop` for other EOS-completed output, and `length` for the overall budget.

Every successful generation response also includes a `debug` object containing
`raw_model_input` (the exact rendered prompt passed to the tokenizer) and
`raw_model_output` (the complete decoded selected-token sequence before
reasoning extraction or tool-call parsing). Output preserves thinking markers,
tool-call markup, whitespace, and the terminal EOS spelling (for example,
`<|im_end|>`) when one was selected.
Length-limited output contains only the tokens actually selected; no closing
marker or EOS is invented. JSON escaping preserves newlines and embedded NULs.
Existing `choices[].message` fields remain processed answers, and inspection
`response.text` retains its existing behavior of omitting terminal EOS.

Model Monitor shows `<think>` and `</think>` even without sensitive token-byte
capture, and labels captured reasoning tokens with `[thinking]`. The **Thinking**
event group contains `ThinkingStart`, verbose per-token `ThinkingToken`,
`ThinkingBudgetReached`, and `ThinkingStop`. Lifecycle events use the generation
summary keyword; token details use keyword `0x4`. Stop events report natural
closure, forced budget closure, EOS, total-budget exhaustion, cancellation, or
failure, plus elapsed time and the inclusive reasoning-token count.
NVTX marks mirror this lifecycle with `thinking.start[...]`, `thinking.token[...]`,
`thinking.budget_reached[...]`, and `thinking.stop[...]`.
Normal completions separate `reasoning_content` from `content`; inspection
responses retain the complete generated thinking block in `response.text`.

Logits inspection preserves raw model scores before sampling or forced
selection. A forced closing token may be absent from the raw top 20.
KV inspection optionally accepts `inspection.layers`, `inspection.kv_heads`,
and `inspection.capture` (`prefill` or `prefill_and_decode`). Defaults are layers
0/14/27, KV head 0, and both prefill/decode. Captures are limited to 8 MiB of
combined raw K+V data; only initialized rows are exported. No tensors or prompts
are saved to disk by the server.

### Function/tool calling

All three chat endpoints accept OpenAI-style `tools` and `tool_choice`. Tools
are rendered into the pinned Qwen3 chat template; historical assistant calls
become `<tool_call>` blocks and consecutive tool results become a grouped
`<tool_response>` user turn. `debug.raw_model_input` includes the actual rendered input.

```json
{
  "messages": [
    {"role": "user", "content": "Check the status of order ORD-10245 using get_order_status."}
  ],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_order_status",
      "description": "Get the current status of an order.",
      "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"]
      }
    }
  }],
  "tool_choice": "auto",
  "enable_thinking": false,
  "max_tokens": 128,
  "temperature": 0,
  "seed": 8
}
```

For `/v1/chat/completions`, a model-selected call is returned as:

```json
{
  "index": 0,
  "message": {
    "role": "assistant",
    "content": null,
    "tool_calls": [{
      "id": "call_0123456789abcdef0123456789abcdef",
      "type": "function",
      "function": {
        "name": "get_order_status",
        "arguments": "{\"order_id\": \"ORD-10245\"}"
      }
    }]
  },
  "finish_reason": "tool_calls"
}
```

This is one entry in `choices`; the normal identity, prompt, seed and usage
fields remain present. IDs are newly generated per response, independent of
the sampler seed. Arguments are JSON-encoded **strings**, not objects.
`content` is null for calls without accompanying non-whitespace answer text.
Thinking remains separate in `reasoning_content`. Inspection endpoints expose
the same structured assistant in `response.message`, while `response.text`,
token IDs, logits and KV captures retain the actual unmodified model output.

**The server never executes functions.** The caller manages the loop:

1. Send messages and tool definitions. With `auto` (the default), the model may
   answer normally or request one or more calls.
2. Append the returned assistant `message` to the conversation. Resolve each
   call through an explicit allowlist; parse and validate its arguments against
   your schema and enforce authorization, business rules and required human
   confirmation before executing anything.
3. Append one result per call, using its exact ID, for example:
   `{"role":"tool","tool_call_id":"call_0123456789abcdef0123456789abcdef","content":"{\"status\":\"delayed\"}"}`.
4. Resend the conversation and definitions. The last message can now be a tool
   result; no extra user message is required. Repeat with a caller-imposed round
   limit until the model answers normally.

Results for a multi-call assistant turn can arrive in any order, but every call
must have exactly one matching result before a later user/assistant turn.
Tool result content must be a string. Historical assistant content can be null
or absent when `tool_calls` is nonempty; each call requires `id`,
`type: "function"` and `function: {name, arguments}`.

Up to 128 tools per request and 128 calls per assistant turn are accepted.
Function names must be unique, 1..64 ASCII letters, digits, underscores or
hyphens. Descriptions are optional strings; parameters are optional object
schemas (an explicit root `type` must be `"object"`).

`tool_choice: "none"` omits tool definitions from the prompt and disables
structured call extraction, while still allowing completed tool history.
Forced `required`/named choices, `strict: true`, and streaming are not supported
and return HTTP 400. Schemas describe functions to the model; this is **not**
schema-constrained decoding or a JSON Schema validation engine.

Only complete, EOS-finished, well-formed calls to advertised functions become
executable `tool_calls`. If any call is malformed, unknown, or unfinished, the
entire answer remains text with no structured calls. Budget exhaustion always
returns `length` without executable calls, even if a closing tag was generated.
Do not execute apparent calls found in plain text or reasoning.

Tool selection is model-dependent, especially with a 0.6B model. Allow enough
output tokens for both thinking and the complete function-call JSON. For
example, `max_tokens: 20` with a reasoning limit of 50 is valid but can run out
before a call or final answer; `max_tokens` is the overall output limit.

### Experimental embedding and scalar heads

These endpoints demonstrate different outputs from **the same resident model
and transformer weights**, without loading another checkpoint:

```text
Raw text -> Tokenizer -> Transformer -> Final RMSNorm -> Last input token h
                                                            |
                         +----------------------------------+-----------------+
                         |                                  |                 |
                  Vocabulary projection              h / L2_norm(h)      dot(w, h) + b
                         |                                  |                 |
                  151,936 logits                      1,024 values          1 scalar
                  (chat endpoints)                  /v1/embeddings        /v1/score
```

Chat endpoints apply their chat template before tokenization; the two new
text-head endpoints bypass that step.

Both accept a JSON object with one required, nonempty **string** `input` and
optional `model: "Qwen/Qwen3-0.6B"`. Text is tokenized directly: no chat template,
automatic BOS/EOS, assistant prefix, or generated tokens. Unicode and embedded
NUL are preserved through JSON decoding; the tokenizer applies its usual NFC
normalization. A supplied special token is processed as part of the input.
To demonstrate scoring an answer, supply both its prompt and candidate answer
in the input string; the endpoint does not construct that context for you.

The full input must fit `--context-size`, with no output-token reservation and
no truncation. Arrays/batches, token-ID inputs, `dimensions`, sampling settings,
caller-supplied seeds, and unknown/duplicate fields are rejected. These are
experimental endpoints, not full implementations of an external API.

```powershell
$body = @{ input = 'The capital of France is Paris.' } | ConvertTo-Json -Compress

$embedding = Invoke-RestMethod http://127.0.0.1:8080/v1/embeddings `
    -Method Post -ContentType application/json -Body $body
$embedding.data[0].embedding.Count

$score = Invoke-RestMethod http://127.0.0.1:8080/v1/score `
    -Method Post -ContentType application/json -Body $body
$score.score
$score.head
```

`/v1/embeddings` returns a list envelope with one
`data[0] = { object: "embedding", index: 0, embedding: [...] }`. The vector has
1,024 finite values and unit L2 norm. Pooling selects the last input token's
**contextual final RMS-normalized state**, not its input lookup embedding and
not the vocabulary logits. The base model is trained for generation, **not
semantic retrieval**; semantic-search quality is not guaranteed.

`/v1/score` returns `object: "score"` and one finite `score`. Its head is an
**untrained teaching example**, not a reward model that judges answer quality:

```text
score = sum(w[i] * h[i]) + 0
w[i] = FP32((2 * u[i] - 1) / sqrt(1024))
```

The 1,024 weights use SplitMix64 initialized to **42**, with the same unsigned
64-bit update/finalizer constants used by the sampler. Each `u[i]` uses the
upper 53 output bits divided by `2^53`. Initialization restarts from that fixed
state for every score, so other requests do not advance the head's weights.
The bias is zero. This is weight initialization, **not token sampling**.
The scalar uses the raw final RMSNorm state, without L2 normalization,
sigmoid, softmax, or clipping; it is unbounded and is not a probability.

Both responses include `model`, `experimental: true`, and
`usage.prompt_tokens` / `usage.total_tokens` (both equal to the input count).
Their `head` metadata identifies the head name, source, pooling, normalization,
input/output dimensions, zero-based selected token index and ID, and
`source_l2_norm`. It also includes `trained: false` and an explicit warning.
The scalar additionally reports `weight_initialization`,
`initialization_seed`, and `bias`. For inspection, the pre-head state can be
reconstructed from an embedding as `h = embedding * head.source_l2_norm`.

The [text-head module](src/inference/text_heads.c) reuses the longest identical resident
token prefix and prefills only the missing suffix. A full hit reads the retained
final normalized hidden state. Its [hidden-state path](src/inference/transformer.cu) skips the
vocabulary projection entirely and copies only 1,024 FP32 values to the CPU,
where the selected head is applied. These endpoints create no sampler,
autoregressive decode loop, or additional copy of the model weights.

### Experimental Decisions-style scoring

`POST /v1/decisions` demonstrates **question-conditioned decisions using the
existing language-model head**, not a separately trained decision/reward head.
It is a text-only educational subset, not a drop-in implementation of OpenAI's
Decisions interface. No additional checkpoint or model weights are loaded.

```powershell
$body = @{
    input = 'The parcel arrived late, but customer support was helpful.'
    questions = @(
        @{ type = 'predicate'; name = 'late'; instructions = 'Did the parcel arrive late?' }
        @{
            type = 'choice'; name = 'topic'; instructions = 'Select the main topic.'
            choices = @(
                @{ value = 'delivery'; description = 'Shipping or parcel delivery' }
                @{ value = 'cooking'; description = 'Preparing food' }
            )
        }
        @{
            type = 'score'; name = 'sentiment'; instructions = 'Rate the overall sentiment.'
            levels = @(
                @{ label = 'negative' }
                @{ label = 'neutral' }
                @{ label = 'positive' }
            )
        }
    )
} | ConvertTo-Json -Depth 8 -Compress

$decision = Invoke-RestMethod http://127.0.0.1:8080/v1/decisions `
    -Method Post -ContentType application/json -Body $body
$decision.answers | ConvertTo-Json -Depth 8
```

The request requires nonempty string `input` and **1..16 questions**.
Optional `model` must be `Qwen/Qwen3-0.6B`. Each question requires a unique
`name` (1..256 decoded UTF-8 bytes), `type`, and nonempty string `instructions`.
Choice questions require **2..26** unique string `choices[].value`; score
questions require **2..26** unique string `levels[].label`. Either can include
an optional string `description` per option. Predicate questions use implicit
false/true options and accept neither list. Unknown/duplicate fields, duplicate
names/options, empty labels, batches, arbitrary output schemas, images, tools,
sampling settings and seeds are rejected. Unicode and embedded NUL are preserved.

For each question, the module renders a fixed no-thinking chat prompt containing
the shared evidence **before** the question and labeled options. It JSON-escapes
the supplied text and escapes literal `<` characters so user-supplied chat
delimiters remain data rather than tokenizer control tokens. This is **not a
guarantee against semantic prompt injection**. Every rendered prompt must fit
`--context-size`, including instructions/options/template; there is no truncation
or output-token reservation. All questions are validated/tokenized before GPU work.

The transformer produces the next-token logits. Labels `A`..`Z` are verified
to encode individually to single vocabulary tokens; only those label logits
participate in the constrained softmax:

```text
p[i] = exp(logit[i] - max_allowed_logit) / sum_j exp(logit[j] - max_allowed_logit)
predicate: probability = p[true]                  (A=false, B=true)
choice:    choice = value[argmax_i logit[i]]        (earliest option wins ties)
score:     score = sum_i i * p[i]                   (levels indexed 0..N-1)
```

Answers preserve question order/name/type. Each includes `selected_index` and
the human-readable `selected_answer` for the highest-logit option:

| Question type | `selected_answer` |
| --- | --- |
| `predicate` | JSON boolean `false` or `true` |
| `choice` | The submitted `choices[].value` string |
| `score` | The submitted `levels[].label` string |

The predicate's `probability` remains the probability of **true**, even when
`selected_answer` is false. A score's `selected_answer` identifies the most likely
level; its numeric `score` remains the weighted expectation across all levels.

Each answer also includes `entropy_nats` and `allowed_probability_mass`: the sum of those labels'
**full-vocabulary** softmax probabilities. `probabilities[]` includes every
option's index, `internal_answer_token` (`A`..`Z`, formerly `answer_token`),
token ID, raw logit, full-vocabulary
`raw_probability`, and renormalized `probability`, with boolean `value`,
string `value`, or numeric `value` and rubric `label` as appropriate.
Choice uses the argmax label; the rubric score is an expectation, **not** a
sampled integer or `/v1/score`'s untrained linear projection.

Every response says `experimental: true`, `calibrated: false`,
`method: "constrained_single_token_lm"` and carries an explicit warning.
These probabilities are **not calibrated confidence or a trained classifier's
accuracy**. They are sensitive to wording, labels, option order and the model's
instruction following. Renormalization can look certain even when the allowed
labels have tiny raw probability mass; that mass is diagnostic, not an accuracy
guarantee. The endpoint generates no explanation and runs no sampler/random
draw, autoregressive decode or extra selected-token append.

The existing resident prefix cache is shared across questions and endpoints.
Common evidence/template prefixes can be retained; identical consecutive
single-question calls reuse the entire prompt and reapply only vocabulary
projection. For multi-question calls the last question remains resident, so
repeating the request need not fully hit its first question.
`usage.input_tokens` sums **all rendered question tokens**, including reused
tokens; `input_tokens_details.cached_tokens` sums retained prefix counts,
including reuse from earlier questions in this same request. `output_tokens`
is zero and `total_tokens` equals `input_tokens`. Cancellation is checked
between questions and after committed prefill, leaving the resident cache safe
to reuse. GPU execution failures still fail the resident decoder.

Model Monitor shows a distinct **DECISIONS** panel with a question selector,
all allowed-label logits/probabilities, selection/value, entropy, raw allowed
mass, prefill/scoring durations and optional question definition/rendered
prompt. Its Input tab shows the shared evidence. Per-question cache mappings
remain isolated even when position numbers repeat; no generated tokens or
time-to-first-token metric are invented.

## Profiling

See [the complete ETW reference](etw.html) for every event and property, capture
instructions, interpretation details, and links to the implementation.

The [NVTX event atlas](nvtx.html) provides the matching offline reference for
Nsight Systems: browse 48 annotation families by component, search range/mark
labels and fields, distinguish numeric payloads from formatted label text, and
inspect embedded production call sites. It also explains capture setup, nesting,
timing boundaries, failure behavior, and diagnostics available only in ETW.

NVTX annotations remain enabled, including named CUDA launches, selected token
IDs, generation phases, and nested tensor-loading/allocation/copy annotations.
The ranges describe host work and launches, not additional GPU synchronization.
Text-head requests have `head.embedding` or `head.score.untrained` NVTX ranges
with nested `prefill`, `head.apply.l2_normalization` or
`head.apply.linear_projection`, and existing kernel annotations. Marks identify
input sizes/dimensions, skipped vocabulary projection/sampler, the scalar
weight-initialization seed, source norm, scalar result and success/failure;
NVTX does not contain raw input text.
ETW provides a separate correlated `TextHead*` lifecycle, prefill/application
events, optional numerical output chunks and optional raw input text. These
requests do not emit generation, sampling, decode or rendered-chat-prompt events.
Decisions use `decisions.constrained_lm`, per-question ranges, nested `prefill`
and `decision.constrained_softmax`, plus candidate/result/completion NVTX marks.
Candidate marks include question/option/token indices, raw logits, full-vocabulary
and constrained probabilities and selection. No user names, instructions, option
values or raw evidence are put into NVTX labels. These ranges/marks observe host
work, including tracing overhead, not standalone CUDA execution time.

Native self-describing ETW events use:

- Provider: **`TokenTrail.Engine`**
- GUID: **`{0960522d-9e8e-42e7-83ba-55c2fbda2aba}`**

| Keyword | Level | Events |
| --- | --- | --- |
| `0x1` | Informational (`4`) | Model loading, tensor reads, GPU allocations/copies and failures |
| `0x2` | Informational (`4`) | Generation/text-head/decision lifecycle and phase summaries |
| `0x4` | Verbose (`5`) | Sampling, top-20 candidates, decision label candidates, text-head numerical outputs and per-token KV additions/uses, plus inference lifecycle |
| `0x8` | Informational (`4`) | HTTP request start/stop, including rejections and transport outcome |
| `0x10` | Verbose (`5`) | Sensitive selected/candidate token bytes; generated KV token bytes also require `0x4` |
| `0x20` | Informational (`4`) | Prompts, raw head inputs, decision evidence/definitions/rendered question prompts; input KV token bytes also require `0x4` |

Use `0x6` at level `5` for detailed generation tracing, or `0x7` to include model
loading. Use `0xF` to include HTTP without raw text, `0x1F` to also include token
bytes, or `0x3F` for everything including rendered prompts / raw head inputs.
Numerical outputs and scalar summaries can still disclose input information.
Each HTTP request and model load has its own ActivityID; each generation has a fresh
ActivityID shared by all its phase, sampling, candidate and completion events.
Generation events reference the owning HTTP activity through RelatedActivityID.
Each text-head invocation likewise gets its own activity, related to its HTTP request.
Decision request and question activities each relate directly to the owning HTTP
activity. Question events include `QuestionIndex`; their cache events include
`DecisionQuestionIndex` (ordinary generation/heads use -1).
ETW also supplies event timestamps, process IDs and thread IDs.

| Events | Recorded information |
| --- | --- |
| `HttpRequestStart` / `HttpRequestStop` | Method, query-free path, declared length, status, handler duration, actual body bytes read/written, response completion and outcome |
| `GenerationStart` | Model/revision/dtype; prompt/output/reasoning budgets; thinking/inspection flags; effective seed, temperature, top-k, top-p and policy order; PRNG algorithm; vocabulary/layer/head dimensions; KV bytes per token |
| `PrefillStart` / `PrefillStop` | Prompt positions/count, next prediction position, success/error, elapsed milliseconds, input tokens/second and initialized KV size |
| `DecodeStart` / `DecodeStop` | Output index, input token ID/position, next prediction position, cache length, success/error, elapsed milliseconds and initialized KV size |
| `SamplingStart` / `SamplingStop` | Selected token ID/raw logit/raw probability; final sampling/selection probabilities; forced reasoning closure; actual PRNG states and uniform draw; candidate counts after filtering; nucleus-retained mass; final distribution entropy in nats; success/error and sampling duration |
| `TokenCandidate` | One event per raw top-20 candidate: output/prediction position, rank, token ID, raw logit, full-vocabulary probability, final filtered sampling probability and whether selected |
| `TokenText` | Opt-in exact tokenizer bytes (up to 512), selected flag and truncation flag, keyed by generation/output index/token ID |
| `PromptChunk` | Opt-in rendered-prompt UTF-8 bytes with original/captured lengths, byte offset and truncation flag |
| `GenerationStop` | Success/cancellation/error, finish reason, output/reasoning counts, committed KV size, time to first token, prefill/decode/total durations, successful decode steps and token throughput |
| `TextHeadStart` / `TextHeadStop` | Model/head configuration, dimensions and input counts, selected input token, untrained status, weight seed, success/error, stage/total durations, source norm, scalar and KV summary with availability flags |
| `TextHeadPrefillStart` / `TextHeadPrefillStop` | Prefix reuse, missing-suffix prefill and last-hidden-row transfer, reused/computed counts, host duration, success/error, input throughput and known KV size |
| `TextHeadApplyStart` / `TextHeadApplyStop` | CPU L2 normalization or linear projection, duration, success/error, source norm and scalar availability |
| `TextHeadOutputChunk` | Full output as binary little-endian FP64: four 256-value embedding chunks or one scalar; dimensions, offset, count and dtype |
| `TextHeadInputChunk` | Sensitive original decoded input UTF-8 bytes, with byte lengths/offsets and truncation flag; no template or automatic special tokens |
| `DecisionStart` / `DecisionStop` | Model/method, question and input-byte counts, calibration/sampler flags, completion/cancellation/error, token/cache totals and elapsed time |
| `DecisionQuestionStart` / `DecisionPrefillStop` / `DecisionQuestionStop` | Question index/type/options, prompt/reused/computed counts, selected index/value, raw allowed mass, entropy, stage/total durations and success/error |
| `DecisionCandidate` | Every allowed label's option index, token ID, raw logit, full-vocabulary probability, constrained probability and selected flag |
| `DecisionTextChunk` | Sensitive shared evidence, question definitions or rendered prompts with kind/index, original/captured lengths, byte offset and truncation |
| `KvCachePrefixReuse` | Per-request prefix lookup: full/partial/miss, previous/reused/new/discarded token counts, reused KV size and whether the retained final hidden state supplies the output |
| `KvCacheEntryAdded` | One committed token position across all layers: position, token ID, prompt/generated origin, append span, cache lengths, dtype and K+V bytes |
| `KvCacheUsed` | One query token across all layers: causal context, prompt/generated counts, prior-append prefix reused, new span, KV footprint and observation semantics |
| `KvCachePromptTokenText` / `KvCacheGeneratedTokenText` | Sensitive exact tokenizer bytes by cache position/token ID, chunk offsets, lengths and truncation; prompt and generated bytes use separate privacy flags |

### Following KV-cache reuse

Enable **Token / head / KV diagnostics** in Model Monitor (verbose keyword `0x4`).
In **02 Request inspector**, select `KvCachePrefixReuse`, `KvCacheEntryAdded`
or `KvCacheUsed` using the event dropdown. A cache-use event's details show its exact causal token range,
the prefix reused from an earlier append, and the corresponding prompt/input
and generated context. Keep **Rendered prompt / input** enabled for cached
prompt text (`0x20`), and **Token bytes** for generated context (`0x10`).
This applies to generation, embedding and scalar requests.

Each event aggregates one token position across all 28 layers, not one tensor
element or layer. The decoder **preserves one resident sequence between
requests** and matches the new input's longest identical token-ID prefix.
It retains that prefix's K/V and normalized hidden states, discards the old
unmatched tail logically, and computes only the missing suffix. Matching works
across generation, embedding and scalar endpoints; sampler seed and output
budget do not change the prefix key.

Submitting an identical prompt again produces `KvCachePrefixReuse` with
`Match=full`, `ReusedTokens=PromptTokens` and `ComputedTokens=0`. There are no
new prompt-entry events: the prompt backbone does not run. Generation reapplies
the vocabulary head to the retained last hidden row; text heads apply their
own head. Logits inspection still reprojects all prompt rows so its response
remains complete. Prefix lookup summaries use `0x2` or `0x4` at level `4`,
even when per-token diagnostics are off.

This is a **single resident history, not a multi-entry/LRU cache**. An
intervening request can replace an older prompt's unmatched tail. Matching is
by token IDs, not raw strings or character counts. State lives only in this
server process, remains bounded by `--context-size`, and is lost on restart.
Execution failures still poison the decoder; cancellation at token boundaries
leaves only successfully committed positions eligible for reuse.

Prefill reads any retained prefix plus newly computed causal context;
decode reuses earlier positions.
The causal range includes the current query's K/V and says nothing about
attention weights or token importance. Events are observed after a successful
append commit, not at each individual GPU read/write; no GPU copies or
synchronization are added for tracing.

The reconstructed prompt is exact **tokenizer bytes** (NFC-normalized input),
not necessarily the original raw prompt's character offsets. Token bytes are
joined before UTF-8 decoding; NUL appears as `\0`. A partial range can end
inside a UTF-8 character; raw bytes remain available in the text events.
The combined prompt/generated cache-text mapping is capped at 262,144 bytes per
inference in 4,096-byte chunks. Missing/truncated/conflicting mappings are
explicitly marked; Model Monitor never fills gaps with invented text.

Detailed tracing adds one prefix summary per request and two cache events per newly committed token plus optional text
chunks, including every prompt token. Model Monitor event retention is still bounded;
the bounded context map survives event-list truncation until its request is
evicted. Long prompts and verbose sampling can therefore truncate the event
list or increase capture loss. Use summary keyword `0x2` when this detail is
not needed. Token IDs themselves can reveal input/output even without text.
Input-token mappings are emitted again under the new request's activity, even
for reused positions, so its prefix text remains self-contained when an earlier
request is absent from the capture.

Output indices are zero-based; candidate ranks are 1-20, descending by raw logit
with lowest-token-ID ties. The first output token is sampled from prefill's
logits. Each subsequent decode appends the previous selection and predicts the
next token. The final selected token, including EOS, is not appended unnecessarily.

`RawProbability` is full-vocabulary softmax **before** temperature or filtering.
`SamplingProbability` is the normalized distribution **after** temperature,
top-k and top-p; removed candidates have probability zero. The top 20 are ranked
by raw score, not sampled probability, and need not contain the selected token
when top-k exceeds 20 or is disabled. `SamplingStop` still records that selection.
Greedy sampling is a point mass at the best token and consumes no random draw.
`TopPRetainedMass` is measured relative to the temperature-scaled, top-k-filtered
distribution before nucleus renormalization.

A forced reasoning terminator preserves the raw model scores and consumes no
random draw. It reports `SamplerApplied=false`, `SelectionProbability=1` and
`SelectionSource=reasoning_budget`; sampling probabilities and PRNG fields are
unavailable and encoded as zero, not as an attempted sampler draw.

Timings are host wall-clock measurements around existing synchronous decoder
operations, not CUDA kernel-only timings. Phase times include requested logits
inspection/KV export; total time includes CPU sampling, trace overhead and text
decoding. Decode throughput excludes prefill and the initial selection; total
output throughput includes both. Initialized KV sizes describe the last committed
prefix, not allocation capacity or partial writes after a GPU failure.
No additional GPU synchronization or per-prompt vocabulary projection is added
for ETW. Extra top-20 reduction and sampler diagnostics run only when verbose
token tracing is enabled at the start of the generation.

For example, from a terminal authorized to control ETW sessions:

```powershell
$session = 'TokenTrail-' + [guid]::NewGuid().ToString('N')
logman start $session -p '{0960522d-9e8e-42e7-83ba-55c2fbda2aba}' 0xF 5 `
    -bs 64 -o .\out\token-trail.etl -ets
# Start the server and send requests in another terminal, then stop this session:
logman stop $session -ets
```

Open the ETL in Windows Performance Analyzer's **Generic Events** view, filter
by provider and group by ActivityID, event name and output index. Enable tracing
before sending requests. Collection is best-effort: missing permissions, disabled
collectors or dropped events do not change inference results.

Events never include raw HTTP bodies/headers or weight/KV tensor contents. Rendered prompts and raw text-head input
require keyword `0x20`, and token bytes require `0x10`; the example omits both.
Rendered prompts can contain sensitive system instructions, user history and tools.
Embeddings, source norms and scalar scores are derived input data: full numerical
chunks use `0x4`; successful scalar summaries use `0x2` or `0x4`, even without
raw-text capture. Use HTTP-only keyword `0x8` to omit these inference outputs.
**Token IDs,
candidate scores and seeds are still sensitive:** they can reveal generated
output and support replay. Store traces accordingly; verbose tracing produces at
least 22 events per generated token and can add CPU overhead and large trace files.

## Checks

The server-only HTTP checks need Python 3.10+, the prepared model, and a working
CUDA GPU. They start their own server on a free port and stop only that process:

```powershell
python .\tests\test_server.py
python .\tests\test_server.py --server .\out\x64\Debug\token-trail.exe
python .\tests\test_server.py --etw
```

The suite covers health, actual generated output, logits/KV response parity,
reasoning budgets and usage, tool calls and result round trips, CLI/context
validation (including actual prefill beyond 2,048 tokens), and disconnect recovery.
Text-head checks cover vector normalization, reproduction of the scalar from
the shared hidden state and seeded weights, raw Unicode/NUL handling, full
context boundaries, validation, determinism, and shared decoder ownership.
Decision checks cover all three types, probability/entropy arithmetic, rubric
expectations, strict schema/Unicode/NUL handling, maximum question/option counts,
context limits, deterministic prefix reuse, exclusive ownership and disconnect
recovery without poisoning the resident cache.
With `--etw`, checks also compare actual endpoint responses to captured binary
output chunks, raw Unicode/NUL inputs, head settings, stages and HTTP correlation.
They also compare decision answers/candidates, question activities, cache
histories and captured definitions/rendered prompts with the real HTTP results.
These HTTP checks do not depend on Model Monitor or a reference framework.
The formatter/parser checks compile the production C into a temporary test DLL
using the installed Visual Studio C++ tools. They need no model or CUDA GPU:

```powershell
python .\tests\test_chat.py
```

The optional `--etw` checks also require `logman`, `tracerpt`, and permission to
control ETW sessions. They collect isolated temporary traces and verify activity
correlation, timings, raw/filtered probabilities, actual PRNG draws, forced
reasoning closure, summary-only keyword filtering and cancellation recovery.

See `THIRD_PARTY_NOTICES.md` and the retained vendor/model license files before
redistributing sources or binaries.
