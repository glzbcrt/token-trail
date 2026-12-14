<p align="center">
  <img src="assets/logo.png" alt="TokenTrail logo" width="640">
</p>

Token Trail is a learning tool for understanding how language models work. Its inference server is implemented in C with CUDA, using NVTX and ETW to make inference observable. The accompanying Model Monitor lets you watch requests and explore the inference process in real time.

When I first started working with AI, it felt like magic: I would ask a question,
wait a little, and get an answer. My curiosity about what happened in between
led me to create Token Trail, a tool for exploring exactly how language model
inference works.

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

### NVTX: model loading

NVIDIA Nsight Systems shows model initialization as a blue `model.load` range.
Nested `tensor.loaded[...]` ranges group each tensor's GPU upload, with
`tensor.gpu.allocated[...]` marks reporting allocated bytes and
`tensor.gpu.copy[...]` ranges showing host-to-device transfers. Labels identify
the tensor name, shape, precision, and transfer size, making the embedding
table and individual transformer weights easy to locate. All loading
annotations use blue; the CUDA API and ETW tracks provide related activity.

![Nsight Systems showing blue model-loading ranges, tensor allocations, and host-to-device copies](screenshots/nvtx01.jpg)

### NVTX: reasoning and answer generation

The red `generation[thinking=true]` range contains orange `thinking-tokens`
followed by cyan `non-thinking-tokens`, separating reasoning from answer
generation. Expanding a group reveals red `token[index]` ranges, purple
`kernels execution` ranges for decoder work, and green `sampling` ranges for
token selection. The `sampling.selected_token[id=...]` mark records the chosen
token ID. These nested annotations connect each generated token to its
computation and sampling steps. NVTX ranges describe host-side work; CUDA
activity tracks are needed to inspect actual GPU execution timing.

![Nsight Systems showing thinking and non-thinking token groups with nested kernel execution, sampling, and selected-token annotations](screenshots/nvtx02.jpg.png)

## Running

**Requirements**

- Windows x64.
- A compatible **NVIDIA GPU** with sufficient GPU memory and an up-to-date NVIDIA
  driver. Standard builds require **CUDA compute capability 8.6 or newer** and a
  **CUDA 13.x-compatible driver**. Inference runs on the GPU; there is no CPU fallback.
- The **Qwen/Qwen3-0.6B model**, including its weights, configuration, and tokenizer
  files. The **with-model ZIP** includes them under `models\Qwen3-0.6B`, together
  with the original Apache 2.0 license and model card. The smaller
  **without-model ZIP** and source checkouts need separately prepared assets:
  follow the [model preparation step](docs/README.md#model-assets).

The server checks CUDA device 0, compatibility with its compiled kernels, and
currently available GPU memory before loading model assets or opening its HTTP
listener. The default FP32/2,048-token workload budgets approximately **3.19 GiB**
of free GPU memory after CUDA initialization, including 64 MiB of headroom;
`--bf16` reduces that to approximately **1.75 GiB**. Larger context sizes need more
memory. A failed check explains how to update the driver, free memory, or reduce
the workload. Actual allocation failures are still reported if available memory
changes after the check.

Model Monitor performs an advisory local GPU/driver/total-memory check at startup.
An unsupported GPU produces a warning but **does not prevent the monitor opening**
or viewing saved traces. Its check assumes the default FP32 workload; the server's
check uses the actual precision, context size, and currently free memory.

Run **both Model Monitor and the inference server** to observe inference:

1. Download the Windows x64 ZIP from [GitHub Releases](https://github.com/glzbcrt/token-trail/releases)
   and extract the entire archive. Choose `token-trail-<version>-win-x64-with-model.zip`
   for the complete bundle, or `token-trail-<version>-win-x64-without-model.zip`
   if you already have the model. For the latter, prepare the model under
   `models\Qwen3-0.6B` in the extracted directory or adjust `--model-dir` below.
2. Launch `TokenTrail.ModelMonitor.exe` with Windows tracing permissions
   (usually **Run as administrator**) and click **Start live**. Start capture
   before launching the server to include model-loading events.
3. Open a separate PowerShell window in the extracted application directory and
   start the inference server using the bundled or separately prepared model:

   ```powershell
   .\token-trail.exe --model-dir .\models\Qwen3-0.6B --port 8080
   ```

4. Keep **both applications running**, then send requests to
   `http://127.0.0.1:8080` using the [notebook examples](docs/README.md#jupyter-notebook-examples)
   or the [HTTP API](docs/README.md#http-interface). Select a request in Model
   Monitor to inspect its events and outputs.

Model Monitor does not start the inference server or send requests for you.
Its release executable is self-contained and does not require a separate .NET
installation.

Development builds are available as the `token-trail-win-x64-with-model` and
`token-trail-win-x64-without-model` artifacts on
successful [Build and release workflow runs](https://github.com/glzbcrt/token-trail/actions/workflows/build-release.yml).

For model downloads, setup, building from source, API usage, notebooks, profiling,
and testing, see the [full documentation](docs/README.md).
