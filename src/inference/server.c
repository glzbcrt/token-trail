#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <wchar.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>

#include "civetweb.h"
#include "generation.h"
#include "text_heads.h"
#include "decisions.h"
#include "json_output.h"
#include "profiling.h"
#include "etw.h"
#include "windows_utf8.h"

/* CivetWeb accepts numeric settings as decimal strings. Expand the shared
   numeric constants before stringifying so bounds and options cannot drift. */
#define OPTION_STRING_VALUE(value) #value
#define OPTION_STRING(value) OPTION_STRING_VALUE(value)

static HANDLE stop_event;

static void *http_thread_initialized(const struct mg_context *context, int thread_type)
{
    (void)context;
    if (thread_type == 0) {
        (void)SetThreadDescription(GetCurrentThread(), L"main");
    } else if (thread_type == 1) {
        wchar_t name[32];
        swprintf_s(name, sizeof(name) / sizeof(name[0]), L"worker-%lu", GetCurrentThreadId());
        (void)SetThreadDescription(GetCurrentThread(), name);
    }
    return NULL;
}

static bool banner_pixel(char value)
{
    return value == '#' || value == '@';
}

static void banner_frame(const char *const *art, size_t rows, size_t width, int head, bool color)
{
    static const char *const palette[] = {
        "\x1b[38;2;80;177;207;48;2;80;177;207m",
        "\x1b[38;2;90;140;220;48;2;90;140;220m",
        "\x1b[38;2;195;115;205;48;2;195;115;205m",
        "\x1b[38;2;245;250;255;48;2;245;250;255m",
        "\x1b[0;37m", "\x1b[0;36m", "\x1b[0;97m", "\x1b[0;92m"
    };
    for (size_t row = 0; row < rows; ++row) {
        size_t length = strlen(art[row]);
        size_t previous_length = row > 0 ? strlen(art[row - 1]) : 0;
        int previous = -1;
        fputs("   ", stdout);
        for (size_t column = 0; column < width; ++column) {
            char value = column < length ? art[row][column] : ' ';
            bool highlight = head >= 0 && abs((int)column - head) <= 3;
            int shade = 4;
            if (banner_pixel(value)) {
                shade = value == '@' ? 2 : (int)(column * 3 / 62);
                if (shade > 2) { shade = 2; }
                if (highlight) { shade = 3; }
            } else if (value == ' ' && row > 0 && column > 0 &&
                       column - 1 < previous_length && banner_pixel(art[row - 1][column - 1])) {
                /* An offset silhouette leaves a thin ASCII outline behind the solid letters. */
                value = column - 1 < length && banner_pixel(art[row][column - 1]) ? '|' : '_';
            } else if (value == 'o') {
                shade = highlight ? 6 : 7;
                if (highlight) { value = '*'; }
            } else if (row >= rows - 2) {
                shade = highlight ? 6 : 5;
            }
            if (color && shade != previous) {
                fputs(palette[shade], stdout);
                previous = shade;
            }
            putchar(value);
        }
        if (color) { fputs("\x1b[0m", stdout); }
        putchar('\n');
    }
}

static void startup_banner(void)
{
    static const char *const wordmark[] = {
        "  Welcome to",
        "",
        "  #####  ###  #   # ##### #   #   ##### ####   ###  ### #             /@@@@@@@@@/|",
        "    #   #   # #  #  #     ##  #     #   #   # #   #  #  #            /@@@@@@@@@/ |",
        "    #   #   # # #   #     ##  #     #   #   # #   #  #  #            | o---o---| |",
        "    #   #   # ##    ####  # # #     #   ####  #####  #  #            |  \\ / \\  | /",
        "    #   #   # # #   #     #  ##     #   # #   #   #  #  #            |---o---o-|/",
        "    #   #   # #  #  #     #  ##     #   #  #  #   #  #  #            +---------+",
        "    #    ###  #   # ##### #   #     #   #   # #   # ### #####              [o]--[o]-->",
        "",
        "  [o]----[o]----[o]----[o]----[o]----[o]----[o]----[o]  >",
        "  TOKEN TRAIL  /  LOCAL INFERENCE, TOKEN BY TOKEN"
    };
    static const char *const compact[] = {
        "  [o]----[o]----[o]  >",
        "  TOKEN TRAIL",
        "  LOCAL INFERENCE"
    };
    HANDLE console = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode;
    CONSOLE_SCREEN_BUFFER_INFO info = {0};
    bool terminal = GetConsoleMode(console, &mode) != 0;
    bool measured = terminal && GetConsoleScreenBufferInfo(console, &info);
    int columns = measured ? info.srWindow.Right - info.srWindow.Left + 1 : 0;
    const char *no_color = getenv("NO_COLOR");
    const char *term = getenv("TERM");
    bool color = terminal && (no_color == NULL || *no_color == '\0') &&
        (term == NULL || strcmp(term, "dumb") != 0) &&
        SetConsoleMode(console, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
    const char *const *art = wordmark;
    size_t rows = sizeof(wordmark) / sizeof(wordmark[0]);
    size_t width = 0;
    for (size_t row = 0; row < rows; ++row) {
        size_t length = strlen(art[row]);
        if (length + 1 > width) { width = length + 1; }
    }
    /* Keep the large lettering at ordinary widths; only omit the side illustration. */
    if (measured && columns <= (int)width + 6) { width = 62; }
    if (measured && columns <= (int)width + 6) {
        art = compact;
        rows = sizeof(compact) / sizeof(compact[0]);
        width = strlen(compact[0]);
    }
    bool animate = color && measured && columns > (int)width + 6 &&
        info.srWindow.Bottom - info.srWindow.Top + 1 > (int)rows + 4;
    int frames = animate ? 20 : 1;
    putchar('\n');
    if (color) { fputs("\x1b[0;37m", stdout); }
    printf("  .-%*s-.\n", (int)width, "");
    if (color) { fputs("\x1b[0m", stdout); }
    for (int frame = 0; frame < frames; ++frame) {
        if (frame > 0) { printf("\x1b[%zuA\r", rows); }
        int head = animate && frame < frames - 1
            ? (int)(width + 12) * frame / (frames - 2) - 6 : -1;
        banner_frame(art, rows, width, head, color);
        fflush(stdout);
        if (animate && frame < frames - 1) { Sleep(35); }
    }
    if (color) { fputs("\x1b[0;37m", stdout); }
    printf("  '-%*s-'\n", (int)width, "");
    if (color) {
        fputs("\x1b[0m", stdout);
        fflush(stdout);
        SetConsoleMode(console, mode);
    }
    printf("\n          An educational language model inference server created by glzbcrt.\n\n");
    fflush(stdout);
}

static void request_log(const struct mg_connection *connection, LARGE_INTEGER started)
{
    LARGE_INTEGER finished, frequency;
    QueryPerformanceCounter(&finished);
    QueryPerformanceFrequency(&frequency);
    const struct mg_request_info *request = mg_get_request_info(connection);
    double milliseconds = (double)(finished.QuadPart - started.QuadPart) * 1000.0 /
        (double)frequency.QuadPart;
    SYSTEMTIME timestamp;
    GetSystemTime(&timestamp);
    printf("%04u-%02u-%02uT%02u:%02u:%02u.%03uZ %s %s %.3f ms\n",
           (unsigned int)timestamp.wYear, (unsigned int)timestamp.wMonth,
           (unsigned int)timestamp.wDay, (unsigned int)timestamp.wHour,
           (unsigned int)timestamp.wMinute, (unsigned int)timestamp.wSecond,
           (unsigned int)timestamp.wMilliseconds,
           request->request_method == NULL ? "UNKNOWN" : request->request_method,
           request->request_uri == NULL ? "-" : request->request_uri, milliseconds);
    fflush(stdout);
}

enum { SERVER_READY, SERVER_BUSY, SERVER_FAILED, SERVER_STOPPING };
typedef enum { CHAT_COMPLETION, CHAT_LOGITS, CHAT_KV_CACHE, TEXT_EMBEDDING, TEXT_SCORE, DECISIONS } InferenceOutput;

/* Process-lifetime resident model execution state. Atomic state admits only one
   request to the shared tokenizer/decoder; worker threads are not parallel decode. */
typedef struct {
    Tokenizer *tokenizer;
    GpuDecoder *decoder;
    int context_size;
    volatile LONG state;
    unsigned long long completion_id;
} Server;

/* Stack-owned cancellation context for one active request. The connection view
   is borrowed until its handler returns; disconnected distinguishes recovery
   from a numerical/CUDA failure that must permanently fail the server. */
typedef struct {
    Server *server;
    const struct mg_request_info *connection;
    bool disconnected;
} GenerationControl;

static int send_text(struct mg_connection *connection, int status, const char *json)
{
    size_t length = strlen(json);
    mg_disable_connection_keep_alive(connection);
    const char *allow = "";
    size_t sent = 0;
    if (status == 405) {
        const char *uri = mg_get_request_info(connection)->local_uri;
        allow = uri != NULL && strcmp(uri, "/health") == 0 ? "Allow: GET\r\n" : "Allow: POST\r\n";
    }
    int headers = mg_printf(connection,
                  "HTTP/1.1 %d %s\r\nContent-Type: application/json; charset=utf-8\r\n"
                  "Content-Length: %zu\r\nConnection: close\r\nCache-Control: no-store\r\n%s\r\n",
                  status, mg_get_response_code_text(connection, status), length, allow);
    if (headers > 0) {
        while (sent < length) {
            int written = mg_write(connection, json + sent, length - sent);
            if (written <= 0) { break; }
            sent += (size_t)written;
        }
    }
    engine_etw_http_response(sent, headers > 0 && sent == length);
    return status;
}

/* Serialize and send one response, consuming the owned JSON tree on every path. */
static int send_json(struct mg_connection *connection, int status, cJSON *value)
{
    char *text = value == NULL ? NULL : cJSON_PrintUnformatted(value);
    if (text == NULL) {
        status = send_text(connection, 500, "{\"error\":{\"message\":\"Cannot allocate response JSON.\","
                           "\"type\":\"server_error\",\"code\":\"allocation_failed\"}}");
    } else {
        status = send_text(connection, status, text);
    }
    cJSON_free(text);
    cJSON_Delete(value);
    return status;
}

static int send_error(struct mg_connection *connection, int status,
                      const char *type, const char *code, const char *message)
{
    cJSON *report = cJSON_CreateObject();
    cJSON *error = report == NULL ? NULL : cJSON_AddObjectToObject(report, "error");
    if (error == NULL || cJSON_AddStringToObject(error, "message", message) == NULL ||
        cJSON_AddStringToObject(error, "type", type) == NULL ||
        cJSON_AddStringToObject(error, "code", code) == NULL) {
        cJSON_Delete(report);
        report = NULL;
    }
    return send_json(connection, status, report);
}

static int protocol_error(struct mg_connection *connection, int status, const char *message)
{
    const struct mg_request_info *request = mg_get_request_info(connection);
    bool owner = engine_etw_http_begin(request->request_method, request->local_uri,
                                        request->content_length);
    LARGE_INTEGER started;
    QueryPerformanceCounter(&started);
    send_error(connection, status, status < 500 ? "invalid_request_error" : "server_error",
               "http_error", message == NULL ? "Invalid HTTP request." : message);
    if (owner) { engine_etw_http_end(status); }
    request_log(connection, started);
    return 0;
}

/* Inspect the process's exact loopback TCP tuple without consuming request data.
   An unavailable/racing OS snapshot is not sufficient evidence to cancel work. */
static bool peer_disconnected(const struct mg_request_info *connection)
{
    IN_ADDR remote;
    if (InetPtonA(AF_INET, connection->remote_addr, &remote) != 1) { return false; }
    DWORD bytes = 0;
    if (GetExtendedTcpTable(NULL, &bytes, FALSE, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0) !=
        ERROR_INSUFFICIENT_BUFFER) { return false; }
    MIB_TCPTABLE_OWNER_PID *table = malloc(bytes);
    if (table == NULL) { return false; }
    bool disconnected = false;
    if (GetExtendedTcpTable(table, &bytes, FALSE, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0) == NO_ERROR) {
        /* CivetWeb does not expose its socket. Match only this process's exact
           loopback connection; a failed/racing snapshot is not cancellation. */
        disconnected = true;
        DWORD process = GetCurrentProcessId();
        for (DWORD index = 0; index < table->dwNumEntries; ++index) {
            const MIB_TCPROW_OWNER_PID *row = &table->table[index];
            if (row->dwOwningPid == process && row->dwLocalAddr == htonl(INADDR_LOOPBACK) &&
                row->dwRemoteAddr == remote.S_un.S_addr &&
                ntohs((unsigned short)row->dwLocalPort) == connection->server_port &&
                ntohs((unsigned short)row->dwRemotePort) == connection->remote_port) {
                disconnected = row->dwState != MIB_TCP_STATE_ESTAB;
                break;
            }
        }
    }
    free(table);
    return disconnected;
}

/* Generation's safe-boundary callback: distinguish shutdown from peer loss so
   disconnects release the slot without poisoning an otherwise usable decoder. */
static bool generation_cancelled(void *context)
{
    GenerationControl *control = context;
    if (WaitForSingleObject(stop_event, 0) == WAIT_OBJECT_0) {
        /* The worker may observe Ctrl+C before the waiting main thread wakes.
           Cancellation is shutdown, not a fatal generation failure. */
        InterlockedCompareExchange(&control->server->state, SERVER_STOPPING, SERVER_BUSY);
        return true;
    }
    control->disconnected = peer_disconnected(control->connection);
    return control->disconnected;
}

static bool assistant_message(cJSON *message, const GenerationRequest *request,
                               const GenerationResult *result)
{
    bool only_whitespace = true;
    for (size_t index = 0; index < result->content_length; ++index) {
        if (strchr(" \t\r\n", result->content[index]) == NULL || result->content[index] == '\0') {
            only_whitespace = false;
            break;
        }
    }
    return cJSON_AddStringToObject(message, "role", "assistant") != NULL &&
        add_json(message, "content", result->tool_calls != NULL && only_whitespace ?
                 cJSON_CreateNull() : json_text(result->content, result->content_length)) &&
        (!request->enable_thinking ||
         add_json(message, "reasoning_content", json_text(result->reasoning, result->reasoning_length))) &&
        (result->tool_calls == NULL ||
         add_json(message, "tool_calls", cJSON_Duplicate(result->tool_calls, true)));
}

/* Adapt the native result to the chat-completion envelope, preserving actual
   usage/stop reason while adding request identity and creation time. */
static cJSON *completion_json(Server *server, const GenerationRequest *request,
                             const GenerationResult *result)
{
    cJSON *report = cJSON_CreateObject();
    cJSON *choices = report == NULL ? NULL : cJSON_AddArrayToObject(report, "choices");
    cJSON *choice = cJSON_CreateObject();
    if (choices == NULL || choice == NULL || !cJSON_AddItemToArray(choices, choice)) {
        cJSON_Delete(choice);
        cJSON_Delete(report);
        return NULL;
    }
    cJSON *message = cJSON_AddObjectToObject(choice, "message");
    cJSON *usage = cJSON_AddObjectToObject(report, "usage");
    cJSON *prompt = cJSON_AddObjectToObject(report, "prompt");
    char identifier[80];
    snprintf(identifier, sizeof(identifier), "chatcmpl-%lu-%llu",
             GetCurrentProcessId(), ++server->completion_id);
    if (message == NULL || usage == NULL || prompt == NULL ||
        !add_json(prompt, "text", json_text(request->prompt_text, request->prompt_length)) ||
        cJSON_AddStringToObject(report, "id", identifier) == NULL ||
        cJSON_AddStringToObject(report, "object", "chat.completion") == NULL ||
        cJSON_AddNumberToObject(report, "created", (double)time(NULL)) == NULL ||
        cJSON_AddStringToObject(report, "model", MODEL_ID) == NULL ||
        cJSON_AddNumberToObject(report, "seed", sampler_seed(request->sampler)) == NULL ||
        cJSON_AddNumberToObject(choice, "index", 0) == NULL ||
        !assistant_message(message, request, result) ||
        cJSON_AddStringToObject(choice, "finish_reason", result->finish_reason) == NULL ||
        cJSON_AddNumberToObject(usage, "prompt_tokens", request->prompt_count) == NULL ||
        cJSON_AddNumberToObject(usage, "completion_tokens", result->count) == NULL ||
        cJSON_AddNumberToObject(usage, "reasoning_tokens", result->reasoning_tokens) == NULL ||
        cJSON_AddNumberToObject(usage, "total_tokens", request->prompt_count + result->count) == NULL) {
        cJSON_Delete(report);
        return NULL;
    }
    return report;
}

/* Like add_json, consume the child on both successful transfer and failure. */
static bool append_json(cJSON *array, cJSON *item)
{
    if (item != NULL && cJSON_AddItemToArray(array, item)) { return true; }
    cJSON_Delete(item);
    return false;
}

/* Preserve exact byte fragments alongside their standalone lossy UTF-8 view.
   Reserved model-only IDs have no text/bytes, rather than an invented spelling. */
static cJSON *token_json(Tokenizer *tokenizer, int id, bool selected)
{
    const unsigned char *bytes;
    size_t length;
    bool present = tokenizer_token_bytes(tokenizer, id, &bytes, &length);
    char *text = NULL;
    size_t text_length = 0;
    char error[MODEL_ERROR_CAPACITY];
    if (present && !tokenizer_decode(tokenizer, &id, 1, false, &text, &text_length, error)) {
        return NULL;
    }
    cJSON *token = cJSON_CreateObject();
    cJSON *octets = present ? cJSON_CreateArray() : cJSON_CreateNull();
    bool created = token != NULL &&
        cJSON_AddNumberToObject(token, selected ? "selected_token_id" : "token_id", id) != NULL &&
        add_json(token, selected ? "selected_token_text" : "token_text",
                 present ? json_text(text, text_length) : cJSON_CreateNull());
    free(text);
    if (!created) {
        cJSON_Delete(octets);
        cJSON_Delete(token);
        return NULL;
    }
    if (!add_json(token, "token_bytes", octets)) {
        cJSON_Delete(token);
        return NULL;
    }
    for (size_t index = 0; index < length; ++index) {
        if (!append_json(octets, cJSON_CreateNumber(bytes[index]))) {
            cJSON_Delete(token);
            return NULL;
        }
    }
    return token;
}

static cJSON *position_json(Tokenizer *tokenizer, int id, bool selected,
                            int position, const TokenLogits *row)
{
    cJSON *token = token_json(tokenizer, id, selected);
    if (token == NULL ||
        cJSON_AddNumberToObject(token, "position", position) == NULL ||
        cJSON_AddNumberToObject(token, "prediction_position", position + (selected ? 0 : 1)) == NULL) {
        cJSON_Delete(token);
        return NULL;
    }
    if (row == NULL) { return token; }
    cJSON *logits = cJSON_AddArrayToObject(token, "logits");
    if (logits == NULL) {
        cJSON_Delete(token);
        return NULL;
    }
    for (int index = 0; index < GENERATION_LOGITS_TOP_COUNT; ++index) {
        const LogitCandidate *candidate = &row->candidates[index];
        cJSON *value = token_json(tokenizer, candidate->token_id, false);
        if (value == NULL ||
            cJSON_AddNumberToObject(value, "logit_raw_value", candidate->logit) == NULL ||
            cJSON_AddNumberToObject(value, "probability", candidate->probability) == NULL) {
            cJSON_Delete(value);
            cJSON_Delete(token);
            return NULL;
        }
        if (!append_json(logits, value)) {
            cJSON_Delete(token);
            return NULL;
        }
    }
    return token;
}

/* Serialize append-only deltas, never full repeated prefixes or unused cache
   capacity. Each flat tensor follows the four explicit selected axes. */
static cJSON *kv_json(const GenerationRequest *request, const GenerationResult *result)
{
    const KvCacheSelection *selection = &request->kv.selection;
    size_t stride = (size_t)selection->layer_count * selection->head_count * MODEL_HEAD_DIMENSION;
    cJSON *cache = cJSON_CreateObject();
    cJSON *snapshots = cache == NULL ? NULL : cJSON_AddArrayToObject(cache, "snapshots");
    const char *layout[] = {"token", "layer", "kv_head", "dimension"};
    if (snapshots == NULL ||
        cJSON_AddNumberToObject(cache, "schema_version", 1) == NULL ||
        cJSON_AddStringToObject(cache, "dtype", "FP32") == NULL ||
        !add_json(cache, "layout", cJSON_CreateStringArray(layout, 4)) ||
        !add_json(cache, "layers", cJSON_CreateIntArray(selection->layers, selection->layer_count)) ||
        !add_json(cache, "kv_heads", cJSON_CreateIntArray(selection->heads, selection->head_count)) ||
        cJSON_AddNumberToObject(cache, "model_layers", MODEL_LAYER_COUNT) == NULL ||
        cJSON_AddNumberToObject(cache, "model_kv_heads", MODEL_KV_HEAD_COUNT) == NULL ||
        cJSON_AddNumberToObject(cache, "model_query_heads", MODEL_QUERY_HEAD_COUNT) == NULL ||
        cJSON_AddNumberToObject(cache, "head_dimension", MODEL_HEAD_DIMENSION) == NULL ||
        cJSON_AddStringToObject(cache, "key_representation", "post_qk_norm_rope") == NULL ||
        cJSON_AddStringToObject(cache, "value_representation", "value_projection") == NULL ||
        cJSON_AddStringToObject(cache, "capture", request->kv.decode ? "prefill_and_decode" : "prefill") == NULL ||
        cJSON_AddNumberToObject(cache, "raw_byte_limit", KV_INSPECTION_RAW_BYTE_LIMIT) == NULL ||
        cJSON_AddNumberToObject(cache, "estimated_raw_bytes", (double)request->kv.raw_bytes) == NULL ||
        cJSON_AddNumberToObject(cache, "captured_raw_bytes", (double)((size_t)result->kv_count * stride * 2 * sizeof(float))) == NULL ||
        cJSON_AddNumberToObject(cache, "final_cache_length", request->prompt_count + result->count - 1) == NULL) {
        cJSON_Delete(cache);
        return NULL;
    }
    for (int first = 0, step = 0; first < result->kv_count; ++step) {
        int count = first == 0 ? request->prompt_count : 1;
        size_t offset = (size_t)first * stride;
        cJSON *snapshot = cJSON_CreateObject();
        if (snapshot == NULL ||
            cJSON_AddStringToObject(snapshot, "phase", first == 0 ? "prefill" : "decode") == NULL ||
            cJSON_AddNumberToObject(snapshot, "before_generation_step", step) == NULL ||
            cJSON_AddNumberToObject(snapshot, "start_position", first) == NULL ||
            cJSON_AddNumberToObject(snapshot, "token_count", count) == NULL ||
            cJSON_AddNumberToObject(snapshot, "cache_length", first + count) == NULL ||
            !add_json(snapshot, "keys", cJSON_CreateFloatArray(result->kv_keys + offset, (int)((size_t)count * stride))) ||
            !add_json(snapshot, "values", cJSON_CreateFloatArray(result->kv_values + offset, (int)((size_t)count * stride)))) {
            cJSON_Delete(snapshot);
            cJSON_Delete(cache);
            return NULL;
        }
        if (!append_json(snapshots, snapshot)) {
            cJSON_Delete(cache);
            return NULL;
        }
        first += count;
    }
    return cache;
}

static cJSON *inspection_json(Tokenizer *tokenizer, const GenerationRequest *request,
                              const GenerationResult *result)
{
    cJSON *report = cJSON_CreateObject();
    cJSON *prompt = report == NULL ? NULL : cJSON_AddObjectToObject(report, "prompt");
    cJSON *response = report == NULL ? NULL : cJSON_AddObjectToObject(report, "response");
    cJSON *usage = report == NULL ? NULL : cJSON_AddObjectToObject(report, "usage");
    cJSON *sampling = report == NULL ? NULL : cJSON_AddObjectToObject(report, "sampling");
    cJSON *prompt_tokens = prompt == NULL ? NULL : cJSON_AddArrayToObject(prompt, "tokens");
    cJSON *response_tokens = response == NULL ? NULL : cJSON_AddArrayToObject(response, "tokens");
    cJSON *message = response == NULL ? NULL : cJSON_AddObjectToObject(response, "message");
    if (prompt_tokens == NULL || response_tokens == NULL || usage == NULL || sampling == NULL ||
        message == NULL || !assistant_message(message, request, result) ||
        !add_json(prompt, "text", json_text(request->prompt_text, request->prompt_length)) ||
        !add_json(response, "text", json_text(result->raw_content, result->raw_content_length)) ||
        cJSON_AddStringToObject(report, "model", MODEL_ID) == NULL ||
        cJSON_AddNumberToObject(report, "seed", sampler_seed(request->sampler)) == NULL ||
        cJSON_AddNumberToObject(report, "max_tokens", request->max_tokens) == NULL ||
        (request->max_reasoning_tokens >= 0 &&
         cJSON_AddNumberToObject(report, "max_reasoning_tokens", request->max_reasoning_tokens) == NULL) ||
        cJSON_AddBoolToObject(report, "enable_thinking", request->enable_thinking) == NULL ||
        cJSON_AddNumberToObject(sampling, "temperature", request->sampling.temperature) == NULL ||
        cJSON_AddNumberToObject(sampling, "top_k", request->sampling.top_k) == NULL ||
        cJSON_AddNumberToObject(sampling, "top_p", request->sampling.top_p) == NULL ||
        cJSON_AddStringToObject(report, "finish_reason", result->finish_reason) == NULL ||
        cJSON_AddNumberToObject(usage, "prompt_tokens", request->prompt_count) == NULL ||
        cJSON_AddNumberToObject(usage, "completion_tokens", result->count) == NULL ||
        cJSON_AddNumberToObject(usage, "reasoning_tokens", result->reasoning_tokens) == NULL ||
        cJSON_AddNumberToObject(usage, "total_tokens", request->prompt_count + result->count) == NULL) {
        cJSON_Delete(report);
        return NULL;
    }
    if (request->kv.enabled && !add_json(report, "cache", kv_json(request, result))) {
        cJSON_Delete(report);
        return NULL;
    }
    for (int index = 0; index < request->prompt_count; ++index) {
        if (!append_json(prompt_tokens, position_json(tokenizer, request->prompt_ids[index], false,
                         index, request->inspect_logits ? &result->prompt_logits[index] : NULL))) {
            cJSON_Delete(report);
            return NULL;
        }
    }
    for (int index = 0; index < result->count; ++index) {
        if (!append_json(response_tokens, position_json(tokenizer, result->token_ids[index], true,
                         request->prompt_count + index,
                         request->inspect_logits ? &result->output_logits[index] : NULL))) {
            cJSON_Delete(report);
            return NULL;
        }
    }
    return report;
}

static cJSON *text_head_json(const TextHeadRequest *request, const TextHeadResult *result, TextHead kind)
{
    bool embedding = kind == TEXT_HEAD_EMBEDDING;
    cJSON *report = cJSON_CreateObject();
    cJSON *head = cJSON_AddObjectToObject(report, "head");
    cJSON *usage = cJSON_AddObjectToObject(report, "usage");
    if (head == NULL || usage == NULL ||
        cJSON_AddStringToObject(report, "object", embedding ? "list" : "score") == NULL ||
        cJSON_AddStringToObject(report, "model", MODEL_ID) == NULL ||
        cJSON_AddBoolToObject(report, "experimental", true) == NULL ||
        cJSON_AddNumberToObject(usage, "prompt_tokens", request->count) == NULL ||
        cJSON_AddNumberToObject(usage, "total_tokens", request->count) == NULL ||
        cJSON_AddStringToObject(head, "name", embedding ? "last_token_l2" : "linear_demo") == NULL ||
        cJSON_AddStringToObject(head, "source", "final_rms_norm") == NULL ||
        cJSON_AddStringToObject(head, "pooling", "last_token") == NULL ||
        cJSON_AddStringToObject(head, "normalization", embedding ? "l2" : "none") == NULL ||
        cJSON_AddNumberToObject(head, "input_dimensions", MODEL_HIDDEN_SIZE) == NULL ||
        cJSON_AddNumberToObject(head, "output_dimensions", embedding ? MODEL_HIDDEN_SIZE : 1) == NULL ||
        cJSON_AddNumberToObject(head, "token_index", request->count - 1) == NULL ||
        cJSON_AddNumberToObject(head, "token_id", request->token_ids[request->count - 1]) == NULL ||
        cJSON_AddNumberToObject(head, "source_l2_norm", result->source_l2_norm) == NULL ||
        cJSON_AddBoolToObject(head, "trained", false) == NULL ||
        cJSON_AddStringToObject(head, "warning", embedding ?
            "Base generation model; not trained for semantic retrieval." :
            "Untrained demo head; score is not a quality judgment or probability.") == NULL) {
        goto invalid;
    }
    if (embedding) {
        cJSON *data = cJSON_AddArrayToObject(report, "data");
        cJSON *item = cJSON_CreateObject();
        if (!cJSON_AddItemToArray(data, item)) {
            cJSON_Delete(item);
            goto invalid;
        }
        if (cJSON_AddStringToObject(item, "object", "embedding") == NULL ||
            cJSON_AddNumberToObject(item, "index", 0) == NULL ||
            !add_json(item, "embedding", cJSON_CreateDoubleArray(result->embedding, MODEL_HIDDEN_SIZE))) {
            goto invalid;
        }
    } else if (cJSON_AddNumberToObject(report, "score", result->score) == NULL ||
               cJSON_AddStringToObject(head, "weight_initialization", "splitmix64_uniform_f32") == NULL ||
               cJSON_AddNumberToObject(head, "initialization_seed", (double)TEXT_HEAD_DEMO_SEED) == NULL ||
               cJSON_AddNumberToObject(head, "bias", 0) == NULL) {
        goto invalid;
    }
    return report;

invalid:
    cJSON_Delete(report);
    return NULL;
}

/* Own the admitted request from bounded body read through shared inference and
   response. Reject overlaps immediately and release request resources/the slot
   on every exit; only execution failure makes the server permanently failed. */
static int inference_request(struct mg_connection *connection, Server *server, InferenceOutput output)
{
    /* Acquire before reading/formatting: no other worker may touch the tokenizer,
       sampler or resident decoder, and an overlap never waits for this request. */
    LONG previous = InterlockedCompareExchange(&server->state, SERVER_BUSY, SERVER_READY);
    if (previous != SERVER_READY) {
        return send_error(connection, 503, "server_error",
                          previous == SERVER_BUSY ? "server_busy" : "server_unavailable",
                          previous == SERVER_BUSY ? "One inference is already active; no request queue."
                                                  : "Server failed or is stopping; restart required.");
    }
    int status = 400;
    GenerationRequest request = {0};
    GenerationResult result = {0};
    TextHeadRequest text_request = {0};
    DecisionRequest decision_request = {0};
    cJSON *response = NULL;
    char error[MODEL_ERROR_CAPACITY];
    char *body = NULL;
    const struct mg_request_info *information = mg_get_request_info(connection);
    GenerationControl control = {server, information, false};
    const char *content_type = mg_get_header(connection, "Content-Type");
    if (content_type == NULL || _strnicmp(content_type, "application/json", 16) != 0 ||
        (content_type[16] != '\0' && content_type[16] != ';')) {
        status = send_error(connection, 415, "invalid_request_error", "unsupported_media_type",
                            "Content-Type must be application/json.");
        goto cleanup;
    }
    if (information->content_length > SERVER_BODY_BYTE_LIMIT) {
        status = send_error(connection, 413, "invalid_request_error", "body_too_large",
                            "Request body exceeds 1 MiB.");
        goto cleanup;
    }
    if (information->content_length < 0 && mg_get_header(connection, "Transfer-Encoding") == NULL) {
        status = send_error(connection, 411, "invalid_request_error", "length_required",
                            "Provide Content-Length or chunked transfer encoding.");
        goto cleanup;
    }
    const char *expect = mg_get_header(connection, "Expect");
    if (expect != NULL) {
        if (_stricmp(expect, "100-continue") != 0) {
            status = send_error(connection, 417, "invalid_request_error", "unsupported_expectation",
                                "Only Expect: 100-continue is supported.");
            goto cleanup;
        }
        mg_printf(connection, "HTTP/1.1 100 Continue\r\n\r\n");
    }
    body = malloc(SERVER_BODY_BYTE_LIMIT + 2);
    if (body == NULL) {
        status = send_error(connection, 500, "server_error", "allocation_failed",
                            "Cannot allocate request body.");
        goto cleanup;
    }
    size_t length = 0;
    ULONGLONG started = GetTickCount64();
    for (;;) {
        if (GetTickCount64() - started >= SERVER_REQUEST_TIMEOUT_MS) {
            status = send_error(connection, 408, "invalid_request_error", "request_timeout",
                                "Request body read timed out.");
            goto cleanup;
        }
        int received = mg_read(connection, body + length, SERVER_BODY_BYTE_LIMIT + 1 - length);
        if (received < 0) {
            bool timed_out = received == MG_READ_TIMEOUT ||
                GetTickCount64() - started >= SERVER_REQUEST_TIMEOUT_MS;
            status = send_error(connection, timed_out ? 408 : 400, "invalid_request_error",
                                timed_out ? "request_timeout" : "incomplete_body",
                                timed_out ? "Request body read timed out."
                                          : "Request body ended or failed before completion.");
            goto cleanup;
        }
        engine_etw_http_read((size_t)received);
        length += (size_t)received;
        if (length > SERVER_BODY_BYTE_LIMIT) {
            status = send_error(connection, 413, "invalid_request_error", "body_too_large",
                                "Request body exceeds 1 MiB.");
            goto cleanup;
        }
        if (received == 0 || (information->content_length >= 0 &&
                             length == (size_t)information->content_length)) { break; }
    }
    if (information->content_length >= 0 && length != (size_t)information->content_length) {
        status = send_error(connection, 400, "invalid_request_error", "incomplete_body",
                            "Request body ended before Content-Length.");
        goto cleanup;
    }
    body[length] = '\0';
    if (output == DECISIONS) {
        DecisionResult decision_result = {0};
        if (!decision_request_parse(server->tokenizer, server->context_size, body, length, &decision_request, error)) {
            status = send_error(connection, 400, "invalid_request_error", "invalid_request", error);
            goto cleanup;
        }
        if (!decision_run(server->decoder, server->tokenizer, &decision_request,
                           generation_cancelled, &control, &decision_result, error)) {
            if (decision_result.cancelled) {
                status = control.disconnected ? 499 :
                    send_error(connection, 503, "server_error", "server_unavailable", "Server is stopping.");
            } else {
                InterlockedCompareExchange(&server->state, SERVER_FAILED, SERVER_BUSY);
                status = send_error(connection, 500, "server_error", "inference_failed", error);
            }
            goto cleanup;
        }
        response = decision_result_json(&decision_request, &decision_result);
        status = 200;
        goto cleanup;
    }
    if (output == TEXT_EMBEDDING || output == TEXT_SCORE) {
        TextHead kind = output == TEXT_EMBEDDING ? TEXT_HEAD_EMBEDDING : TEXT_HEAD_SCORE;
        TextHeadResult text_result = {0};
        if (!text_head_request_parse(server->tokenizer, server->context_size, body, length,
                                     &text_request, error)) {
            status = send_error(connection, 400, "invalid_request_error", "invalid_request", error);
            goto cleanup;
        }
        if (generation_cancelled(&control)) {
            status = control.disconnected ? 499 :
                send_error(connection, 503, "server_error", "server_unavailable", "Server is stopping.");
            goto cleanup;
        }
        if (!text_head_run(server->decoder, server->tokenizer, &text_request, kind, &text_result, error)) {
            InterlockedCompareExchange(&server->state, SERVER_FAILED, SERVER_BUSY);
            status = send_error(connection, 500, "server_error", "inference_failed", error);
            goto cleanup;
        }
        if (generation_cancelled(&control)) {
            status = control.disconnected ? 499 :
                send_error(connection, 503, "server_error", "server_unavailable", "Server is stopping.");
            goto cleanup;
        }
        response = text_head_json(&text_request, &text_result, kind);
        status = 200;
        goto cleanup;
    }
    bool parsed = output == CHAT_KV_CACHE ?
        generation_request_parse_kv(server->tokenizer, server->context_size, body, length, &request, error) :
        generation_request_parse(server->tokenizer, server->context_size, body, length, &request, error);
    if (!parsed) {
        status = send_error(connection, 400, "invalid_request_error", "invalid_request", error);
        goto cleanup;
    }
    request.cancelled = generation_cancelled;
    request.cancellation_context = &control;
    request.inspect_logits = output == CHAT_LOGITS;
    if (!generation_run_cached(server->decoder, server->tokenizer, &request, false, &result, error)) {
        if (control.disconnected) {
            /* The client is gone; release the slot without failing the decoder
               or trying to deliver an HTTP response on its closed connection. */
            status = 499;
            goto cleanup;
        }
        InterlockedCompareExchange(&server->state, SERVER_FAILED, SERVER_BUSY);
        status = send_error(connection, 500, "server_error", "generation_failed", error);
        goto cleanup;
    }
    response = output == CHAT_COMPLETION ? completion_json(server, &request, &result)
                                         : inspection_json(server->tokenizer, &request, &result);
    status = 200;

cleanup:
    generation_result_free(&result);
    generation_request_free(&request);
    text_head_request_free(&text_request);
    decision_request_free(&decision_request);
    free(body);
    InterlockedCompareExchange(&server->state, SERVER_READY, SERVER_BUSY);
    /* A completed response owns its data; do not make a follow-up tool request
       race cleanup after observing HTTP 200. */
    return status == 200 ? send_json(connection, 200, response) : status;
}

/* Route health, chat and text heads, enforce their methods, and report
   health from resident execution state rather than mere listener availability. */
static int route_request(struct mg_connection *connection)
{
    const struct mg_request_info *request = mg_get_request_info(connection);
    Server *server = request->user_data;
    bool health = request->local_uri != NULL && strcmp(request->local_uri, "/health") == 0;
    bool chat = request->local_uri != NULL && strcmp(request->local_uri, "/v1/chat/completions") == 0;
    bool inspect = request->local_uri != NULL && strcmp(request->local_uri, "/v1/chat/logits") == 0;
    bool kv = request->local_uri != NULL && strcmp(request->local_uri, "/v1/chat/kv-cache") == 0;
    bool embedding = request->local_uri != NULL && strcmp(request->local_uri, "/v1/embeddings") == 0;
    bool score = request->local_uri != NULL && strcmp(request->local_uri, "/v1/score") == 0;
    bool decisions = request->local_uri != NULL && strcmp(request->local_uri, "/v1/decisions") == 0;
    if (!health && !chat && !inspect && !kv && !embedding && !score && !decisions) {
        return send_error(connection, 404, "invalid_request_error", "not_found", "Unknown endpoint.");
    }
    if (strcmp(request->request_method, health ? "GET" : "POST") != 0) {
        return send_error(connection, 405, "invalid_request_error", "method_not_allowed",
                          "Unsupported method for this endpoint.");
    }
    if (health) {
        LONG state = InterlockedCompareExchange(&server->state, SERVER_READY, SERVER_READY);
        if (state == SERVER_FAILED || state == SERVER_STOPPING) {
            return send_error(connection, 503, "server_error", "server_unavailable",
                              "Server failed or is stopping; restart required.");
        }
        cJSON *report = cJSON_CreateObject();
        if (report != NULL && (cJSON_AddStringToObject(report, "status", "ok") == NULL ||
            cJSON_AddStringToObject(report, "model", MODEL_ID) == NULL)) {
            cJSON_Delete(report);
            report = NULL;
        }
        return send_json(connection, 200, report);
    }
    return inference_request(connection, server, decisions ? DECISIONS : embedding ? TEXT_EMBEDDING : score ? TEXT_SCORE :
                             kv ? CHAT_KV_CACHE : inspect ? CHAT_LOGITS : CHAT_COMPLETION);
}

static int http_request(struct mg_connection *connection)
{
    const struct mg_request_info *request = mg_get_request_info(connection);
    bool owner = engine_etw_http_begin(request->request_method, request->local_uri,
                                        request->content_length);
    LARGE_INTEGER started;
    QueryPerformanceCounter(&started);
    int status = route_request(connection);
    if (owner) { engine_etw_http_end(status); }
    request_log(connection, started);
    return status;
}

static BOOL WINAPI console_control(DWORD control)
{
    if (control == CTRL_C_EVENT || control == CTRL_BREAK_EVENT || control == CTRL_CLOSE_EVENT) {
        SetEvent(stop_event);
        return TRUE;
    }
    return FALSE;
}

static int http_log(const struct mg_connection *connection, const char *message)
{
    (void)connection;
    fprintf(stderr, "HTTP: %s\n", message);
    return 1;
}

typedef struct {
    const char *model_directory;
    unsigned int port;
    int context_size;
} ServerOptions;

static bool argument_number(const char *text, unsigned int maximum, unsigned int *value)
{
    *value = 0;
    if (*text == '\0') { return false; }
    for (; *text != '\0'; ++text) {
        if (*text < '0' || *text > '9' || *value > (maximum - (*text - '0')) / 10u) {
            return false;
        }
        *value = *value * 10u + (unsigned int)(*text - '0');
    }
    return true;
}

static bool server_arguments(int argc, char **argv, ServerOptions *options)
{
    memset(options, 0, sizeof(*options));
    options->port = SERVER_DEFAULT_PORT;
    options->context_size = SERVER_DEFAULT_CONTEXT_SIZE;
    if (argc < 3 || argc > 7 || argc % 2 == 0) { return false; }
    unsigned int seen = 0;
    for (int index = 1; index < argc; index += 2) {
        int field = strcmp(argv[index], "--model-dir") == 0 ? 0 :
            strcmp(argv[index], "--port") == 0 ? 1 :
            strcmp(argv[index], "--context-size") == 0 ? 2 : 3;
        if (field == 3 || (seen & (1u << field)) != 0) { return false; }
        seen |= 1u << field;
        const char *value = argv[index + 1];
        unsigned int number;
        if (field == 0) {
            if (*value == '\0') { return false; }
            options->model_directory = value;
        } else if (field == 1) {
            if (!argument_number(value, SERVER_MAX_PORT, &options->port)) { return false; }
        } else {
            if (!argument_number(value, MODEL_POSITION_LIMIT, &number) || number == 0) { return false; }
            options->context_size = (int)number;
        }
    }
    return options->model_directory != NULL;
}

static int invalid_arguments(void)
{
    fprintf(stderr, "Invalid server arguments: token-trail --model-dir DIRECTORY [--port 0..65535] "
            "[--context-size 1..%d] (default %d tokens).\n",
            MODEL_POSITION_LIMIT, SERVER_DEFAULT_CONTEXT_SIZE);
    return EXIT_FAILURE;
}

/* Load the resident decoder before opening the loopback listener. On shutdown,
   join HTTP workers before releasing any model, tokenizer, or GPU resources. */
static int server_main(int argc, char **argv)
{
    ServerOptions arguments;
    if (!server_arguments(argc, argv, &arguments)) { return invalid_arguments(); }
    startup_banner();
    printf("Context size: %d tokens (prompt + output).\n\n", arguments.context_size);
    char error[MODEL_ERROR_CAPACITY] = "Cannot initialize server shutdown handling.";
    Tokenizer *tokenizer = NULL;
    Model *model = NULL;
    GpuDecoder *decoder = NULL;
    Server server = {0};
    struct mg_context *http = NULL;
    struct mg_callbacks callbacks = {0};
    struct mg_server_port listening = {0};
    char address[32];
    bool success = false;
    bool library_initialized = false;
    stop_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (stop_event == NULL || !SetConsoleCtrlHandler(console_control, TRUE)) { goto cleanup; }
    /* A listening socket must never advertise readiness for a metadata-only
       model: all resident weights, caches and GPU workspaces are opened first. */
    if (!tokenizer_open(arguments.model_directory, &tokenizer, error) ||
        !model_open(arguments.model_directory, &model, error)) { goto cleanup; }
    profiling_begin("model.load");
    bool loaded = gpu_decoder_open(model, arguments.context_size, &decoder, error);
    if (!loaded) { profiling_mark("model.load.failed"); }
    profiling_end();
    if (!loaded) { goto cleanup; }
    if (WaitForSingleObject(stop_event, 0) == WAIT_OBJECT_0) {
        success = true;
        goto cleanup;
    }
    snprintf(address, sizeof(address), "127.0.0.1:%u", arguments.port);
    const char *options[] = {
        "listening_ports", address, "num_threads", OPTION_STRING(SERVER_WORKER_COUNT),
        "request_timeout_ms", OPTION_STRING(SERVER_REQUEST_TIMEOUT_MS),
        "max_request_size", OPTION_STRING(SERVER_HEADER_BYTE_LIMIT),
        "enable_keep_alive", "no", NULL,
    };
    callbacks.log_message = http_log;
    callbacks.begin_request = http_request;
    callbacks.http_error = protocol_error;
    callbacks.init_thread = http_thread_initialized;
    server.tokenizer = tokenizer;
    server.decoder = decoder;
    server.context_size = arguments.context_size;
    mg_init_library(0);
    library_initialized = true;
    http = mg_start(&callbacks, &server, options);
    if (http == NULL || mg_get_server_ports(http, 1, &listening) != 1) {
        snprintf(error, sizeof(error), "Cannot start HTTP listener at %s.", address);
        goto cleanup;
    }
    printf("Model loaded successfully. Ready to accept requests.\n"
           "Listening on http://127.0.0.1:%d\n\n"
           "Available endpoints:\n"
           "  GET  /health                Server health\n"
           "  POST /v1/chat/completions   Assistant answers and optional reasoning\n"
           "  POST /v1/chat/logits        Tokens, top-20 logits and probabilities\n"
           "  POST /v1/chat/kv-cache      Request-scoped key/value cache capture\n"
           "  POST /v1/embeddings         Experimental last-token text embedding\n"
           "  POST /v1/score              Untrained demo scalar head\n"
           "  POST /v1/decisions          Experimental constrained decision scoring\n\n",
           listening.port);
    fflush(stdout);
    WaitForSingleObject(stop_event, INFINITE);
    success = InterlockedExchange(&server.state, SERVER_STOPPING) != SERVER_FAILED;
    if (!success) { snprintf(error, sizeof(error), "Server stopped after a generation failure."); }

cleanup:
    if (http != NULL) { mg_stop(http); }
    if (library_initialized) { mg_exit_library(); }
    char cleanup_error[MODEL_ERROR_CAPACITY];
    if (!gpu_decoder_close(decoder, success ? error : cleanup_error)) { success = false; }
    model_close(model);
    tokenizer_close(tokenizer);
    if (stop_event != NULL) {
        SetConsoleCtrlHandler(console_control, FALSE);
        CloseHandle(stop_event);
        stop_event = NULL;
    }
    if (!success) { fprintf(stderr, "%s\n", error); }
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}

int wmain(int argc, wchar_t **wide)
{
    if (argc < 3 || argc > 7 || argc % 2 == 0) { return invalid_arguments(); }
    char *argv[7] = {0};
    bool valid = true;
    for (int index = 0; index < argc; ++index) {
        argv[index] = utf8_argument(wide[index]);
        if (argv[index] == NULL) { valid = false; }
    }
    engine_etw_initialize();
    int status = valid ? server_main(argc, argv) : EXIT_FAILURE;
    engine_etw_shutdown();
    if (!valid) { fprintf(stderr, "Cannot convert server arguments to UTF-8.\n"); }
    for (int index = 0; index < argc; ++index) { free(argv[index]); }
    return status;
}
