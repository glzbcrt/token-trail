#include <windows.h>
#include <evntrace.h>
#include <evntprov.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include "etw.h"
#include "windows_utf8.h"

__declspec(dllexport) unsigned long fixture_native_path(const wchar_t *path, char *output, size_t capacity)
{
    FILE *file = _wfopen(path, L"rb");
    if (file == NULL) { return ERROR_FILE_NOT_FOUND; }
    char *native = utf8_native_file_path(file);
    fclose(file);
    if (native == NULL) { return ERROR_INVALID_DATA; }
    ULONG status = strcpy_s(output, capacity, native) == 0 ? ERROR_SUCCESS : ERROR_INSUFFICIENT_BUFFER;
    free(native);
    return status;
}

static ULONG file_name_event(REGHANDLE provider, USHORT id, ULONG_PTR key, const wchar_t *path)
{
    EVENT_DESCRIPTOR descriptor = {0};
    EVENT_DATA_DESCRIPTOR data[2];
    descriptor.Id = id;
    descriptor.Level = 4;
    descriptor.Keyword = 0x10;
    EventDataDescCreate(&data[0], &key, sizeof(key));
    EventDataDescCreate(&data[1], path, (ULONG)((wcslen(path) + 1) * sizeof(wchar_t)));
    return EventWrite(provider, &descriptor, 2, data);
}

static ULONG file_open_event(REGHANDLE provider, ULONG_PTR object, const wchar_t *path)
{
    EVENT_DESCRIPTOR descriptor = {0};
    EVENT_DATA_DESCRIPTOR data[7];
    ULONG_PTR irp = 1;
    ULONG thread = GetCurrentThreadId(), options = 0, attributes = 0, share = 1;
    descriptor.Id = 12;
    descriptor.Version = 1;
    descriptor.Level = 4;
    descriptor.Keyword = 0xA0;
    EventDataDescCreate(&data[0], &irp, sizeof(irp));
    EventDataDescCreate(&data[1], &object, sizeof(object));
    EventDataDescCreate(&data[2], &thread, sizeof(thread));
    EventDataDescCreate(&data[3], &options, sizeof(options));
    EventDataDescCreate(&data[4], &attributes, sizeof(attributes));
    EventDataDescCreate(&data[5], &share, sizeof(share));
    EventDataDescCreate(&data[6], path, (ULONG)((wcslen(path) + 1) * sizeof(wchar_t)));
    return EventWrite(provider, &descriptor, 7, data);
}

static ULONG file_read_event(REGHANDLE provider, USHORT id, UCHAR version, ULONG_PTR object,
    ULONG_PTR key, ULONGLONG offset, ULONG size, ULONG thread)
{
    EVENT_DESCRIPTOR descriptor = {0};
    EVENT_DATA_DESCRIPTOR data[8];
    ULONG_PTR irp = 1, thread_pointer = thread;
    ULONG flags = 0;
    descriptor.Id = id;
    descriptor.Version = version;
    descriptor.Level = 4;
    descriptor.Keyword = 0x120;
    EventDataDescCreate(&data[0], &offset, sizeof(offset));
    EventDataDescCreate(&data[1], &irp, sizeof(irp));
    if (version == 0) {
        EventDataDescCreate(&data[2], &thread_pointer, sizeof(thread_pointer));
        EventDataDescCreate(&data[3], &object, sizeof(object));
        EventDataDescCreate(&data[4], &key, sizeof(key));
        EventDataDescCreate(&data[5], &size, sizeof(size));
        EventDataDescCreate(&data[6], &flags, sizeof(flags));
    } else {
        EventDataDescCreate(&data[2], &object, sizeof(object));
        EventDataDescCreate(&data[3], &key, sizeof(key));
        EventDataDescCreate(&data[4], &thread, sizeof(thread));
        EventDataDescCreate(&data[5], &size, sizeof(size));
        EventDataDescCreate(&data[6], &flags, sizeof(flags));
        EventDataDescCreate(&data[7], &flags, sizeof(flags));
    }
    return EventWrite(provider, &descriptor, version == 0 ? 7 : 8, data);
}

static ULONG classic_file_events(TRACEHANDLE session)
{
    const GUID file_io = {0x90cbdc39, 0x4a3e, 0x11d1, {0x84, 0xf4, 0x00, 0x00, 0xf8, 0x04, 0x64, 0xe3}};
    struct {
        EVENT_TRACE_HEADER header;
        ULONG_PTR irp, thread, object;
        ULONG options, attributes, share;
        wchar_t path[64];
    } open = {0};
    open.header.Size = (USHORT)sizeof(open);
    open.header.Flags = WNODE_FLAG_TRACED_GUID;
    open.header.Guid = file_io;
    open.header.Class.Type = 64;
    open.header.Class.Version = 2;
    open.header.Class.Level = 4;
    open.irp = 1; open.object = 0x3000; open.thread = GetCurrentThreadId();
    wcscpy_s(open.path, 64, L"C:\\fixture\\classic.bin");
    open.header.Size = (USHORT)((const char *)open.path - (const char *)&open +
        (wcslen(open.path) + 1) * sizeof(wchar_t));
    ULONG status = TraceEvent(session, &open.header);
    if (status != ERROR_SUCCESS) { return status; }
    struct {
        EVENT_TRACE_HEADER header;
        ULONGLONG offset;
        ULONG_PTR irp, thread, object, key;
        ULONG size, flags;
    } read = {0};
    read.header = open.header;
    read.header.Size = (USHORT)sizeof(read);
    read.header.Class.Type = 67;
    read.offset = 0xFEDCBA9876543210ULL;
    read.irp = 1; read.object = 0x3000; read.thread = GetCurrentThreadId(); read.size = 0x87654321;
    return TraceEvent(session, &read.header);
}

/* Synthetic OS-schema events test actual ETL decoding, not privileged OS collection. */
__declspec(dllexport) unsigned long capture_file_fixture(const wchar_t *path)
{
    const GUID provider = {0x584247e8, 0x2926, 0x4d58, {0xa7, 0x3f, 0x3e, 0x35, 0x6a, 0x24, 0xc5, 0x22}};
    const wchar_t *name = L"TokenTrailModelMonitorFileFixture";
    size_t bytes = sizeof(EVENT_TRACE_PROPERTIES) + 2048 * sizeof(wchar_t);
    EVENT_TRACE_PROPERTIES *properties = calloc(1, bytes);
    if (properties == NULL) { return ERROR_OUTOFMEMORY; }
    properties->Wnode.BufferSize = (ULONG)bytes;
    properties->Wnode.Flags = WNODE_FLAG_TRACED_GUID;
    properties->Wnode.ClientContext = 1;
    properties->Wnode.Guid = provider;
    properties->BufferSize = 64;
    properties->MinimumBuffers = 64;
    properties->MaximumBuffers = 128;
    properties->LogFileMode = EVENT_TRACE_FILE_MODE_SEQUENTIAL |
        EVENT_TRACE_PRIVATE_LOGGER_MODE | EVENT_TRACE_PRIVATE_IN_PROC;
    properties->LoggerNameOffset = sizeof(EVENT_TRACE_PROPERTIES);
    properties->LogFileNameOffset = sizeof(EVENT_TRACE_PROPERTIES) + 256 * sizeof(wchar_t);
    wcscpy_s((wchar_t *)((char *)properties + properties->LoggerNameOffset), 256, name);
    wcscpy_s((wchar_t *)((char *)properties + properties->LogFileNameOffset), 1792, path);
    TRACEHANDLE session = 0;
    REGHANDLE registration = 0;
    ULONG status = EventRegister(&provider, NULL, NULL, &registration);
    if (status == ERROR_SUCCESS) { status = StartTraceW(&session, name, properties); }
    if (status == ERROR_SUCCESS) {
        status = EnableTraceEx2(session, &provider, EVENT_CONTROL_CODE_ENABLE_PROVIDER, 5, 0x1B0, 0, 0, NULL);
#define EMIT_FILE(call) do { if (status == ERROR_SUCCESS) { status = (call); } } while (0)
        ULONG thread = GetCurrentThreadId();
        EMIT_FILE(file_name_event(registration, 10, 0xA000, L"\\Device\\FixtureVolume\\model.safetensors"));
        EMIT_FILE(file_read_event(registration, 15, 1, 0x1000, 0xA000, 0x123456789ABCDEF0ULL, 0xFEDCBA98, thread));
        EMIT_FILE(file_open_event(registration, 0x2000, L"C:\\fixture\\weights-\x03B1.bin"));
        EMIT_FILE(file_read_event(registration, 15, 1, 0x2000, 0, 0xFFFFFFFFFFFFFFF0ULL, 4096, thread));
        {
            EVENT_DESCRIPTOR descriptor = {0};
            EVENT_DATA_DESCRIPTOR data[4];
            ULONG_PTR irp = 1, object = 0x2000, key = 0;
            descriptor.Id = 14; descriptor.Version = 1; descriptor.Level = 4; descriptor.Keyword = 0x20;
            EventDataDescCreate(&data[0], &irp, sizeof(irp));
            EventDataDescCreate(&data[1], &object, sizeof(object));
            EventDataDescCreate(&data[2], &key, sizeof(key));
            EventDataDescCreate(&data[3], &thread, sizeof(thread));
            EMIT_FILE(EventWrite(registration, &descriptor, 4, data));
        }
        EMIT_FILE(file_read_event(registration, 15, 1, 0x2000, 0, 10, 8, thread));
        EMIT_FILE(file_open_event(registration, 0x2000, L""));
        EMIT_FILE(file_read_event(registration, 15, 1, 0x2000, 0, 20, 16, thread));
        EMIT_FILE(file_read_event(registration, 15, 1, 0x1000, 0xA000, 30, 32, thread + 1));
        EMIT_FILE(file_read_event(registration, 16, 1, 0x1000, 0xA000, 40, 64, thread));
        EMIT_FILE(file_name_event(registration, 11, 0xA000, L"\\Device\\FixtureVolume\\model.safetensors"));
        EMIT_FILE(file_read_event(registration, 15, 0, 0x1000, 0xA000, 50, 128, thread));
        EMIT_FILE(classic_file_events(session));
#undef EMIT_FILE
        ULONG stop = ControlTraceW(session, name, properties, EVENT_TRACE_CONTROL_STOP);
        if (status == ERROR_SUCCESS) { status = stop; }
    }
    if (registration != 0) { EventUnregister(registration); }
    free(properties);
    return status;
}

static void emit_head_fixture(void)
{
    double vector[1024];
    for (int index = 0; index < 1024; ++index) { vector[index] = (index - 512) / 1024.0; }
    for (int attempt = 0; attempt < 4; ++attempt) {
        bool embedding = attempt % 2 == 0;
        bool prefilled = attempt != 2;
        bool applied = attempt < 2;
        const char *error = prefilled ? "fixture application failure" : "fixture prefill failure";
        engine_etw_http_begin("POST", embedding ? "/v1/embeddings" : "/v1/score", 4113);
        engine_etw_head_begin(embedding, attempt == 0 ? 4101 : 4, 3, 777, 42);
        char input[4101];
        memset(input, 'A', sizeof(input));
        memcpy(input + 4095, "\xF0\x9F\x8C\x8D\0Z", 6);
        engine_etw_head_input(attempt == 0 ? input : "demo", attempt == 0 ? sizeof(input) : 4);
        engine_etw_head_prefill_begin();
        engine_etw_head_prefill_end(prefilled, error, prefilled ? 3 : 0);
        if (prefilled) {
            engine_etw_head_apply_begin();
            engine_etw_head_apply_end(applied, error, 2, -0.75);
        }
        double scalar = -0.75;
        engine_etw_head_output(embedding ? vector : &scalar, embedding ? 1024 : 1);
        engine_etw_head_end(applied, error);
        engine_etw_http_response(10, true);
        engine_etw_http_end(applied ? 200 : 500);
    }
    engine_etw_head_input("orphan", 6);
    engine_etw_head_output(vector, 1024);
}

/* A private in-process session exercises the production provider without
   requiring permission to trace another process or loading a CUDA model. */
static void emit_cache_fixture(void)
{
    SamplingSettings settings = {0.6, 20, 0.9};
    int prompt[] = {100, 101, 102, 103};
    const unsigned char a[] = {'A'}, globe_first[] = {0xF0, 0x9F};
    const unsigned char globe_last[] = {0x8C, 0x8D, 0, 'B'}, accent[] = {0xC3, 0xA9};
    engine_etw_http_begin("POST", "/v1/chat/completions", 0);
    engine_etw_generation_begin(4, 3, 0, false, &settings, 7, false, false);
    engine_etw_prompt("A\xF0\x9F\x8C\x8D\0Be\xCC\x81", 10);
    engine_etw_phase_begin(true, 0, -1, 0, 4);
    engine_etw_cache_append(0, prompt, 4);
    engine_etw_cache_token_text(0, 100, a, sizeof(a));
    engine_etw_cache_token_text(1, 101, globe_first, sizeof(globe_first));
    engine_etw_cache_token_text(2, 102, globe_last, sizeof(globe_last));
    engine_etw_cache_token_text(3, 103, accent, sizeof(accent));
    engine_etw_phase_end(true, "", 4);
    for (int position = 4; position < 6; ++position) {
        int token = 500 + position - 4;
        unsigned char text = (unsigned char)('C' + position - 4);
        engine_etw_phase_begin(false, position - 3, token, position, 1);
        engine_etw_cache_append(position, &token, 1);
        engine_etw_cache_token_text(position, token, &text, 1);
        engine_etw_phase_end(true, "", position + 1);
    }
    engine_etw_generation_end(true, false, "", 3, 0, "length", 6);
    engine_etw_http_end(200);
    engine_etw_http_begin("POST", "/v1/embeddings", 0);
    engine_etw_head_begin(true, 1, 1, 100, 42);
    engine_etw_head_prefill_begin();
    engine_etw_cache_append(0, prompt, 1);
    engine_etw_cache_token_text(0, 100, (const unsigned char *)"X", 1);
    engine_etw_head_prefill_end(true, "", 1);
    engine_etw_head_end(true, "");
    engine_etw_http_end(200);
    engine_etw_http_begin("POST", "/v1/chat/completions", 0);
    engine_etw_generation_begin(4, 1, 0, false, &settings, 7, false, false);
    engine_etw_phase_begin(true, 0, -1, 0, 4);
    engine_etw_phase_end(false, "fixture failure before commit", 0);
    engine_etw_generation_end(false, false, "fixture failure before commit", 0, 0, "", 0);
    engine_etw_http_end(500);
    engine_etw_cache_append(0, prompt, 1);
}

static void emit_prefix_fixture(void)
{
    SamplingSettings settings = {0.6, 20, 0.9};
    int prompt[] = {100, 101, 102, 103};
    for (int attempt = 0; attempt < 3; ++attempt) {
        int reused = attempt == 0 ? 4 : attempt == 1 ? 2 : 0;
        engine_etw_http_begin("POST", "/v1/chat/completions", 0);
        engine_etw_generation_begin(4, 1, 0, false, &settings, 7, false, false);
        engine_etw_phase_begin(true, 0, -1, 0, 4);
        engine_etw_cache_reuse(attempt == 0 ? 6 : 4, reused);
        if (reused < 4) { engine_etw_cache_append(reused, prompt + reused, 4 - reused); }
        for (int position = 0; position < 4; ++position) {
            unsigned char text = (unsigned char)('A' + position);
            engine_etw_cache_token_text(position, prompt[position], &text, 1);
        }
        engine_etw_phase_end(true, "", 4);
        engine_etw_generation_end(true, false, "", 1, 0, "length", 4);
        engine_etw_http_end(200);
    }
}

static void emit_decision_fixture(void)
{
    int tokens[] = {100, 101};
    engine_etw_http_begin("POST", "/v1/decisions", 0);
    engine_etw_decision_begin(4, 6);
    engine_etw_decision_text("input", "input\0", 6);
    const char *types[] = {"predicate", "choice", "score", "predicate"};
    for (int question = 0; question < 4; ++question) {
        engine_etw_decision_question_begin(question, types[question], 2, 2);
        engine_etw_decision_text("definition", "{\"name\":\"sensitive\"}", 20);
        engine_etw_decision_text("prompt", "prompt", 6);
        engine_etw_cache_reuse(question == 0 ? 0 : 2, question == 0 ? 0 : 1);
        engine_etw_cache_append(question == 0 ? 0 : 1, tokens + (question == 0 ? 0 : 1), question == 0 ? 2 : 1);
        unsigned char text = (unsigned char)('A' + question);
        engine_etw_cache_token_text(0, 100, &text, 1);
        engine_etw_cache_token_text(1, 101, (const unsigned char *)"Z", 1);
        engine_etw_decision_prefill_end(question != 3, "fixture prefill failure");
        if (question != 3) {
            engine_etw_decision_candidate(0, 32, -2, 0.01, 0.25, false);
            engine_etw_decision_candidate(1, 33, -1, 0.03, 0.75, true);
        }
        engine_etw_decision_question_end(question != 3, "fixture prefill failure",
                                         question == 3 ? -1 : 1, 0.75, 0.04, 0.5623351446188083);
    }
    engine_etw_decision_end(false, false, "fixture prefill failure", 3, 6, 2);
    engine_etw_http_end(500);
    engine_etw_http_begin("POST", "/v1/decisions", 0);
    engine_etw_decision_begin(1, 6);
    engine_etw_decision_end(false, true, "fixture cancelled before first question", 0, 0, 0);
    engine_etw_http_end(499);
}

static unsigned long capture_records(const wchar_t *path, unsigned long long keywords, int repetitions, int mode)
{
    const GUID provider = {0x0960522d, 0x9e8e, 0x42e7, {0x83, 0xba, 0x55, 0xc2, 0xfb, 0xda, 0x2a, 0xba}};
    const wchar_t *name = L"TokenTrailModelMonitorPrivateFixture";
    size_t bytes = sizeof(EVENT_TRACE_PROPERTIES) + 2048 * sizeof(wchar_t);
    EVENT_TRACE_PROPERTIES *properties = calloc(1, bytes);
    if (properties == NULL) { return ERROR_OUTOFMEMORY; }
    properties->Wnode.BufferSize = (ULONG)bytes;
    properties->Wnode.Flags = WNODE_FLAG_TRACED_GUID;
    properties->Wnode.ClientContext = 1;
    properties->Wnode.Guid = provider;
    properties->BufferSize = 64;
    properties->MinimumBuffers = 64;
    properties->MaximumBuffers = 128;
    properties->LogFileMode = EVENT_TRACE_FILE_MODE_SEQUENTIAL |
        EVENT_TRACE_PRIVATE_LOGGER_MODE | EVENT_TRACE_PRIVATE_IN_PROC;
    properties->LoggerNameOffset = sizeof(EVENT_TRACE_PROPERTIES);
    properties->LogFileNameOffset = sizeof(EVENT_TRACE_PROPERTIES) + 256 * sizeof(wchar_t);
    wcscpy_s((wchar_t *)((char *)properties + properties->LoggerNameOffset), 256, name);
    wcscpy_s((wchar_t *)((char *)properties + properties->LogFileNameOffset), 1792, path);
    TRACEHANDLE session = 0;
    engine_etw_initialize();
    ULONG status = StartTraceW(&session, name, properties);
    if (status == ERROR_SUCCESS) {
        status = EnableTraceEx2(session, &provider, EVENT_CONTROL_CODE_ENABLE_PROVIDER, 5, keywords, 0, 0, NULL);
        if (status == ERROR_SUCCESS) {
            if (keywords == 0x1) {
                char *weights_path = utf8_full_path("models\\..\\models\\weights-\xCE\xB1\\model.safetensors");
                if (weights_path == NULL) { status = ERROR_INVALID_DATA; }
                else {
                    engine_etw_load_begin(2048, weights_path, "\\Device\\FixtureVolume\\model.safetensors");
                    engine_etw_load_end(true, NULL);
                    free(weights_path);
                }
            } else if (mode == 4) {
                emit_decision_fixture();
            } else if (mode == 3) {
                emit_prefix_fixture();
            } else if (mode == 2) {
                emit_cache_fixture();
            } else if (mode == 1) {
                emit_head_fixture();
            } else for (int iteration = 0; iteration < repetitions; ++iteration) {
                SamplingSettings settings = {0.6, 20, 0.9};
                SamplerDiagnostics diagnostics = {0};
                diagnostics.random_draw = true;
                diagnostics.uniform = 0.25;
                diagnostics.state_before = 7;
                diagnostics.state_after = 123;
                diagnostics.selected_probability = 0.125;
                diagnostics.top_k_count = 20;
                diagnostics.top_p_count = 10;
                diagnostics.retained_mass = 0.91;
                engine_etw_http_begin("POST", "/v1/chat/completions", 5);
                if (engine_etw_http_begin("GET", "/nested", 0)) { status = ERROR_INVALID_STATE; }
                engine_etw_http_read(5);
                engine_etw_generation_begin(3, 1, 0, false, &settings, 7, false, false);
                char prompt[4101];
                const char prefix[] = "<|im_start|>user\n";
                memset(prompt, 'A', sizeof(prompt));
                memcpy(prompt, prefix, sizeof(prefix) - 1);
                memcpy(prompt + 4095, "\xF0\x9F\x8C\x8D\0Z", 6);
                engine_etw_prompt(prompt, sizeof(prompt));
                engine_etw_phase_begin(true, 0, -1, 0, 3);
                engine_etw_phase_end(true, "", 3);
                engine_etw_sampling_begin(0, 3, false);
                engine_etw_sampling_end(true, 500, 2.5f, 0.01, &diagnostics, "");
                for (int rank = 1; rank <= 20; ++rank) {
                    engine_etw_token_candidate(rank, 9 + rank, 5.0f - (float)rank * 0.1f, 0.02, 0.03, false);
                }
                const unsigned char selected[] = {'A', 0, 0xF0};
                const unsigned char candidate[] = {'B'};
                unsigned char large[600];
                memset(large, 0xFF, sizeof(large));
                engine_etw_token_bytes(0, 500, true, selected, sizeof(selected));
                engine_etw_token_bytes(0, 10, false, candidate, sizeof(candidate));
                engine_etw_token_bytes(0, 11, false, large, sizeof(large));
                engine_etw_token_selected(0);
                engine_etw_generation_end(true, false, "", 1, 0, "length", 3);
                engine_etw_http_response(10, true);
                engine_etw_http_end(200);
                engine_etw_http_begin("GET", "/missing", 0);
                engine_etw_http_response(4, true);
                engine_etw_http_end(404);
            }
        }
        ULONG stop = ControlTraceW(session, name, properties, EVENT_TRACE_CONTROL_STOP);
        if (status == ERROR_SUCCESS) { status = stop; }
    }
    engine_etw_shutdown();
    free(properties);
    return status;
}

__declspec(dllexport) unsigned long capture_fixture(const wchar_t *path, unsigned long long keywords, int repetitions)
{
    return capture_records(path, keywords, repetitions, 0);
}

__declspec(dllexport) unsigned long capture_head_fixture(const wchar_t *path, unsigned long long keywords, int repetitions)
{
    return capture_records(path, keywords, repetitions, 1);
}

__declspec(dllexport) unsigned long capture_cache_fixture(const wchar_t *path, unsigned long long keywords, int repetitions)
{
    return capture_records(path, keywords, repetitions, 2);
}

__declspec(dllexport) unsigned long capture_prefix_fixture(const wchar_t *path, unsigned long long keywords, int repetitions)
{
    return capture_records(path, keywords, repetitions, 3);
}

__declspec(dllexport) unsigned long capture_decision_fixture(const wchar_t *path, unsigned long long keywords, int repetitions)
{
    return capture_records(path, keywords, repetitions, 4);
}
