#ifndef INFERENCE_WINDOWS_UTF8_H
#define INFERENCE_WINDOWS_UTF8_H

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#include <stdio.h>
#include <stdlib.h>

/* Windows command lines and filesystem paths are UTF-16. Use explicit UTF-8
   conversion, not the process's locale-dependent ANSI code page.
   Return an owned NUL-terminated argument, or NULL for conversion/allocation failure. */
static inline char *utf8_argument(const wchar_t *wide)
{
    int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide, -1, NULL, 0, NULL, NULL);

    if (size == 0)
    {
        return NULL;
    }

    char *text = malloc((size_t)size);

    if (text != NULL && WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide, -1, text, size, NULL, NULL) == 0)
    {
        free(text);

        return NULL;
    }

    return text;
}

/* Return an owned absolute UTF-8 path without imposing a MAX_PATH-sized buffer. */
static inline char *utf8_full_path(const char *path)
{
    int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);

    if (size == 0)
    {
        return NULL;
    }

    wchar_t *wide = malloc((size_t)size * sizeof(wchar_t));

    if (wide == NULL)
    {
        return NULL;
    }

    char *result = NULL;

    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, size) != 0)
    {
        DWORD capacity = GetFullPathNameW(wide, 0, NULL, NULL);
        wchar_t *full = capacity > 0 ? malloc((size_t)capacity * sizeof(wchar_t)) : NULL;

        if (full != NULL)
        {
            DWORD length = GetFullPathNameW(wide, capacity, full, NULL);

            if (length > 0 && length < capacity)
            {
                result = utf8_argument(full);
            }

            free(full);
        }
    }

    free(wide);

    return result;
}

/* Resolve the opened file to its native device path for trace-file matching. */
static inline char *utf8_native_file_path(FILE *file)
{
    HANDLE handle = (HANDLE)_get_osfhandle(_fileno(file));

    if (handle == INVALID_HANDLE_VALUE)
    {
        return NULL;
    }

    DWORD capacity = GetFinalPathNameByHandleW(handle, NULL, 0, VOLUME_NAME_NT);

    if (capacity == 0)
    {
        return NULL;
    }

    wchar_t *wide = malloc((size_t)capacity * sizeof(wchar_t));

    if (wide == NULL)
    {
        return NULL;
    }

    DWORD length = GetFinalPathNameByHandleW(handle, wide, capacity, VOLUME_NAME_NT);
    char *result = length > 0 && length < capacity ? utf8_argument(wide) : NULL;
    free(wide);

    return result;
}

/* Open a borrowed UTF-8 path through the wide Windows API in binary mode.
   The caller closes the returned stream; the temporary UTF-16 path is local. */
static inline FILE *utf8_open_read(const char *path)
{
    int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);

    if (size == 0)
    {
        return NULL;
    }

    wchar_t *wide = malloc((size_t)size * sizeof(wchar_t));

    if (wide == NULL)
    {
        return NULL;
    }

    FILE *file = NULL;

    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, size) != 0)
    {
        file = _wfopen(wide, L"rb");
    }

    free(wide);

    return file;
}

#endif
