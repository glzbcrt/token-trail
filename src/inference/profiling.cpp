#include "profiling.h"

#include <vector>

// Shared by the C and CUDA translation units, with independent nesting per host thread.
static thread_local std::vector<uint32_t> range_colors;

uint32_t profiling_color_current(void)
{
    return range_colors.empty() ? 0 : range_colors.back();
}

uint32_t profiling_color_push(uint32_t color)
{
    if (color == 0)
    {
        color = profiling_color_current();
    }

    range_colors.push_back(color);
    return color;
}

void profiling_color_pop(void)
{
    if (!range_colors.empty())
    {
        range_colors.pop_back();
    }
}
