/*
 * This file is part of libplacebo.
 *
 * libplacebo is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * libplacebo is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with libplacebo. If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include "../swapchain.h"
#include "debug.h"
#include "utils.h"

struct dxgi_csp_mapping {
    DXGI_COLOR_SPACE_TYPE csp;
    DXGI_FORMAT           fmt;
    struct pl_color_space out_csp;
};

struct dxgi_swapchain {
    struct pl_sw_fns impl;
    struct dxgi_debug *dbg;
    IDXGISwapChain *swapchain;
    pl_tex backbuffer;

    bool disable_10bit_sdr;
    int alpha_bits;
    int color_bits;

    // Returns the buffer to render the next frame to
    pl_tex (*get_backbuffer)(pl_swapchain sw);

    // Returns whether the device can render to a format and present it
    bool (*format_supported)(pl_swapchain sw, DXGI_FORMAT fmt);

    // Handles a failed call and returns the HRESULT to log
    HRESULT (*after_error)(pl_swapchain sw, HRESULT hr);

    // Drops the references to the buffers, called before resize. Optional.
    void (*release_buffers)(pl_swapchain sw);

    // Currently requested or applied swap chain configuration.
    struct dxgi_csp_mapping csp_map;

    // The fullscreen state that the buffers were last resized for
    BOOL fullscreen;
};

struct dxgi_swapchain_params {
    IUnknown *device;
    IDXGIFactory1 *factory;

    HWND window;
    IUnknown *core_window;
    int width;
    int height;
    bool blit;
    UINT flags;

    // Fail instead of falling back to the bitblt presentation model
    bool flip_only;

    // For a swapchain that uses the flip presentation model
    UINT buffer_count;
    UINT usage;
};

// The functions of `struct pl_sw_fns`
bool pl_dxgi_sw_resize(pl_swapchain sw, int *width, int *height);
bool pl_dxgi_sw_start_frame(pl_swapchain sw,
                            struct pl_swapchain_frame *out_frame);
void pl_dxgi_sw_swap_buffers(pl_swapchain sw);
void pl_dxgi_sw_colorspace_hint(pl_swapchain sw,
                                const struct pl_color_space *csp);
bool pl_dxgi_sw_create(pl_swapchain sw,
                       const struct dxgi_swapchain_params *params);
void pl_dxgi_sw_init(pl_swapchain sw);
