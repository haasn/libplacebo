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

#include "common.h"
#include "../dxgi/utils.h"

// Get the DXGI info queue and set it up for the debug layer described by
// `params`. With `leak_check`, pl_dxgi_debug_uninit() reports live objects.
void pl_dxgi_debug_init(struct dxgi_debug *dbg, pl_log log,
                        const struct dxgi_debug_params *params, bool leak_check);
void pl_dxgi_debug_uninit(struct dxgi_debug *dbg);

// Flush debug messages from the info queue to libplacebo's log output.
// Should be called regularly.
void pl_dxgi_flush_message_queue(struct dxgi_debug *dbg, const char *header);

extern const struct dxgi_debug_params pl_d3d11_debug_params;

void pl_d3d11_flush_message_queue(struct d3d11_ctx *ctx, const char *header);

// Some D3D11 functions can fail with a set of HRESULT codes which indicate the
// device has been removed. This is equivalent to libplacebo's gpu_is_failed
// state and indicates that the pl_gpu needs to be recreated. This function
// checks for one of those HRESULTs, sets the failed state, and returns a
// specific HRESULT that indicates why the device was removed (eg. GPU hang,
// driver crash, etc.)
HRESULT pl_d3d11_check_device_removed(struct d3d11_ctx *ctx, HRESULT hr);

// Helper function for the D3D() macro, though it can be called directly when
// handling D3D11 errors if the D3D() macro isn't suitable for some reason.
// Calls `pl_d3d11_check_device_removed` and `pl_d3d11_drain_debug_messages` and
// returns the specific HRESULT from `pl_d3d11_check_device_removed` for logging
// purposes.
HRESULT pl_d3d11_after_error(struct d3d11_ctx *ctx, HRESULT hr);

// Convenience macro for running DXGI/D3D11 functions and performing appropriate
// actions on failure. Can also be used for any HRESULT-returning function.
#define D3D(call)                                                         \
    do {                                                                  \
        HRESULT hr_ = (call);                                             \
        if (FAILED(hr_)) {                                                \
            hr_ = pl_d3d11_after_error(ctx, hr_);                         \
            PL_ERR(ctx, "%s: %s (%s:%d)", #call, pl_hresult_to_str(hr_),  \
                   __FILE__, __LINE__);                                   \
            goto error;                                                   \
        }                                                                 \
    } while (0);
