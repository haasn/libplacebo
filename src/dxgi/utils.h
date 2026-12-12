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

#include <windows.h>
#include <dxgi1_6.h>

#include "../common.h"
#include "../log.h"

#define DXGI_COLOR_SPACE_RGB_STUDIO_G24_NONE_P709       ((DXGI_COLOR_SPACE_TYPE)20)
#define DXGI_COLOR_SPACE_RGB_STUDIO_G24_NONE_P2020      ((DXGI_COLOR_SPACE_TYPE)21)
#define DXGI_COLOR_SPACE_YCBCR_STUDIO_G24_LEFT_P709     ((DXGI_COLOR_SPACE_TYPE)22)
#define DXGI_COLOR_SPACE_YCBCR_STUDIO_G24_LEFT_P2020    ((DXGI_COLOR_SPACE_TYPE)23)
#define DXGI_COLOR_SPACE_YCBCR_STUDIO_G24_TOPLEFT_P2020 ((DXGI_COLOR_SPACE_TYPE)24)

// DDK value. Apparently some D3D functions can return this instead of the
// proper user-mode error code. See:
// https://docs.microsoft.com/en-us/windows/win32/api/dxgi/nf-dxgi-idxgiswapchain-present
#define D3DDDIERR_DEVICEREMOVED (0x88760870)

// Convenience macro for checking HRESULTs and handling errors with a custom
// after_error function.
#define CHECK_HR(ctx, after_error, call)                                  \
    do {                                                                  \
        HRESULT hr_ = (call);                                             \
        if (FAILED(hr_)) {                                                \
            hr_ = after_error(ctx, hr_);                                  \
            PL_ERR(ctx, "%s: %s (%s:%d)", #call, pl_hresult_to_str(hr_),  \
                   __FILE__, __LINE__);                                   \
            goto error;                                                   \
        }                                                                 \
    } while (0);

// Conditionally release a COM interface and set the pointer to NULL
#define SAFE_RELEASE(iface)                   \
    do {                                      \
        if (iface)                            \
            (iface)->lpVtbl->Release(iface);  \
        (iface) = NULL;                       \
    } while (0)

struct dll_version {
    uint16_t major;
    uint16_t minor;
    uint16_t build;
    uint16_t revision;
};

// Get the version number of a DLL. This calls GetFileVersionInfoW, which should
// call LoadLibraryExW internally, so it should get the same copy of the DLL
// that is loaded into memory if there is a copy in System32 and a copy in the
// %PATH% or application directory.
struct dll_version pl_get_dll_version(const wchar_t *name);

wchar_t *pl_from_utf8(void *ctx, const char *str);
char *pl_to_utf8(void *ctx, const wchar_t *str);

#define pl_hresult_to_str(hr) pl_hresult_to_str_buf((char[256]){0}, 256, (hr))
char *pl_hresult_to_str_buf(char *buf, size_t buf_size, HRESULT hr);

const char *pl_get_dxgi_csp_name(DXGI_COLOR_SPACE_TYPE csp);
const char *pl_get_dxgi_format_name(DXGI_FORMAT fmt);

static inline bool is_null_luid(LUID luid)
{
    return luid.LowPart == 0 && luid.HighPart == 0;
}

IDXGIFactory1 *pl_dxgi_create_factory(pl_log log);

IDXGIAdapter1 *pl_dxgi_get_adapter(pl_log log, LUID adapter_luid);

// Log the properties of an adapter, with `api` naming the device that uses
// it, and return in `software` whether it is a software adapter.
bool pl_dxgi_log_adapter(pl_log log, IDXGIAdapter1 *adapter, const char *api,
                         bool *software);

uint64_t pl_dxgi_timestamp_to_ns(uint64_t timestamp, uint64_t freq);

// Log the use of a software adapter and return whether it is allowed.
// `external_adapter` says that the user picked the adapter or the device.
bool pl_dxgi_check_software(pl_log log, bool external_adapter,
                            bool allow_software, bool force_software);
