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
 * License along with libplacebo.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <windows.h>
#include <versionhelpers.h>
#include <math.h>

#include "gpu.h"
#include "swapchain.h"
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

    // Currently requested or applied swap chain configuration.
    struct dxgi_csp_mapping csp_map;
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

    // For a swapchain that uses the flip presentation model
    UINT buffer_count;
    UINT usage;
};

static HRESULT sw_after_error(pl_swapchain sw, HRESULT hr)
{
    struct dxgi_swapchain *p = PL_PRIV(sw);
    return p->after_error(sw, hr);
}

#define DXGI(call) CHECK_HR(sw, sw_after_error, call)

static bool pl_dxgi_sw_resize(pl_swapchain sw, int *width, int *height)
{
    struct dxgi_swapchain *p = PL_PRIV(sw);

    DXGI_SWAP_CHAIN_DESC desc = {0};
    IDXGISwapChain_GetDesc(p->swapchain, &desc);
    int w = PL_DEF(*width, desc.BufferDesc.Width);
    int h = PL_DEF(*height, desc.BufferDesc.Height);
    bool format_changed = p->csp_map.fmt != desc.BufferDesc.Format;
    if (format_changed) {
        PL_INFO(sw, "Attempting to reconfigure swap chain format: %s -> %s",
                pl_get_dxgi_format_name(desc.BufferDesc.Format),
                pl_get_dxgi_format_name(p->csp_map.fmt));
    }

    if (w != desc.BufferDesc.Width || h != desc.BufferDesc.Height ||
        format_changed)
    {
        if (p->backbuffer) {
            PL_ERR(sw, "Tried resizing the swapchain while a frame was in "
                   "progress! Please submit the current frame first.");
            return false;
        }

        HRESULT hr = IDXGISwapChain_ResizeBuffers(p->swapchain, 0, w, h,
                                                  p->csp_map.fmt, desc.Flags);
        if (FAILED(hr)) {
            PL_ERR(sw, "Reconfiguring the swapchain failed with error: %s", pl_hresult_to_str(hr));
            return false;
        }
    }

    *width = w;
    *height = h;
    return true;
}

static bool pl_dxgi_sw_start_frame(pl_swapchain sw,
                                   struct pl_swapchain_frame *out_frame)
{
    struct dxgi_swapchain *p = PL_PRIV(sw);

    if (p->backbuffer) {
        PL_ERR(sw, "Attempted calling `pl_swapchain_start_frame` while a frame "
               "was already in progress! Call `pl_swapchain_submit_frame` first.");
        return false;
    }

    p->backbuffer = p->get_backbuffer(sw);
    if (!p->backbuffer)
        return false;

    int bits = 0;
    pl_fmt fmt = p->backbuffer->params.format;
    for (int i = 0; i < fmt->num_components; i++)
        bits = PL_MAX(bits, fmt->component_depth[i]);

    *out_frame = (struct pl_swapchain_frame) {
        .fbo = p->backbuffer,
        .flipped = false,
        .color_repr = {
            .sys = PL_COLOR_SYSTEM_RGB,
            .levels = PL_COLOR_LEVELS_FULL,
            .alpha = PL_ALPHA_UNKNOWN,
            .bits = {
                .sample_depth = bits,
                .color_depth = bits,
            },
        },
        .color_space = p->csp_map.out_csp,
    };

    return true;
}

static void pl_dxgi_sw_swap_buffers(pl_swapchain sw)
{
    struct dxgi_swapchain *p = PL_PRIV(sw);

    // Present can fail with a device removed error
    DXGI(IDXGISwapChain_Present(p->swapchain, 1, 0));

error:
    return;
}

static DXGI_HDR_METADATA_HDR10 set_hdr10_metadata(const struct pl_hdr_metadata *hdr)
{
    return (DXGI_HDR_METADATA_HDR10) {
        .RedPrimary   = { roundf(hdr->prim.red.x   * 50000),
                          roundf(hdr->prim.red.y   * 50000) },
        .GreenPrimary = { roundf(hdr->prim.green.x * 50000),
                          roundf(hdr->prim.green.y * 50000) },
        .BluePrimary  = { roundf(hdr->prim.blue.x  * 50000),
                          roundf(hdr->prim.blue.y  * 50000) },
        .WhitePoint   = { roundf(hdr->prim.white.x * 50000),
                          roundf(hdr->prim.white.y * 50000) },
        .MaxMasteringLuminance     = roundf(hdr->max_luma),
        .MinMasteringLuminance     = roundf(hdr->min_luma * 10000),
        .MaxContentLightLevel      = roundf(hdr->max_cll),
        .MaxFrameAverageLightLevel = roundf(hdr->max_fall),
    };
}

static bool set_swapchain_metadata(pl_swapchain sw,
                                   IDXGISwapChain3 *swapchain3,
                                   struct dxgi_csp_mapping *csp_map)
{
    IDXGISwapChain4 *swapchain4 = NULL;
    bool ret = false;
    bool is_hdr = pl_color_transfer_is_hdr(csp_map->out_csp.transfer);
    DXGI_HDR_METADATA_HDR10 hdr10 = is_hdr ?
        set_hdr10_metadata(&csp_map->out_csp.hdr) : (DXGI_HDR_METADATA_HDR10){ 0 };

    DXGI(IDXGISwapChain3_SetColorSpace1(swapchain3, csp_map->csp));

    // if we succeeded to set the color space, it's good enough,
    // since older versions of Windows 10 will not have swapchain v4 available.
    ret = true;

    if (FAILED(IDXGISwapChain3_QueryInterface(swapchain3, &IID_IDXGISwapChain4,
                                              (void **)&swapchain4)))
    {
        PL_TRACE(sw, "v4 swap chain interface is not available, skipping HDR10 "
                     "metadata configuration.");
        goto error;
    }

    DXGI(IDXGISwapChain4_SetHDRMetaData(swapchain4,
                                        is_hdr ?
                                        DXGI_HDR_METADATA_TYPE_HDR10 :
                                        DXGI_HDR_METADATA_TYPE_NONE,
                                        is_hdr ? sizeof(hdr10) : 0,
                                        is_hdr ? &hdr10 : NULL));

    goto success;

error:
    csp_map->out_csp.hdr = (struct pl_hdr_metadata) { 0 };
success:
    SAFE_RELEASE(swapchain4);
    return ret;
}

static bool csp_supported(pl_swapchain sw, IDXGISwapChain3 *swapchain3,
                          DXGI_COLOR_SPACE_TYPE color_space)
{
    UINT csp_support_flags = 0;

    DXGI(IDXGISwapChain3_CheckColorSpaceSupport(swapchain3,
                                                color_space,
                                                &csp_support_flags));

    return (csp_support_flags & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT);

error:
    return false;
}

static void pick_colorspace(pl_swapchain sw, struct dxgi_csp_mapping *csp_map,
                            const struct pl_color_space *hint, IDXGISwapChain3 *swapchain3)
{
    if (!swapchain3)
        goto srgb;

    // scRGB: linear BT.709 with extended range
    if (csp_map->fmt == DXGI_FORMAT_R16G16B16A16_FLOAT &&
        csp_supported(sw, swapchain3, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709))
    {
        csp_map->csp = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
        csp_map->out_csp = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_BT_709,
            .transfer  = PL_COLOR_TRC_SCRGB,
        };
        goto hdr;
    }

    // HDR10 output works only for DXGI_FORMAT_R10G10B10A2_UNORM, even though
    // it says csp is supported, the HDR pass-through makes only sense with rgb10a2.
    if (pl_color_transfer_is_hdr(hint->transfer) &&
        csp_map->fmt == DXGI_FORMAT_R10G10B10A2_UNORM &&
        csp_supported(sw, swapchain3, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020))
    {
        csp_map->csp = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        csp_map->out_csp = pl_color_space_hdr10;
        goto hdr;
    }

    if (pl_color_primaries_is_wide_gamut(hint->primaries)) {
        if (csp_supported(sw, swapchain3, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P2020)) {
            csp_map->csp = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P2020;
            csp_map->out_csp = (struct pl_color_space){
                .primaries = PL_COLOR_PRIM_BT_2020,
                .transfer  = PL_COLOR_TRC_GAMMA22,
            };
            return;
        }
    }

    if (csp_supported(sw, swapchain3, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709))
        goto srgb;

    // scRGB fallback, if for some reason the above fails, it won't.
    if (csp_supported(sw, swapchain3, DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709)) {
        csp_map->csp = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
        csp_map->out_csp = (struct pl_color_space) {
            .primaries = PL_COLOR_PRIM_BT_709,
            .transfer  = PL_COLOR_TRC_SCRGB,
        };
        return;
    }

    PL_ERR(sw, "Couldn't find a supported color space for the swapchain! "
               "This is unexpected and may lead to incorrect colors.");

srgb:
    csp_map->csp = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
    csp_map->out_csp = pl_color_space_srgb;
    return;

hdr:
    csp_map->out_csp.hdr = (struct pl_hdr_metadata) {
        .prim     = hint->hdr.prim,
        .min_luma = hint->hdr.min_luma,
        .max_luma = hint->hdr.max_luma,
        .max_cll  = hint->hdr.max_cll,
        .max_fall = hint->hdr.max_fall,
    };
}

static enum DXGI_FORMAT pick_format(pl_swapchain sw,
                                    const struct pl_color_space *hint)
{
    struct dxgi_swapchain *p = PL_PRIV(sw);

    // Allow 16-bit, which is scRGB in practice.
    bool use_16_bits = p->alpha_bits > 8 || p->color_bits > 10 ||
                       hint->transfer == PL_COLOR_TRC_SCRGB;
    if (use_16_bits && p->format_supported(sw, DXGI_FORMAT_R16G16B16A16_FLOAT))
        return DXGI_FORMAT_R16G16B16A16_FLOAT;

    bool use_10_bits = pl_color_transfer_is_hdr(hint->transfer) ||
                       pl_color_primaries_is_wide_gamut(hint->primaries) ||
                       !p->disable_10bit_sdr;
    // If >2 alpha bits are requested, don't use rgb10a2, drop to rgba8 instead.
    // This will most likely disable HDR output as well, but without scRGB support
    // there's no better alternative.
    if (p->alpha_bits > 2)
        use_10_bits = false;

    if (use_10_bits && p->format_supported(sw, DXGI_FORMAT_R10G10B10A2_UNORM))
        return DXGI_FORMAT_R10G10B10A2_UNORM;

    return DXGI_FORMAT_R8G8B8A8_UNORM;
}

static void update_swapchain_color_config(pl_swapchain sw,
                                          const struct pl_color_space *csp,
                                          bool is_internal)
{
    struct dxgi_swapchain *p = PL_PRIV(sw);
    IDXGISwapChain3 *swapchain3 = NULL;
    struct dxgi_csp_mapping old_map = p->csp_map;

    HRESULT hr = IDXGISwapChain_QueryInterface(p->swapchain, &IID_IDXGISwapChain3,
                                               (void **)&swapchain3);
    if (FAILED(hr)) {
        PL_TRACE(sw, "v3 swap chain interface is not available, skipping "
                     "color space configuration.");
        swapchain3 = NULL;
    }

    struct dxgi_csp_mapping csp_map = {
        .fmt = pick_format(sw, csp)
    };

    // Set format first, as not all colorspaces are supported with each formats
    int w = 0, h = 0;
    p->csp_map.fmt = csp_map.fmt;
    if (!pl_dxgi_sw_resize(sw, &w, &h))
        p->csp_map.fmt = csp_map.fmt = old_map.fmt;

    pick_colorspace(sw, &csp_map, csp, swapchain3);

    if (old_map.fmt == csp_map.fmt &&
        old_map.csp == csp_map.csp &&
        pl_color_space_equal(&old_map.out_csp, &csp_map.out_csp))
        goto cleanup;

    PL_INFO(sw, "%s swap chain configuration%s: format: %s, color space: %s.",
            is_internal ? "Initial" : "New",
            is_internal ? "" : " received from hint",
            pl_get_dxgi_format_name(csp_map.fmt),
            pl_get_dxgi_csp_name(csp_map.csp));

    p->csp_map = csp_map;

    if (!swapchain3)
        goto cleanup;

    if (!set_swapchain_metadata(sw, swapchain3, &p->csp_map)) {
        // The buffers have the new format, the color space is the old one
        p->csp_map = old_map;
        p->csp_map.fmt = csp_map.fmt;
    }

    pl_dxgi_flush_message_queue(p->dbg, "After colorspace hint");

cleanup:
    SAFE_RELEASE(swapchain3);
}

static void pl_dxgi_sw_colorspace_hint(pl_swapchain sw,
                                       const struct pl_color_space *csp)
{
    if (csp->transfer != PL_COLOR_TRC_UNKNOWN)
        update_swapchain_color_config(sw, csp, false);
}

static HRESULT create_swapchain_1_2(const struct dxgi_swapchain_params *params,
    IDXGIFactory2 *factory, bool flip, UINT width, UINT height,
    DXGI_FORMAT format, IDXGISwapChain **swapchain_out)
{
    IDXGISwapChain *swapchain = NULL;
    IDXGISwapChain1 *swapchain1 = NULL;
    HRESULT hr;

    DXGI_SWAP_CHAIN_DESC1 desc = {
        .Width = width,
        .Height = height,
        .Format = format,
        .SampleDesc.Count = 1,
        .BufferUsage = params->usage,
        .Flags = params->flags,
    };

    if (flip) {
        desc.BufferCount = params->buffer_count;

        if (IsWindows10OrGreater()) {
            desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        } else {
            desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
        }

        desc.BufferCount = PL_MIN(desc.BufferCount, DXGI_MAX_SWAP_CHAIN_BUFFERS);
    } else {
        desc.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
        desc.BufferCount = 1;
    }

    if (params->window) {
        hr = IDXGIFactory2_CreateSwapChainForHwnd(factory, params->device,
            params->window, &desc, NULL, NULL, &swapchain1);
    } else if (params->core_window) {
        hr = IDXGIFactory2_CreateSwapChainForCoreWindow(factory,
            params->device, params->core_window, &desc, NULL, &swapchain1);
    } else {
        hr = IDXGIFactory2_CreateSwapChainForComposition(factory,
            params->device, &desc, NULL, &swapchain1);
    }
    if (FAILED(hr))
        goto done;
    hr = IDXGISwapChain1_QueryInterface(swapchain1, &IID_IDXGISwapChain,
                                        (void **) &swapchain);
    if (FAILED(hr))
        goto done;

    *swapchain_out = swapchain;
    swapchain = NULL;

done:
    SAFE_RELEASE(swapchain1);
    SAFE_RELEASE(swapchain);
    return hr;
}

static HRESULT create_swapchain_1_1(const struct dxgi_swapchain_params *params,
    UINT width, UINT height, DXGI_FORMAT format, IDXGISwapChain **swapchain_out)
{
    DXGI_SWAP_CHAIN_DESC desc = {
        .BufferDesc = {
            .Width = width,
            .Height = height,
            .Format = format,
        },
        .SampleDesc.Count = 1,
        .BufferUsage = DXGI_USAGE_SHADER_INPUT | DXGI_USAGE_RENDER_TARGET_OUTPUT,
        .BufferCount = 1,
        .OutputWindow = params->window,
        .Windowed = TRUE,
        .SwapEffect = DXGI_SWAP_EFFECT_DISCARD,
        .Flags = params->flags,
    };

    return IDXGIFactory1_CreateSwapChain(params->factory, params->device, &desc,
                                         swapchain_out);
}

// Create the swapchain of `sw`
static bool pl_dxgi_sw_create(pl_swapchain sw,
                              const struct dxgi_swapchain_params *params)
{
    struct dxgi_swapchain *p = PL_PRIV(sw);
    DXGI_FORMAT format = pick_format(sw, &pl_color_space_srgb);
    IDXGIFactory2 *factory2 = NULL;
    bool success = false;
    HRESULT hr;

    hr = IDXGIFactory1_QueryInterface(params->factory, &IID_IDXGIFactory2,
                                      (void **) &factory2);
    if (FAILED(hr))
        factory2 = NULL;

    bool flip = factory2 && !params->blit;
    UINT width = PL_DEF(params->width, 1);
    UINT height = PL_DEF(params->height, 1);

    // If both width and height are unset, the default size is the window size
    if (params->window && params->width == 0 && params->height == 0) {
        RECT rc;
        if (GetClientRect(params->window, &rc)) {
            width = PL_DEF(rc.right - rc.left, 1);
            height = PL_DEF(rc.bottom - rc.top, 1);
        }
    }

    // Return here to retry creating the swapchain
    do {
        if (factory2) {
            // Create a DXGI 1.2+ (Windows 8+) swap chain if possible
            hr = create_swapchain_1_2(params, factory2, flip, width, height,
                                      format, &p->swapchain);
        } else {
            // Fall back to DXGI 1.1 (Windows 7)
            hr = create_swapchain_1_1(params, width, height, format,
                                      &p->swapchain);
        }
        if (SUCCEEDED(hr))
            break;

        p->after_error(sw, hr);
        if (flip) {
            PL_DEBUG(sw, "Failed to create flip-model swapchain, trying bitblt");
            flip = false;
            continue;
        }

        PL_FATAL(sw, "Failed to create swapchain: %s", pl_hresult_to_str(hr));
        goto error;
    } while (true);

    // Prevent DXGI from making changes to the window, otherwise it will hook
    // the Alt+Enter keystroke and make it trigger an ugly transition to
    // legacy exclusive fullscreen mode.
    IDXGIFactory_MakeWindowAssociation(params->factory, params->window,
        DXGI_MWA_NO_WINDOW_CHANGES | DXGI_MWA_NO_ALT_ENTER |
        DXGI_MWA_NO_PRINT_SCREEN);

    success = true;
error:
    SAFE_RELEASE(factory2);
    return success;
}

static void pl_dxgi_sw_init(pl_swapchain sw)
{
    struct dxgi_swapchain *p = PL_PRIV(sw);

    DXGI_SWAP_CHAIN_DESC scd = {0};
    IDXGISwapChain_GetDesc(p->swapchain, &scd);
    if (scd.SwapEffect == DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL ||
        scd.SwapEffect == DXGI_SWAP_EFFECT_FLIP_DISCARD) {
        PL_INFO(sw, "Using flip-model presentation");
    } else {
        PL_INFO(sw, "Using bitblt-model presentation");
    }

    p->csp_map.fmt = scd.BufferDesc.Format;

    update_swapchain_color_config(sw, &pl_color_space_srgb, true);
}

struct priv {
    struct dxgi_swapchain base;
    struct d3d11_ctx *ctx;
};

static void d3d11_sw_destroy(pl_swapchain sw)
{
    struct priv *p = PL_PRIV(sw);

    pl_tex_destroy(sw->gpu, &p->base.backbuffer);
    SAFE_RELEASE(p->base.swapchain);
    pl_free((void *) sw);
}

static int d3d11_sw_latency(pl_swapchain sw)
{
    struct priv *p = PL_PRIV(sw);
    struct d3d11_ctx *ctx = p->ctx;

    UINT max_latency;
    IDXGIDevice1_GetMaximumFrameLatency(ctx->dxgi_dev, &max_latency);
    return max_latency;
}

static pl_tex get_backbuffer(pl_swapchain sw)
{
    struct priv *p = PL_PRIV(sw);
    struct d3d11_ctx *ctx = p->ctx;
    ID3D11Texture2D *backbuffer = NULL;
    pl_tex tex = NULL;

    if (ctx->is_failed)
        return NULL;

    D3D(IDXGISwapChain_GetBuffer(p->base.swapchain, 0, &IID_ID3D11Texture2D,
                                 (void **) &backbuffer));

    tex = pl_d3d11_wrap(sw->gpu, pl_d3d11_wrap_params(
        .tex = (ID3D11Resource *) backbuffer,
    ));

error:
    SAFE_RELEASE(backbuffer);
    return tex;
}

static bool d3d11_sw_submit_frame(pl_swapchain sw)
{
    struct priv *p = PL_PRIV(sw);
    struct d3d11_ctx *ctx = p->ctx;

    // Release the backbuffer. We shouldn't hold onto it unnecessarily, because
    // it prevents external code from resizing the swapchain, which we'd
    // otherwise support just fine.
    pl_tex_destroy(sw->gpu, &p->base.backbuffer);

    return !ctx->is_failed;
}

static bool d3d11_format_supported(pl_swapchain sw, DXGI_FORMAT fmt)
{
    struct priv *p = PL_PRIV(sw);
    struct d3d11_ctx *ctx = p->ctx;
    UINT sup = 0;
    UINT wanted_sup =
        D3D11_FORMAT_SUPPORT_TEXTURE2D | D3D11_FORMAT_SUPPORT_DISPLAY |
        D3D11_FORMAT_SUPPORT_SHADER_SAMPLE | D3D11_FORMAT_SUPPORT_RENDER_TARGET |
        D3D11_FORMAT_SUPPORT_BLENDABLE;

    D3D(ID3D11Device_CheckFormatSupport(ctx->dev, fmt, &sup));

    return (sup & wanted_sup) == wanted_sup;

error:
    return false;
}

static HRESULT d3d11_sw_after_error(pl_swapchain sw, HRESULT hr)
{
    struct priv *p = PL_PRIV(sw);
    return pl_d3d11_after_error(p->ctx, hr);
}

IDXGISwapChain *pl_d3d11_swapchain_unwrap(pl_swapchain sw)
{
    struct priv *p = PL_PRIV(sw);
    IDXGISwapChain_AddRef(p->base.swapchain);
    return p->base.swapchain;
}

static const struct pl_sw_fns d3d11_swapchain = {
    .destroy         = d3d11_sw_destroy,
    .latency         = d3d11_sw_latency,
    .resize          = pl_dxgi_sw_resize,
    .colorspace_hint = pl_dxgi_sw_colorspace_hint,
    .start_frame     = pl_dxgi_sw_start_frame,
    .submit_frame    = d3d11_sw_submit_frame,
    .swap_buffers    = pl_dxgi_sw_swap_buffers,
};

static bool create_swapchain(pl_swapchain sw,
                             const struct pl_d3d11_swapchain_params *params)
{
    struct priv *p = PL_PRIV(sw);
    struct d3d11_ctx *ctx = p->ctx;
    IDXGIDevice1 *dxgi_dev = NULL;
    IDXGIAdapter1 *adapter = NULL;
    IDXGIFactory1 *factory = NULL;
    bool success = false;

    D3D(ID3D11Device_QueryInterface(ctx->dev, &IID_IDXGIDevice1,
                                    (void **) &dxgi_dev));
    D3D(IDXGIDevice1_GetParent(dxgi_dev, &IID_IDXGIAdapter1, (void **) &adapter));
    D3D(IDXGIAdapter1_GetParent(adapter, &IID_IDXGIFactory1, (void **) &factory));

    UINT max_latency;
    IDXGIDevice1_GetMaximumFrameLatency(ctx->dxgi_dev, &max_latency);

    struct dxgi_swapchain_params sparams = {
        .device = (IUnknown *) ctx->dev,
        .factory = factory,
        .window = params->window,
        .core_window = params->core_window,
        .width = params->width,
        .height = params->height,
        .blit = params->blit,
        .flags = params->flags,
        // Make sure we have at least enough buffers to allow `max_latency`
        // frames in-flight at once, plus one frame for the frontbuffer
        .buffer_count = max_latency + 1,
        .usage = DXGI_USAGE_SHADER_INPUT | DXGI_USAGE_RENDER_TARGET_OUTPUT,
    };

    if (ID3D11Device_GetFeatureLevel(ctx->dev) >= D3D_FEATURE_LEVEL_11_0)
        sparams.usage |= DXGI_USAGE_UNORDERED_ACCESS;

    success = pl_dxgi_sw_create(sw, &sparams);

error:
    SAFE_RELEASE(factory);
    SAFE_RELEASE(adapter);
    SAFE_RELEASE(dxgi_dev);
    return success;
}

pl_swapchain pl_d3d11_create_swapchain(pl_d3d11 d3d11,
    const struct pl_d3d11_swapchain_params *params)
{
    struct d3d11_ctx *ctx = PL_PRIV(d3d11);
    pl_gpu gpu = d3d11->gpu;
    bool success = false;

    struct pl_swapchain_t *sw = pl_zalloc_obj(NULL, sw, struct priv);
    struct priv *p = PL_PRIV(sw);
    *sw = (struct pl_swapchain_t) {
        .log = gpu->log,
        .gpu = gpu,
    };
    *p = (struct priv) {
        .base = {
            .impl = d3d11_swapchain,
            .dbg = &ctx->dbg,
            .disable_10bit_sdr = params->disable_10bit_sdr,
            .alpha_bits = params->alpha_bits,
            .color_bits = params->color_bits,
            .get_backbuffer = get_backbuffer,
            .format_supported = d3d11_format_supported,
            .after_error = d3d11_sw_after_error,
        },
        .ctx = ctx,
    };

    if (params->swapchain) {
        p->base.swapchain = params->swapchain;
        IDXGISwapChain_AddRef(params->swapchain);
    } else if (!create_swapchain(sw, params)) {
        goto error;
    }

    pl_dxgi_sw_init(sw);

    success = true;
error:
    if (!success) {
        PL_FATAL(gpu, "Failed to create Direct3D 11 swapchain");
        d3d11_sw_destroy(sw);
        sw = NULL;
    }
    return sw;
}
