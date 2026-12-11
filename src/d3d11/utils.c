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

#include <string.h>

#include "utils.h"

static enum pl_log_level log_level_override(int id)
{
    switch (id) {
        // These warnings can happen when a pl_timer is used too often before a
        // blocking pl_swapchain_swap_buffers() or pl_gpu_finish(), overflowing
        // its internal ring buffer and causing older query objects to be reused
        // before their results are read. This is expected behavior, so reduce
        // the log level to PL_LOG_TRACE to prevent log spam.
    case D3D11_MESSAGE_ID_QUERY_BEGIN_ABANDONING_PREVIOUS_RESULTS:
    case D3D11_MESSAGE_ID_QUERY_END_ABANDONING_PREVIOUS_RESULTS:
        return PL_LOG_TRACE;

        // D3D11 writes log messages every time an object is created or
        // destroyed. That results in a lot of log spam, so force PL_LOG_TRACE.
#define OBJ_LIFETIME_MESSAGES(obj)          \
    case D3D11_MESSAGE_ID_CREATE_ ## obj:   \
    case D3D11_MESSAGE_ID_DESTROY_ ## obj

    OBJ_LIFETIME_MESSAGES(CONTEXT):
    OBJ_LIFETIME_MESSAGES(BUFFER):
    OBJ_LIFETIME_MESSAGES(TEXTURE1D):
    OBJ_LIFETIME_MESSAGES(TEXTURE2D):
    OBJ_LIFETIME_MESSAGES(TEXTURE3D):
    OBJ_LIFETIME_MESSAGES(SHADERRESOURCEVIEW):
    OBJ_LIFETIME_MESSAGES(RENDERTARGETVIEW):
    OBJ_LIFETIME_MESSAGES(DEPTHSTENCILVIEW):
    OBJ_LIFETIME_MESSAGES(VERTEXSHADER):
    OBJ_LIFETIME_MESSAGES(HULLSHADER):
    OBJ_LIFETIME_MESSAGES(DOMAINSHADER):
    OBJ_LIFETIME_MESSAGES(GEOMETRYSHADER):
    OBJ_LIFETIME_MESSAGES(PIXELSHADER):
    OBJ_LIFETIME_MESSAGES(INPUTLAYOUT):
    OBJ_LIFETIME_MESSAGES(SAMPLER):
    OBJ_LIFETIME_MESSAGES(BLENDSTATE):
    OBJ_LIFETIME_MESSAGES(DEPTHSTENCILSTATE):
    OBJ_LIFETIME_MESSAGES(RASTERIZERSTATE):
    OBJ_LIFETIME_MESSAGES(QUERY):
    OBJ_LIFETIME_MESSAGES(PREDICATE):
    OBJ_LIFETIME_MESSAGES(COUNTER):
    OBJ_LIFETIME_MESSAGES(COMMANDLIST):
    OBJ_LIFETIME_MESSAGES(CLASSINSTANCE):
    OBJ_LIFETIME_MESSAGES(CLASSLINKAGE):
    OBJ_LIFETIME_MESSAGES(COMPUTESHADER):
    OBJ_LIFETIME_MESSAGES(UNORDEREDACCESSVIEW):
    OBJ_LIFETIME_MESSAGES(VIDEODECODER):
    OBJ_LIFETIME_MESSAGES(VIDEOPROCESSORENUM):
    OBJ_LIFETIME_MESSAGES(VIDEOPROCESSOR):
    OBJ_LIFETIME_MESSAGES(DECODEROUTPUTVIEW):
    OBJ_LIFETIME_MESSAGES(PROCESSORINPUTVIEW):
    OBJ_LIFETIME_MESSAGES(PROCESSOROUTPUTVIEW):
    OBJ_LIFETIME_MESSAGES(DEVICECONTEXTSTATE):
        return PL_LOG_TRACE;

#undef OBJ_LIFETIME_MESSAGES

        // Don't force the log level of any other messages. It will be mapped
        // from the D3D severity code instead.
    default:
        return PL_LOG_NONE;
    }
}

static const int deny_ids[] = {
    // This false-positive error occurs every time we Draw() with a shader
    // that samples from a texture format that only supports point sampling.
    // Since we already use CheckFormatSupport to know which formats can be
    // linearly sampled from, we shouldn't ever bind a non-point sampler to
    // a format that doesn't support it.
    D3D11_MESSAGE_ID_DEVICE_DRAW_RESOURCE_FORMAT_SAMPLE_UNSUPPORTED,
};

const struct dxgi_debug_params pl_d3d11_debug_params = {
    .producer = &DXGI_DEBUG_D3D11,
    .deny_ids = deny_ids,
    .num_deny_ids = PL_ARRAY_SIZE(deny_ids),
    .log_level = log_level_override,
};

#ifdef PL_HAVE_DXGI_DEBUG
static INIT_ONCE dxgi_debug_once = INIT_ONCE_STATIC_INIT;
static __typeof__(&DXGIGetDebugInterface) pDXGIGetDebugInterface = NULL;

static void dxgi_debug_load(void)
{
    BOOL bPending = FALSE;
    InitOnceBeginInitialize(&dxgi_debug_once, 0, &bPending, NULL);

    if (bPending)
    {
        HMODULE dxgi_debug = LoadLibraryW(L"dxgidebug.dll");
        if (dxgi_debug) {
            pDXGIGetDebugInterface = (void *)
                GetProcAddress(dxgi_debug, "DXGIGetDebugInterface");
        }
    }

    InitOnceComplete(&dxgi_debug_once, 0, NULL);
}
#endif

void pl_dxgi_debug_init(struct dxgi_debug *dbg, pl_log log,
                        const struct dxgi_debug_params *params, bool leak_check)
{
    dbg->log = log;
    dbg->params = params;

#ifdef PL_HAVE_DXGI_DEBUG
    dxgi_debug_load();
    if (!pDXGIGetDebugInterface)
        return;

    HRESULT hr = pDXGIGetDebugInterface(&IID_IDXGIInfoQueue, (void **) &dbg->iqueue);
    if (FAILED(hr)) {
        PL_ERR(dbg, "Failed to get the DXGI info queue: %s", pl_hresult_to_str(hr));
        return;
    }

    // Push empty filter to get everything
    IDXGIInfoQueue_PushStorageFilter(dbg->iqueue, DXGI_DEBUG_ALL,
                                     &(DXGI_INFO_QUEUE_FILTER){0});

    DXGI_INFO_QUEUE_FILTER filter = {
        .DenyList = {
            .NumIDs = params->num_deny_ids,
            .pIDList = (DXGI_INFO_QUEUE_MESSAGE_ID *) params->deny_ids,
        },
    };
    IDXGIInfoQueue_PushStorageFilter(dbg->iqueue, *params->producer, &filter);

    IDXGIInfoQueue_SetMessageCountLimit(dbg->iqueue, *params->producer, -1);
    IDXGIInfoQueue_SetMessageCountLimit(dbg->iqueue, DXGI_DEBUG_DXGI, -1);

    if (leak_check) {
        hr = pDXGIGetDebugInterface(&IID_IDXGIDebug, (void **) &dbg->debug);
        if (FAILED(hr))
            PL_ERR(dbg, "Failed to get the DXGI debug interface: %s", pl_hresult_to_str(hr));
    }
#endif
}

void pl_dxgi_debug_uninit(struct dxgi_debug *dbg)
{
#ifdef PL_HAVE_DXGI_DEBUG
    if (dbg->debug) {
        // Report any leaked objects
        pl_dxgi_flush_message_queue(dbg, "After destroy");
        IDXGIDebug_ReportLiveObjects(dbg->debug, DXGI_DEBUG_ALL, DXGI_DEBUG_RLO_DETAIL);
        pl_dxgi_flush_message_queue(dbg, "After leak check");
        IDXGIDebug_ReportLiveObjects(dbg->debug, DXGI_DEBUG_ALL, DXGI_DEBUG_RLO_SUMMARY);
        pl_dxgi_flush_message_queue(dbg, "After leak summary");
    }

    SAFE_RELEASE(dbg->debug);
    SAFE_RELEASE(dbg->iqueue);
    pl_free_ptr(&dbg->msg);
#endif
}

void pl_dxgi_flush_message_queue(struct dxgi_debug *dbg, const char *header)
{
#ifdef PL_HAVE_DXGI_DEBUG
    if (!dbg->iqueue)
        return;

    static const enum pl_log_level severity_map[] = {
        [DXGI_INFO_QUEUE_MESSAGE_SEVERITY_CORRUPTION] = PL_LOG_FATAL,
        [DXGI_INFO_QUEUE_MESSAGE_SEVERITY_ERROR]      = PL_LOG_ERR,
        [DXGI_INFO_QUEUE_MESSAGE_SEVERITY_WARNING]    = PL_LOG_WARN,
        [DXGI_INFO_QUEUE_MESSAGE_SEVERITY_INFO]       = PL_LOG_DEBUG,
        [DXGI_INFO_QUEUE_MESSAGE_SEVERITY_MESSAGE]    = PL_LOG_DEBUG,
    };

    enum pl_log_level header_printed = PL_LOG_NONE;

    // After the storage limit is reached and ID3D11InfoQueue::ClearStoredMessages
    // is called message counter seems to be initialized to -1 which is quite big
    // number if we read it as uint64_t. Any subsequent call to the
    // ID3D11InfoQueue::GetNumStoredMessages will be off by one.
    // Use ID3D11InfoQueue_GetNumStoredMessagesAllowedByRetrievalFilter without
    // any filter set, which seem to be unaffected by this bug and return correct
    // number of messages.
    // IDXGIInfoQueue seems to be unaffected, but keep the same way of retrival
    uint64_t messages = IDXGIInfoQueue_GetNumStoredMessagesAllowedByRetrievalFilters(dbg->iqueue, DXGI_DEBUG_ALL);

    // Just to be on the safe side, check also for the mentioned -1 value...
    if (!messages || messages == UINT64_C(-1))
        return;

    uint64_t discarded =
        IDXGIInfoQueue_GetNumMessagesDiscardedByMessageCountLimit(dbg->iqueue, DXGI_DEBUG_ALL);
    if (discarded > dbg->last_discarded) {
        PL_WARN(dbg, "%s:", header);
        header_printed = PL_LOG_WARN;

        // Notify number of messages skipped due to the message count limit
        PL_WARN(dbg, "    (skipped %"PRIu64" debug layer messages)",
                discarded - dbg->last_discarded);
        dbg->last_discarded = discarded;
    }

    // Copy debug layer messages to libplacebo's log output
    for (uint64_t i = 0; i < messages; i++) {
        SIZE_T len;
        if (FAILED(IDXGIInfoQueue_GetMessage(dbg->iqueue, DXGI_DEBUG_ALL, i, NULL, &len)))
            goto error;

        pl_grow(NULL, &dbg->msg, len);
        DXGI_INFO_QUEUE_MESSAGE *dxgi_msg = dbg->msg;

        if (FAILED(IDXGIInfoQueue_GetMessage(dbg->iqueue, DXGI_DEBUG_ALL, i, dxgi_msg, &len)))
            goto error;

        enum pl_log_level level = PL_LOG_NONE;
        if (IsEqualGUID(&dxgi_msg->Producer, dbg->params->producer))
            level = dbg->params->log_level(dxgi_msg->ID);
        if (level == PL_LOG_NONE)
            level = severity_map[dxgi_msg->Severity];

        if (pl_msg_test(dbg->log, level)) {
            // If the header hasn't been printed, or it was printed for a lower
            // log level than the current message, print it (again)
            if (header_printed == PL_LOG_NONE || header_printed > level) {
                PL_MSG(dbg, level, "%s:", header);
                pl_log_stack_trace(dbg->log, level);
                header_printed = level;
            }

            PL_MSG(dbg, level, " %d: %.*s", (int) dxgi_msg->ID,
                   (int) dxgi_msg->DescriptionByteLength, dxgi_msg->pDescription);
        }

        if (dxgi_msg->Severity <= DXGI_INFO_QUEUE_MESSAGE_SEVERITY_ERROR)
            pl_debug_abort();
    }

error:
    IDXGIInfoQueue_ClearStoredMessages(dbg->iqueue, DXGI_DEBUG_ALL);
#endif
}

void pl_d3d11_flush_message_queue(struct d3d11_ctx *ctx, const char *header)
{
    pl_dxgi_flush_message_queue(&ctx->dbg, header);
}

HRESULT pl_d3d11_check_device_removed(struct d3d11_ctx *ctx, HRESULT hr)
{
    // This can be called before we have a device
    if (!ctx->dev)
        return hr;

    switch (hr) {
    case DXGI_ERROR_DEVICE_HUNG:
    case DXGI_ERROR_DEVICE_RESET:
    case DXGI_ERROR_DRIVER_INTERNAL_ERROR:
        ctx->is_failed = true;
        break;
    case D3DDDIERR_DEVICEREMOVED:
    case DXGI_ERROR_DEVICE_REMOVED:
        hr = ID3D11Device_GetDeviceRemovedReason(ctx->dev);
        ctx->is_failed = true;
        break;
    }
    if (ctx->is_failed)
        PL_ERR(ctx, "Device lost!");
    return hr;
}

HRESULT pl_d3d11_after_error(struct d3d11_ctx *ctx, HRESULT hr)
{
    hr = pl_d3d11_check_device_removed(ctx, hr);
    pl_d3d11_flush_message_queue(ctx, "After error");
    return hr;
}
