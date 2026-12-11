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

#include "../log.h"
#include "utils.h"

#ifdef PL_HAVE_DXGI_DEBUG
#include <dxgidebug.h>
#endif

struct dxgi_debug_params {
    const GUID *producer;

    const int *deny_ids;
    int num_deny_ids;

    // Returns the log level of a message, or PL_LOG_NONE to use its severity
    enum pl_log_level (*log_level)(int id);
};

struct dxgi_debug {
    pl_log log;
    const struct dxgi_debug_params *params;

#ifdef PL_HAVE_DXGI_DEBUG
    IDXGIDebug *debug;
    IDXGIInfoQueue *iqueue;
    uint64_t last_discarded; // Last count of discarded messages
    DXGI_INFO_QUEUE_MESSAGE *msg;
#endif
};

// Get the DXGI info queue and set it up for the debug layer described by
// `params`. With `leak_check`, pl_dxgi_debug_uninit() reports live objects.
void pl_dxgi_debug_init(struct dxgi_debug *dbg, pl_log log,
                        const struct dxgi_debug_params *params, bool leak_check);
void pl_dxgi_debug_uninit(struct dxgi_debug *dbg);

// Flush debug messages from the info queue to libplacebo's log output.
// Should be called regularly.
void pl_dxgi_flush_message_queue(struct dxgi_debug *dbg, const char *header);
