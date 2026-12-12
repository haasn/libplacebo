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

#include "../common.h"
#include "../log.h"
#include "../glsl/spirv.h"

// Value of pl_hlsl_binding.binding for the constant buffer that holds
// gl_NumWorkGroups as three uints, which the HLSL needs in place of the builtin
#define PL_HLSL_BINDING_NUM_WORKGROUPS (-1)

struct pl_hlsl_binding {
    int binding;
    int cbv;
    int srv;
    int uav;
    int sampler;
};

struct pl_hlsl_params {
    enum glsl_shader_stage stage;
    int shader_model; // The HLSL shader model times ten

    // Sets the registers of a descriptor. A failure fails the translation.
    bool (*assign)(void *priv, struct pl_hlsl_binding *binding);
    void *priv;
};

// Translate a SPIR-V module to HLSL. The result is allocated from `alloc`.
char *pl_spirv_to_hlsl(pl_log log, void *alloc, pl_str spirv,
                       const struct pl_hlsl_params *params);
