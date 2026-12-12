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

#include <spirv_cross_c.h>

#include "hlsl.h"

static SpvExecutionModel stage_to_spv(enum glsl_shader_stage stage)
{
    static const SpvExecutionModel spv_execution_model[] = {
        [GLSL_SHADER_VERTEX]   = SpvExecutionModelVertex,
        [GLSL_SHADER_FRAGMENT] = SpvExecutionModelFragment,
        [GLSL_SHADER_COMPUTE]  = SpvExecutionModelGLCompute,
    };
    return spv_execution_model[stage];
}

#define SC(cmd)                                                             \
    do {                                                                    \
        spvc_result res = (cmd);                                            \
        if (res != SPVC_SUCCESS) {                                          \
            pl_err(log, "%s: %s (%d) (%s:%d)",                              \
                   #cmd, sc ? spvc_context_get_last_error_string(sc) : "",  \
                   res, __FILE__, __LINE__);                                \
            goto error;                                                     \
        }                                                                   \
    } while (0)

// Some decorations, like SpvDecorationNonWritable, are actually found on the
// members of a buffer block, rather than the buffer block itself. If all
// members have a certain decoration, SPIRV-Cross considers it to apply to the
// buffer block too, which determines things like whether a SRV or UAV is used
// for an SSBO. This function checks if SPIRV-Cross considers a decoration to
// apply to a buffer block.
static spvc_result buffer_block_has_decoration(spvc_compiler sc_comp,
                                               spvc_variable_id id,
                                               SpvDecoration decoration,
                                               bool *out)
{
    const SpvDecoration *decorations;
    size_t num_decorations = 0;

    spvc_result res = spvc_compiler_get_buffer_block_decorations(sc_comp, id,
        &decorations, &num_decorations);
    if (res != SPVC_SUCCESS)
        return res;

    for (size_t j = 0; j < num_decorations; j++) {
        if (decorations[j] == decoration) {
            *out = true;
            return res;
        }
    }

    *out = false;
    return res;
}

static bool set_hlsl_reg_bindings(pl_log log,
                                  const struct pl_hlsl_params *params,
                                  spvc_context sc,
                                  spvc_compiler sc_comp,
                                  spvc_resources resources,
                                  spvc_resource_type res_type)
{
    const spvc_reflected_resource *res_list;
    size_t res_count;

    SC(spvc_resources_get_resource_list_for_type(resources, res_type,
                                                 &res_list, &res_count));

    for (int i = 0; i < res_count; i++) {
        unsigned int binding = spvc_compiler_get_decoration(sc_comp,
            res_list[i].id, SpvDecorationBinding);
        unsigned int descriptor_set = spvc_compiler_get_decoration(sc_comp,
            res_list[i].id, SpvDecorationDescriptorSet);
        if (descriptor_set != 0)
            continue;

        bool has_cbv = false, has_sampler = false, has_srv = false, has_uav = false;
        switch (res_type) {
        case SPVC_RESOURCE_TYPE_UNIFORM_BUFFER:
            has_cbv = true;
            break;
        case SPVC_RESOURCE_TYPE_STORAGE_BUFFER:;
            bool non_writable_bb = false;
            SC(buffer_block_has_decoration(sc_comp, res_list[i].id,
                SpvDecorationNonWritable, &non_writable_bb));
            if (non_writable_bb) {
                has_srv = true;
            } else {
                has_uav = true;
            }
            break;
        case SPVC_RESOURCE_TYPE_STORAGE_IMAGE:;
            bool non_writable = spvc_compiler_has_decoration(sc_comp,
                res_list[i].id, SpvDecorationNonWritable);
            if (non_writable) {
                has_srv = true;
            } else {
                has_uav = true;
            }
            break;
        case SPVC_RESOURCE_TYPE_SEPARATE_IMAGE:
            has_srv = true;
            break;
        case SPVC_RESOURCE_TYPE_SAMPLED_IMAGE:;
            spvc_type type = spvc_compiler_get_type_handle(sc_comp,
                                                           res_list[i].type_id);
            SpvDim dimension = spvc_type_get_image_dimension(type);
            // Uniform texel buffers are technically sampled images, but they
            // aren't sampled from, so don't allocate a sampler
            if (dimension != SpvDimBuffer)
                has_sampler = true;
            has_srv = true;
            break;
        default:
            break;
        }

        struct pl_hlsl_binding bind = {
            .binding = binding,
            .cbv = has_cbv ? 0 : -1,
            .srv = has_srv ? 0 : -1,
            .uav = has_uav ? 0 : -1,
            .sampler = has_sampler ? 0 : -1,
        };
        if (!params->assign(params->priv, &bind))
            goto error;

        spvc_hlsl_resource_binding hlslbind;
        spvc_hlsl_resource_binding_init(&hlslbind);
        hlslbind.stage = stage_to_spv(params->stage);
        hlslbind.binding = binding;
        hlslbind.desc_set = descriptor_set;
        hlslbind.cbv.register_binding = PL_MAX(bind.cbv, 0);
        hlslbind.srv.register_binding = PL_MAX(bind.srv, 0);
        hlslbind.uav.register_binding = PL_MAX(bind.uav, 0);
        hlslbind.sampler.register_binding = PL_MAX(bind.sampler, 0);

        SC(spvc_compiler_hlsl_add_resource_binding(sc_comp, &hlslbind));
    }

    return true;
error:
    return false;
}

char *pl_spirv_to_hlsl(pl_log log, void *alloc, pl_str spirv,
                       const struct pl_hlsl_params *params)
{
    spvc_context sc = NULL;
    spvc_compiler sc_comp = NULL;
    const char *hlsl = NULL;
    char *out = NULL;

    SC(spvc_context_create(&sc));

    spvc_parsed_ir sc_ir;
    SC(spvc_context_parse_spirv(sc, (SpvId *) spirv.buf,
                                spirv.len / sizeof(SpvId), &sc_ir));

    SC(spvc_context_create_compiler(sc, SPVC_BACKEND_HLSL, sc_ir,
                                    SPVC_CAPTURE_MODE_TAKE_OWNERSHIP,
                                    &sc_comp));

    spvc_compiler_options sc_opts;
    SC(spvc_compiler_create_compiler_options(sc_comp, &sc_opts));

    SC(spvc_compiler_options_set_uint(sc_opts,
        SPVC_COMPILER_OPTION_HLSL_SHADER_MODEL, params->shader_model));

    // Unlike Vulkan and OpenGL, in Direct3D, the clip-space is "flipped" with
    // respect to framebuffer-space. In other words, if you render to a pixel at
    // (0, -1), you have to sample from (0, 1) to get the value back. We unflip
    // it by setting the following option, which inserts the equivalent of
    // `gl_Position.y = -gl_Position.y` into the vertex shader
    if (params->stage == GLSL_SHADER_VERTEX) {
        SC(spvc_compiler_options_set_bool(sc_opts,
            SPVC_COMPILER_OPTION_FLIP_VERTEX_Y, SPVC_TRUE));
    }

    // Bind readonly images and imageBuffers as SRVs. This is done because a lot
    // of hardware (especially FL11_x hardware) has very poor format support for
    // reading values from UAVs. It allows the common case of readonly and
    // writeonly images to support more formats, though the less common case of
    // readwrite images still requires format support for UAV loads (represented
    // by the PL_FMT_CAP_READWRITE cap in libplacebo.)
    //
    // Note that setting this option comes at the cost of GLSL support. Readonly
    // and readwrite images are the same type in GLSL, but SRV and UAV bound
    // textures are different types in HLSL, so for example, a GLSL function
    // with an image parameter may fail to compile as HLSL if it's called with a
    // readonly image and a readwrite image at different call sites.
    SC(spvc_compiler_options_set_bool(sc_opts,
        SPVC_COMPILER_OPTION_HLSL_NONWRITABLE_UAV_TEXTURE_AS_SRV, SPVC_TRUE));

    SC(spvc_compiler_install_compiler_options(sc_comp, sc_opts));

    spvc_set active = NULL;
    SC(spvc_compiler_get_active_interface_variables(sc_comp, &active));
    spvc_resources resources = NULL;
    SC(spvc_compiler_create_shader_resources_for_active_variables(
        sc_comp, &resources, active));

    // Set the HLSL registers for each resource type
    static const spvc_resource_type res_types[] = {
        SPVC_RESOURCE_TYPE_SAMPLED_IMAGE,
        SPVC_RESOURCE_TYPE_SEPARATE_IMAGE,
        SPVC_RESOURCE_TYPE_UNIFORM_BUFFER,
        SPVC_RESOURCE_TYPE_STORAGE_BUFFER,
        SPVC_RESOURCE_TYPE_STORAGE_IMAGE,
    };
    for (int i = 0; i < PL_ARRAY_SIZE(res_types); i++)
        if (!set_hlsl_reg_bindings(log, params, sc, sc_comp, resources, res_types[i]))
            goto error;

    if (params->stage == GLSL_SHADER_COMPUTE) {
        // Check if the gl_NumWorkGroups builtin is used. If it is, we have to
        // emulate it with a constant buffer, so set a CBV register for it.
        spvc_variable_id num_workgroups_id =
            spvc_compiler_hlsl_remap_num_workgroups_builtin(sc_comp);
        if (num_workgroups_id) {
            struct pl_hlsl_binding bind = {
                .binding = PL_HLSL_BINDING_NUM_WORKGROUPS,
                .cbv = 0,
                .srv = -1,
                .uav = -1,
                .sampler = -1,
            };
            if (!params->assign(params->priv, &bind))
                goto error;

            // The register is looked up by set and binding. Set 1 keeps the
            // buffer apart from the descriptors, which are all in set 0.
            spvc_hlsl_resource_binding binding;
            spvc_hlsl_resource_binding_init(&binding);
            binding.stage = stage_to_spv(params->stage);
            binding.desc_set = 1;
            binding.cbv.register_binding = bind.cbv;

            spvc_compiler_set_decoration(sc_comp, num_workgroups_id,
                                         SpvDecorationDescriptorSet,
                                         binding.desc_set);
            spvc_compiler_set_decoration(sc_comp, num_workgroups_id,
                                         SpvDecorationBinding, binding.binding);

            SC(spvc_compiler_hlsl_add_resource_binding(sc_comp, &binding));
        }
    }

    SC(spvc_compiler_compile(sc_comp, &hlsl));
    out = pl_str0dup0(alloc, hlsl);

error:
    if (sc)
        spvc_context_destroy(sc);
    return out;
}
