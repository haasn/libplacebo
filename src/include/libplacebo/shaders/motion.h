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

#ifndef LIBPLACEBO_SHADERS_MOTION_H_
#define LIBPLACEBO_SHADERS_MOTION_H_

// Motion estimation between a pair of frames.

#include <libplacebo/colorspace.h>
#include <libplacebo/dispatch.h>
#include <libplacebo/shaders.h>

PL_API_BEGIN

// Which direction(s) of flow to compute.
enum pl_motion_direction {
    PL_MOTION_FORWARD   = 1 << 0, // A -> B
    PL_MOTION_BACKWARD  = 1 << 1, // B -> A
    PL_MOTION_BOTH = PL_MOTION_FORWARD | PL_MOTION_BACKWARD,
};

// Additional motion estimation outputs to compute, besides the
// flow vectors themselves.
enum pl_motion_feature {
    PL_MOTION_GLOBAL    = 1 << 0,   // pl_motion_get_global()
};

// Tunable parameters. Kept separate from the per-call inputs so that callers
// can reuse unchanging configurations.
//
// Changing any of these between calls implicitly discards motion estimation
// state, as if `pl_motion_reset` had been called.
struct pl_motion_estimate_params {
    // Side length, in pixels, of the square blocks the search operates on.
    // Must be even. Smaller blocks track finer detail at a superlinear cost.
    int block_size_coarse;

    // Side length, in pixels, of the squares that the final flow fields may
    // be refined to. Must be in the range [1, block_size_coarse]. This is a
    // hint; the actual resolution of the flow field may be coarser than this,
    // depending on implementation details.
    int block_size_fine;

    // Number of levels in the coarse-to-fine pyramid, including the full
    // resolution level. 0 picks a value from the input resolution and
    // `block_size_coarse`.
    int pyramid_levels;

    // Search radius in pixels. `coarse` applies to only the coarsest level of
    // the image pyramid. `fine` applies to all other levels of the image pyramid.
    // It is intended that `coarse` > `fine`, since that would allow the coarsest
    // level to detect large motion. If `pyramid_levels` == 1, we use `search_radius_fine` on the only image pyramid level.
    int search_radius_coarse;
    int search_radius_fine;

    // If nonzero, vectors whose quality is below this threshold are blended
    // with those of higher quality around them. Valid range is [0,1].
    float inpaint_threshold;

    // If set below 1.0, estimate motion at a reduced scale. Useful as a
    // speed vs quality trade-off. Must be in the range [0.5, 1.0].
    float scale;

    // Radius over which the flow quality is averaged, as a fraction of the
    // frame height. A setting of 0.0 is equivalent to no smoothing, while
    // a setting of 1.0 collapses to a single global quality score.
    float quality_radius;
};

#define PL_MOTION_ESTIMATE_DEFAULTS                                            \
    .block_size_coarse      = 8,                                               \
    .block_size_fine        = 1,                                               \
    .pyramid_levels         = 0,                                               \
    .search_radius_coarse   = 4,                                               \
    .search_radius_fine     = 1,                                               \
    .inpaint_threshold      = 0.35,                                            \
    .scale                  = 1.0,                                             \
    .quality_radius         = 6.25e-2,

#define pl_motion_estimate_params(...)                                         \
    (&(struct pl_motion_estimate_params) {                                     \
        PL_MOTION_ESTIMATE_DEFAULTS __VA_ARGS__})

PL_API extern const struct pl_motion_estimate_params
    pl_motion_estimate_default_params;

// One frame of the pair to estimate motion between.
struct pl_motion_estimate_frame {
    pl_tex tex;   // must be sampleable
    uint64_t sig; // must uniquely identify this frame
    struct pl_color_repr repr;
    struct pl_color_space color;

    // If nonzero, the upscaling factor that was applied to `tex`, relative
    // to the original source frame. The motion estimation resolution is
    // automatically lowered to account for the difference.
    float src_scale;
};

// Per-call inputs to pl_motion_estimate()
struct pl_motion_estimate_input {
    // Must be the same GPU `dispatch` was created with.
    pl_gpu gpu;

    // Used to allocate and execute every internal pass.
    pl_dispatch dispatch;

    // The frame pair to estimate motion between.
    struct pl_motion_estimate_frame a; // earlier frame
    struct pl_motion_estimate_frame b; // later frame

    // Direction(s) of flow to compute. Must be non-zero.
    enum pl_motion_direction direction;

    // Optional extra set of features to compute.
    enum pl_motion_feature features;

    // Persistent state. This is owned by the caller and must be freed using
    // `pl_shader_obj_destroy`. May point at NULL on first use.
    pl_shader_obj *state;
};

#define pl_motion_estimate_input(...)                                          \
    (&(struct pl_motion_estimate_input) {__VA_ARGS__})

// Estimate motion between `input->a` and `input->b`.
//
// This invalidates any prior flow field contained in `input->state`. However,
// if `input->a` matches the prior call's `input->b`, information is re-used
// from the previous output to improve the quality of the flow vectors.
//
// Returns false on failure.
PL_API bool pl_motion_estimate(const struct pl_motion_estimate_input *input,
                               const struct pl_motion_estimate_params *params);

// Discard all temporal state. After this call, the `uint64_t sig` associated
// with each subsequent frame may alias those of frames before the reset.
PL_API void pl_motion_reset(pl_shader_obj state);

// Returns the flow field for a single direction, or NULL. The returned
// texture is owned by the state object and must not be modified by the caller,
// nor used after another `pl_motion_estimate` or `pl_motion_reset` call.
//
// This is a four component float texture, with the following layout:
//
//   .xy  The displacement `vec2(mv.x, mv.y)` in pixels from the earlier frame
//        to the later frame (or from the later frame to the earlier frame, for
//        PL_MOTION_BACKWARD). In other words, if the field holds `d` at
//        position `p`, the content at source frame location `p` corresponds
//        to `p + d` in the target frame.
//
//   .z   The quality of the vector, from 1.0 for high quality to 0.0 for low
//        quality vectors. Occluded vectors also have a lowered quality.
//
//   .w   How much of the vector was found at its own position, rather than
//        filled in from the coarser levels around it, from 1.0 for found to
//        0.0 for filled in vectors.
//
// Warning: The scale of the flow field may not match the scale of the input
// frames, and should be multiplied by the factors from pl_motion_scale().
//
// This texture may, in general, also have a size that differs from the
// effective flow resolution. However, the effective granularity is guaranteed
// to lie somewhere in the range [block_size_fine, block_size_coarse].
//
// `tex->params` provides the exact dimensions and format.
PL_API pl_tex pl_motion_get_flow(pl_shader_obj state,
                                 enum pl_motion_direction dir);

// Returns the buffer holding the global motion model of the frame pair, or
// NULL. The returned buffer is owned by the state object.
//
// The corresponding (PL_DESC_BUF_STORAGE) layout is:
//
//     layout(std430) buffer {
//         mat2  global_matrix;     // offset 0
//         vec2  global_offset;     // offset 16
//         float global_confidence; // offset 24
//     };
//
// The global motion vector at a position `p` of the frame, in normalized
// coordinates from -1.0 to 1.0, is `global_matrix * p + global_offset`. It
// points from frame A to frame B; negate it for the backward direction.
//
// `global_confidence` is the mean quality of the (non-occluded) vectors.
//
// See pl_motion_get_flow(), pl_motion_scale(), PL_MOTION_GLOBAL.
PL_API pl_buf pl_motion_get_global_buf(pl_shader_obj state);

// Returns the scaling factors to adapt the flow field (as returned by
// `pl_motion_get_flow` and `pl_motion_get_global{,_buf}`) to an arbitrary
// frame of size `w x h`.
//
// Returns false if no motion has been estimated.
PL_API bool pl_motion_scale(pl_shader_obj state, int w, int h,
                            float *scale_x, float *scale_y);

// Helper to read and access the last global motion buffer from the GPU.
// Returns the global motion at the center of the frame (`global_offset`),
// or false if no global motion is available.
//
// Note: This will block until the result is available, and should therefore
// be avoided except as a debugging aid.
PL_API bool pl_motion_get_global(pl_shader_obj state, float *out_x,
                                 float *out_y, float *out_confidence);

// Algorithm used for frame interpolation when enabled.
enum pl_frame_interp_algo {
    // Every pixel is gathered from both frames, along the motion vectors
    // estimated locally at its position.
    PL_FRAME_INTERP_GATHER = 0,

    // A naive frame mixing algorithm that simply samples from the source
    // frames, offset by the global motion vector. Should be avoided for
    // anything except static pans.
    PL_FRAME_INTERP_GLOBAL_MOTION,

    // --- Debugging aids to visualize the flow field and metadata

    // Visualize the flow field using the Middlebury color wheel, with the
    // magnitude of the motion as saturation.
    PL_FRAME_INTERP_VISUALIZE,

    // Visualize the flow quality of the forward and backward fields, in
    // magenta and cyan respectively.
    PL_FRAME_INTERP_QUALITY,

    // Visualize the occlusion maps of the forward and backward fields, in
    // magenta and cyan respectively.
    PL_FRAME_INTERP_OCCLUSION,

    PL_FRAME_INTERP_ALGO_COUNT,
};

struct pl_frame_interp_params {
    // Frame interpolation algorithm to use.
    enum pl_frame_interp_algo algo;

    // Motion estimation parameters to use for this frame pair.
    struct pl_motion_estimate_params motion;

    // Motion interpolation strength, as a threshold of the frame's motion
    // estimation quality. Higher values result in trusting the motion vectors
    // more often, while lower values (below 0.0) do the opposite.
    //
    // A value of 1.0 enables the motion interpolation for all scenes,
    // regardless of the motion estimation quality. A value of -1.0 disables
    // the motion interpolation completely, resulting in a pure frame blend.
    //
    // The default of 0.0 is fairly conservative and roughly neutral. Set this
    // slightly higher (e.g. to 0.25) to gain interpolation PSNR at the cost of
    // increased artifacts.
    float strength;

    // --- PL_FRAME_INTERP_GATHER only

    // Augment the local flow fields by iteratively following the local
    // motion vectors. Helps pick up intermediate locations of fast-moving
    // small objects, at the cost of increasing execution time.
    //
    // A value of 0 disables this. Odd numbers are recommended.
    int trace_steps;
};

#define PL_FRAME_INTERP_DEFAULTS                                               \
    .algo       = PL_FRAME_INTERP_GATHER,                                      \
    .motion     = {PL_MOTION_ESTIMATE_DEFAULTS},                               \
    .strength   = 0.0f,                                                        \
    .trace_steps = 3,

#define pl_frame_interp_params(...)                                            \
    (&(struct pl_frame_interp_params) {PL_FRAME_INTERP_DEFAULTS __VA_ARGS__})

PL_API extern const struct pl_frame_interp_params
    pl_frame_interp_default_params;

// Per-call inputs.
struct pl_frame_interp_input {
    // --- Inputs used for motion estimation, see pl_motion_estimate_input
    pl_gpu gpu;
    pl_dispatch dispatch;
    pl_shader_obj *state;

    struct pl_motion_estimate_frame a; // earlier frame
    struct pl_motion_estimate_frame b; // later frame

    // --- Frame interpolation inputs

    // Position of the synthesized frame between `a` and `b`, in [0, 1]. 0.0
    // corresponds to `a`, 1.0 corresponds to `b`.
    float t;

    // Color space to emit the synthesized frame in. Both frames are converted
    // to this color space before being combined, so this should generally be
    // a linear light space.
    struct pl_color_space out_color;
};

#define pl_frame_interp_input(...)                                             \
    (&(struct pl_frame_interp_input) {__VA_ARGS__})

// Synthesize the frame at `input->t` between `input->a` and `input->b`,
// estimating motion between the two frames as needed. Repeated calls for the
// same pair of frames reuse the motion estimate.
//
// Returns the result as `vec4 color`, using `input->out_color`, with
// premultiplied alpha. The output size matches that of the input textures.
//
// Returns false on failure.
PL_API bool pl_shader_frame_interp(pl_shader sh,
                                   const struct pl_frame_interp_input *input,
                                   const struct pl_frame_interp_params *params);

PL_API_END

#endif // LIBPLACEBO_SHADERS_MOTION_H_
