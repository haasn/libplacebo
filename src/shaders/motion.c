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

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "shaders.h"
#include "dispatch.h"
#include "shaders/motion.h"
#include "shaders/pyramid.h"

#include <libplacebo/shaders/colorspace.h>
#include <libplacebo/shaders/motion.h>
#include <libplacebo/shaders/sampling.h>

const struct pl_motion_estimate_params pl_motion_estimate_default_params = {
    PL_MOTION_ESTIMATE_DEFAULTS
};

const struct pl_frame_interp_params pl_frame_interp_default_params = {
    PL_FRAME_INTERP_DEFAULTS
};

enum dir {
    FWD      = 0,
    BWD      = 1,
    NUM_DIRS = 2,
};

static int dir_index(enum pl_motion_direction dir)
{
    switch (dir) {
    case PL_MOTION_FORWARD:  return FWD;
    case PL_MOTION_BACKWARD: return BWD;
    default:                 return -1;
    }
}

struct sh_motion_obj;
struct stage;

typedef bool (*stage_fn)(pl_dispatch dispatch, struct sh_motion_obj *obj,
                         const struct stage *s);

// Arguments for each motion estimation pass
struct stage {
    // Used as positional arguments, don't re-order
    stage_fn pass; // pass function to dispatch
    enum dir dir;  // direction it estimates
    pl_tex output; // field it writes, or NULL
    pl_tex input;  // field it reads, or NULL
    pl_tex other;  // field of the other direction it reads, or NULL

    // For the hierarchical search stages
    int level;     // level of the luma pyramids it works on

    // Only for the inline fill, see `motion_fill_inline`
    pl_tex parent;  // filled field that `input` was refined from, or NULL
    int block_size;  // pixels of `level` per vector of `input`
    int parent_size; // the same for `parent`

    // Only for the motion search, see `motion_plan`
    int radius;     // search radius, in pixels of `level`
    int bpgx, bpgy; // dimensions of the tile of blocks of each work group

    // Only for the inpainting, see `motion_inpaint`
    pl_tex_pyramid pyramid; // best vectors of the blocks of each level

    // Only for the global motion fit, see `motion_global_sum_pass`
    bool is_refit; // fits only the blocks that agree with the first fit
    pl_tex weights[NUM_DIRS]; // fields of `level` the blocks are weighted by
    pl_tex blocks_out; // also store the raw block quality here
};

// Persistent state and scratch space behind a PL_SHADER_OBJ_MOTION shader object.
struct sh_motion_obj {
    // --- Current motion estimation state metadata
    struct pl_motion_estimate_params params;

    // Current frame pair signatures and dimensions
    uint64_t sig_prev, sig_next;
    int frame_w, frame_h;

    // Directions and features the state is set up for
    enum pl_motion_direction direction;
    enum pl_motion_feature features;

    // Whether `dir` was successfully computed for the previous frame pair
    bool valid;

    // --- Inputs/outputs for the current frame pair, in each direction
    struct motion_dir {
        pl_tex_pyramid input;  // input features
        pl_buf gain;           // brightness gain (float), or NULL
        pl_tex output;         // final flow field, see `pl_motion_get_flow`
    } dir[NUM_DIRS];

    // Global motion model of the frame pair, or NULL
    pl_buf global_flow;

    // The (blurred) quality map, or NULL to use global quality alone.
    pl_tex quality;

    // Passes of the estimation, in the order they run
    PL_ARRAY(struct stage) stages;

    // Temporary textures used for intermediate results for this frame pair
    PL_ARRAY(pl_tex_pyramid) textures;

    // --- Temporary buffers used only within a motion estimation call
    struct {
        pl_buf sums;          // Sums of the global motion fit
    } scratch;

    // --- Other cached / persistent GPU objects

    // LUTs for the motion search candidate ordering
    pl_shader_obj cand_lut[2];
};

// Binds `tex` for use with `texelFetch`.
static ident_t bind_tex(pl_shader sh, const char *name, pl_tex tex)
{
    return sh_desc(sh, (struct pl_shader_desc) {
        .desc = {
            .name = name,
            .type = PL_DESC_SAMPLED_TEX,
        },
        .binding = {
            .object      = tex,
            .sample_mode = PL_TEX_SAMPLE_NEAREST,
        },
    });
}

static ident_t bind_tex_linear(pl_shader sh, const char *name, pl_tex tex,
                               ident_t *out_pos, ident_t *out_pt)
{
    return sh_bind(sh, tex, PL_TEX_ADDRESS_CLAMP, PL_TEX_SAMPLE_LINEAR, name,
                   NULL, out_pos, out_pt);
}

// Binds `tex` as a write-only storage image.
static ident_t bind_img(pl_shader sh, const char *name, pl_tex tex)
{
    return sh_desc(sh, (struct pl_shader_desc) {
        .desc = {
            .name   = name,
            .type   = PL_DESC_STORAGE_IMG,
            .access = PL_DESC_ACCESS_WRITEONLY,
        },
        .binding.object = tex,
    });
}

// Binds `buf` as a storage buffer holding `vars`.
static void bind_buf(pl_shader sh, const char *name, pl_buf buf,
                     enum pl_desc_access access,
                     const struct pl_buffer_var *vars, int num_vars)
{
    sh_desc(sh, (struct pl_shader_desc) {
        .desc = {
            .name   = name,
            .type   = PL_DESC_BUF_STORAGE,
            .access = access,
        },
        .binding.object  = buf,
        .buffer_vars     = (struct pl_buffer_var *) vars,
        .num_buffer_vars = num_vars,
    });
}

// Begins a compute shader with work groups of `bw` x `bh` threads and `shmem`
// bytes of shared memory, described by `fmt`. Returns NULL and aborts the
// shader if the GPU cannot run it.
PL_PRINTF(5, 6)
static pl_shader pass_begin(pl_dispatch dispatch, int bw, int bh, size_t shmem,
                            const char *fmt, ...)
{
    pl_shader sh = pl_dispatch_begin(dispatch);
    sh->output = PL_SHADER_SIG_NONE;

    va_list ap;
    va_start(ap, fmt);
    sh_vdescribef(sh, fmt, ap);
    va_end(ap);

    if (!sh_try_compute(sh, bw, bh, false, shmem)) {
        pl_assert(sh->info->steps.num == 1);
        PL_ERR(sh, "pl_motion_estimate: cannot run %s, it needs %dx%d threads "
                   "and %zu bytes of shared memory per work group!",
               sh->info->steps.elem[0], bw, bh, shmem);
        pl_dispatch_abort(dispatch, &sh);
        return NULL;
    }

    return sh;
}

// Partial sums of a compute shader in shared memory: `n` sums of the type
// `type` with the components `comps`, for each of `groups` groups of `parts`
// threads.
//
// Defines `void put(int group, int part, int i, T v)`, storing what thread
// `part` of a group contributes to its sum `i`, and
// `T total(int group, int i)`, adding up the contributions after a barrier.
//
// Needs `groups * parts * n` values of shared memory, which the caller
// must account for.
static void sh_partial_sums(pl_shader sh, enum pl_var_type type, uint8_t comps,
                            int groups, int parts, int n, ident_t *out_put,
                            ident_t *out_total)
{
    ident_t buf   = sh_fresh(sh, "partial_sums");
    ident_t put   = sh_fresh(sh, "put_sum");
    ident_t total = sh_fresh(sh, "total_sum");

    // clang-format off
#pragma GLSLH /* sh_partial_sums */                                             \
    @switch (type) {                                                            \
    @case PL_VAR_FLOAT:                                                         \
        #define T ${vecType: comps}                                             \
        @break;                                                                 \
    @case PL_VAR_SINT:                                                          \
        #define T ${ivecType: comps}                                            \
        @break;                                                                 \
    @default:                                                                   \
        #define T ${uvecType: comps}                                            \
        @break;                                                                 \
    @}                                                                          \
    shared T $buf[${const int: groups * parts * n}];                            \
    void $put(int group, int part, int i, T v) {                                \
        $buf[(group * ${const int: n} + i) * ${const int: parts} + part] = v;   \
    }                                                                           \
    T $total(int group, int i) {                                                \
        int base = (group * ${const int: n} + i) * ${const int: parts};         \
        T sum = $buf[base];                                                     \
        for (int k = 1; k < ${const int: parts}; k++)                           \
            sum += $buf[base + k];                                              \
        return sum;                                                             \
    }                                                                           \
    #undef T
    // clang-format on

    *out_put   = put;
    *out_total = total;
}

// Don't reduce image pyramid to a size that is too small to recover motion.
#define MIN_COARSE_BLOCKS 3

// "Block" will be used to refer to a block of pixels that we group together
// for the motion search.
// "Tile" will be used to refer to a set of blocks that one workgroup operates
// on.
// `MOTION_BPGX` and `MOTION_BPGY` define the tile dimensions. The threads of
// a tile wait for each other at every barrier, so small tiles idle less. 7
// blocks of the default 3x3 search are 63 threads, which is one wave on AMD.
#define MOTION_BPGX 1
#define MOTION_BPGY 7

// `motion_search_pass` skips blocks with fewer than this fraction (1 / N)
// of its pixels landing inside the frame.
#define MOTION_SEARCH_MIN_INSIDE 4

// Margin by which a seed candidate of the motion search must match a block
// better than each one before it in `motion_seed_kind` to be picked, as a
// mean squared error in 8 bit code values.
#define MOTION_SEED_MARGIN 4.0f

// Relative change in brightness between two frames below which
// `motion_gain_pass` reports none. Compensating a change this small breaks
// more exact matches of unchanged content than it fixes.
#define MOTION_GAIN_DEADZONE 0.005f

// Maximum number of subblock refinement passes, see refine_plan().
#define MOTION_MAX_REFINE_PASSES 2

// Number of rings of far candidates of `motion_refine_4x4_pass`: the vectors of
// the blocks 2 and 4 blocks away along either axis. They bring back the
// motion of thin objects, which the smoothing removes from the block field
// around them.
#define MOTION_REFINE_4X4_RINGS 2

// Margin by which the vector of a neighbouring block must match a pixel better
// than the vector of its own block for `motion_refine_1x1_pass` to take it, as
// a mean squared error in 8 bit code values.
#define MOTION_REFINE_1X1_MARGIN 1.0f

// Round trip distance, in pixels, at which `motion_fill_inline` keeps
// 1/e of its confidence in a vector.
#define MOTION_FILL_INLINE_FALLOFF 4.0f

// Number of levels of blocks that `motion_inpaint` takes the vectors of
// occluded content from, the largest being 2^MOTION_INPAINT_LEVELS flow
// texels across.
#define MOTION_INPAINT_LEVELS 7

// Distance, in flow texels, over which a vector to fill in with counts as
// 1/e as visible: the further it comes from, the more visible it must be to
// win, and the less of it is mixed in.
#define MOTION_INPAINT_FALLOFF 16.0f

// Difference, in pixels, between a gathered vector and the flow field at either
// end of its trajectory at which the sample along it is trusted 1/e as much,
// plus this fraction of the length of the vector.
#define MOTION_GATHER_TOLERANCE     2.0f
#define MOTION_GATHER_TOLERANCE_REL 0.25f

// Skip candidate vectors that are within this distance of the main vector
#define MOTION_GATHER_DUPLICATE_PX 0.125f

// Number of sums of the global motion fit, see `global_sums_var`
#define MOTION_GLOBAL_SUMS 14

// Fixed point scale of the sums of the global motion fit. Integer atomics keep
// the sums independent of the order of the blocks.
#define MOTION_GLOBAL_SCALE (1 << 28)

// Side length of the work groups of `motion_global_sum_pass`
#define MOTION_GLOBAL_WORKGROUP_DIM 16

// Distance, in flow pixels, from the first fit of the global motion beyond
// which the refit leaves out a block, as moving independently of the camera.
#define MOTION_GLOBAL_INLIER_DIST 4.0f

// Pyramid level to take the quality from, for the global motion fit. Larger
// blocks are less affected by local mismatch, but too large ones lock onto
// repeating patterns too easily.
#define MOTION_GLOBAL_WEIGHT_LEVEL 2

// Minimum resolution of the blurred quality map, in texels per sigma
#define MOTION_QUALITY_TEXELS_PER_SIGMA 4

// Global confidence thresholds to treat as scene changes.
#define MOTION_SCENE_THRESHOLD_LO 0.15f
#define MOTION_SCENE_THRESHOLD_HI 0.3f

// The different seed candidates that the motion search will consider, in the
// order of preference, see `MOTION_SEED_MARGIN`.
enum motion_seed_kind {
    MOTION_SEED_PRIOR,
    MOTION_SEED_PARENT,
    MOTION_SEED_PARENT_X, // the parent's horizontal neighbour nearest the block
    MOTION_SEED_PARENT_Y, // the parent's vertical neighbour nearest the block
    MOTION_SEED_ZERO,
    MOTION_SEED_NUM,
};

// See `motion_seeds_plan`.
struct motion_seeds {
    int rank[MOTION_SEED_NUM];
    int num;
};

// Plans which of the `motion_seed_kind` a given level of the motion search
// pyramid will consider. `rank[k]` == -1 when candidate `k` will not be
// considered, `rank[k]` == index of candidate `k` in ranking of seeds that
// will be considered.
static struct motion_seeds motion_seeds_plan(bool has_parent, bool has_prior)
{
    struct motion_seeds seeds = {0};
    for (int i = 0; i < MOTION_SEED_NUM; i++)
        seeds.rank[i] = -1;

    if (has_prior)
        seeds.rank[MOTION_SEED_PRIOR] = seeds.num++;

    if (has_parent) {
        seeds.rank[MOTION_SEED_PARENT]   = seeds.num++;
        seeds.rank[MOTION_SEED_PARENT_X] = seeds.num++;
        seeds.rank[MOTION_SEED_PARENT_Y] = seeds.num++;
    }

    seeds.rank[MOTION_SEED_ZERO] = seeds.num++;

    return seeds;
}

// The size and stride of the various contents of shared memory that a motion
// search shader will use.
// "Window" will be used to refer to all of the pixels that are possible
// motion vector candidates for a given block.
// TODO: revisit strides for bank conflicts.
struct motion_shmem_layout {
    int win;          // dimensions of square window
    int win_stride;   // row stride inside a search window
    int block_stride; // stride between different windows of a tile
    size_t size;
};

// TODO: consider if we can pack multiple pixels into a single shared memory bank.
static struct motion_shmem_layout
motion_compute_shmem_layout(int block_size, int radius, int bpgx, int bpgy,
                            int nseed, bool subpixel, bool zero_mean)
{
    // The window of a sub-pixel search also covers the pixels around the
    // candidates, whose cost the fit needs.
    const int win          = block_size + 2 * (radius + subpixel);
    const int win_stride   = win | 1;
    const int block_stride = (win * win_stride) | 1;
    const int blocks       = bpgx * bpgy;

    // When `nseed` == 1, that is the case when the only seed candidate is
    // the zero vector. We do not need to score any candidates in this case.
    // Otherwise, every thread of a block scores a part of each seed (at most
    // one per pixel).
    const int parts = PL_MIN(PL_SQUARE(2 * radius + 1), PL_SQUARE(block_size));
    // The zero-mean SSD also needs the sums of the differences.
    const size_t score = nseed > 1 ? (size_t) blocks * nseed * parts
                                     * (zero_mean ? 2 : 1) : 0;

    const size_t words =
        (size_t) blocks * PL_SQUARE(block_size) // reference tile
        + (size_t) blocks * block_stride        // search windows
        + 2 * (size_t) blocks                   // cost and rank
        + (subpixel ? 4 : 0) * (size_t) blocks  // cost around the winner
        + score;                                // seed candidate scores

    return (struct motion_shmem_layout) {
        .win = win,
        .win_stride = win_stride,
        .block_stride = block_stride,
        .size = words * sizeof(uint32_t),
    };
}

// "Candidate" will be used to refer to a motion vector (a vector of (dx, dy)
// with 0 <= dx,dy <= radius) that is considered for a given block of pixels.
//
// Fills the `out` array with `(2 * radius + 1)^2` many candidate displacements
// of the search window. Candidate i will always represent the displacement at
// (out[2*i], out[2*i + 1]), and the index i will be used to make the tie
// breaking order deterministic and favoring smaller displacements.
//
// We measure the magnitude of displacements using Chebyshev distance.
static void cand_fill(int radius, int *out)
{
    int num = 0;
    for (int ring = 0; ring <= radius; ring++) {
        for (int dy = -ring; dy <= ring; dy++) {
            for (int dx = -ring; dx <= ring; dx++) {
                const int adx = abs(dx), ady = abs(dy);
                if (PL_MAX(adx, ady) != ring)
                    continue; // everything closer has already been written

                out[2 * num + 0] = dx;
                out[2 * num + 1] = dy;
                num++;
            }
        }
    }

    pl_assert(num == PL_SQUARE(2 * radius + 1)); // correct number of elements
    pl_assert(!out[0] && !out[1]); // first element of `out` is (0,0)
}

// Selects the search radius and the tile size of the motion search stage `s`,
// out of `levels`. Iteratively reduces the tile size that each workgroup will
// process until a size is found that fits in shared memory.
static bool motion_plan(pl_gpu gpu,
                        const struct pl_motion_estimate_params *params,
                        int levels, bool has_parent, struct stage *s)
{
    // See `motion_search_pass`. The prior may be missing when it runs, which
    // only takes less shared memory.
    const bool is_top = s->level == levels - 1;
    const bool is_base = s->level == 0;
    const struct motion_seeds seeds = motion_seeds_plan(has_parent, true);
    const int grid_w = s->output->params.w, grid_h = s->output->params.h;

    const int block_size = params->block_size_coarse;
    const int radius = is_top && !is_base ? params->search_radius_coarse
                                    : params->search_radius_fine;
    const int ncand = PL_SQUARE(2 * radius + 1);
    const int max_group = gpu->glsl.max_group_threads;
    const int max_x =
        gpu->glsl.max_group_size[0]; // TODO: check if this is limiting factor
    const int max_threads = PL_MIN(max_group, max_x);

    // This should not occur for any reasonable radius choice.
    const int threads_block = PL_MIN(ncand, max_threads);

    // This should not occur for any reasonable resolution of image.
    int bpgx = PL_MIN(MOTION_BPGX, grid_w);
    int bpgy = PL_MIN(MOTION_BPGY, grid_h);

    while (bpgx > 1 || bpgy > 1) {
        const struct motion_shmem_layout shmem = motion_compute_shmem_layout(
            block_size, radius, bpgx, bpgy, seeds.num, is_base, is_top);

        if (bpgx * bpgy * threads_block <= max_threads &&
            shmem.size <= gpu->glsl.max_shmem_size)
            break;

        if (bpgx >= bpgy)
            bpgx--;
        else
            bpgy--;
    }

    const struct motion_shmem_layout shmem = motion_compute_shmem_layout(
        block_size, radius, bpgx, bpgy, seeds.num, is_base, is_top);

    if (bpgx * bpgy * threads_block > max_threads) {
        PL_ERR(gpu,
               "pl_motion_estimate: search radius %d needs %d threads per work "
               "group, but this GPU supports at most %d!",
               radius, bpgx * bpgy * threads_block, max_threads);
        return false;
    }

    if (shmem.size > gpu->glsl.max_shmem_size) {
        PL_ERR(gpu,
               "pl_motion_estimate: block size %d with search radius %d needs "
               "%zu bytes of shared memory per work group, but this GPU "
               "provides only %zu!",
               block_size, radius, shmem.size, gpu->glsl.max_shmem_size);
        return false;
    }

    s->radius = radius;
    s->bpgx   = bpgx;
    s->bpgy   = bpgy;
    return true;
}

// Number of levels to use in the absence of a user provided value.
static int levels_auto(int w, int h, int block_size)
{
    const int min_size = MIN_COARSE_BLOCKS * block_size;
    int levels = 1;
    while (PL_MIN((w + 1) / 2, (h + 1) / 2) >= min_size) {
        w = (w + 1) / 2;
        h = (h + 1) / 2;
        levels++;
    }
    return levels;
}

static int pyramid_num_levels(int w, int h,
                              const struct pl_motion_estimate_params *params)
{
    if (!params->pyramid_levels)
        return levels_auto(w, h, params->block_size_coarse);

    return PL_MIN(params->pyramid_levels, pl_pyramid_max_levels(w, h));
}

static void motion_uninit(pl_gpu gpu, void *ptr)
{
    struct sh_motion_obj *obj = ptr;
    for (enum dir d = 0; d < NUM_DIRS; d++) {
        pl_pyramid_destroy(gpu, &obj->dir[d].input);
        pl_buf_destroy(gpu, &obj->dir[d].gain);
    }
    for (int i = 0; i < obj->textures.num; i++)
        pl_pyramid_destroy(gpu, &obj->textures.elem[i]);
    pl_free(obj->textures.elem);
    pl_free(obj->stages.elem);
    pl_buf_destroy(gpu, &obj->global_flow);
    pl_buf_destroy(gpu, &obj->scratch.sums);
    for (int i = 0; i < PL_ARRAY_SIZE(obj->cand_lut); i++)
        pl_shader_obj_destroy(&obj->cand_lut[i]);
    memset(obj, 0, sizeof(*obj));
}

// Drop everything that only makes sense in the context of a particular frame
// sequence. Invalidates but does not release allocated GPU buffers.
static void invalidate_temporal(pl_gpu gpu, struct sh_motion_obj *obj,
                                const char *reason)
{
    PL_DEBUG(gpu, "pl_motion: discarding temporal state: %s", reason);

    obj->sig_prev = obj->sig_next = 0;
    obj->valid = false;
}

static int scaled_size(int size, float scale)
{
    return lrintf(fmaxf(size * scale, 1.0f));
}

void pl_motion_reset(pl_shader_obj state)
{
    struct sh_motion_obj *obj = SH_OBJ_LOOKUP(state, PL_SHADER_OBJ_MOTION,
                                              struct sh_motion_obj);
    if (!obj)
        return;

    invalidate_temporal(state->gpu, obj, "reset by application");
}

pl_tex pl_motion_get_flow(pl_shader_obj state, enum pl_motion_direction dir)
{
    struct sh_motion_obj *obj = SH_OBJ_LOOKUP(state, PL_SHADER_OBJ_MOTION,
                                              struct sh_motion_obj);
    // `dir` cannot name `PL_MOTION_BOTH`, we can only return one flow field.
    const int d = dir_index(dir);
    if (!obj || d < 0 || !obj->valid || !(obj->direction & dir))
        return NULL;

    return obj->dir[d].output;
}

bool pl_motion_scale(pl_shader_obj state, int w, int h,
                     float *scale_x, float *scale_y)
{
    struct sh_motion_obj *obj = SH_OBJ_LOOKUP(state, PL_SHADER_OBJ_MOTION,
                                              struct sh_motion_obj);
    if (!obj || !obj->valid)
        return false;

    *scale_x = (float) w / obj->frame_w;
    *scale_y = (float) h / obj->frame_h;
    return true;
}

ident_t sh_motion_flow(pl_shader sh, pl_shader_obj state,
                       enum pl_motion_direction dir, int w, int h)
{
    float scale_x, scale_y;
    pl_tex flow = pl_motion_get_flow(state, dir);
    if (!flow || !pl_motion_scale(state, w, h, &scale_x, &scale_y))
        return NULL_IDENT;

    ident_t sx  = sh_var_float(sh, "scale_x", scale_x, true);
    ident_t sy  = sh_var_float(sh, "scale_y", scale_y, true);
    ident_t tex = bind_tex(sh, "flow", flow);
    ident_t fn  = sh_fresh(sh, "motion_flow");
    // clang-format off
#pragma GLSLP /* sh_motion_flow */                                              \
    #define $fn(pos) (textureLod($tex, pos, 0.0) * vec4($sx, $sy, 1.0, 1.0))
    // clang-format on
    return fn;
}

pl_buf pl_motion_get_global_buf(pl_shader_obj state)
{
    struct sh_motion_obj *obj = SH_OBJ_LOOKUP(state, PL_SHADER_OBJ_MOTION,
                                              struct sh_motion_obj);
    if (!obj || !(obj->features & PL_MOTION_GLOBAL) || !obj->valid)
        return NULL;

    return obj->global_flow;
}

struct global_buf_data {
    float global_mat[2][2];
    float global_off[2];
    float global_conf;
};

#define GLOBAL_BUF_NUM_VARS 3
static const struct pl_buffer_var global_buf_vars[GLOBAL_BUF_NUM_VARS] = {
#define VAR(field, dim, cols) {                                                 \
    .var = {                                                                    \
        .name  = #field,                                                        \
        .type  = PL_VAR_FLOAT,                                                  \
        .dim_v = dim,                                                           \
        .dim_m = cols,                                                          \
        .dim_a = 1,                                                             \
    },                                                                          \
    .layout = {                                                                 \
        .offset = offsetof(struct global_buf_data, field),                      \
        .size   = sizeof(((struct global_buf_data *) NULL)->field),             \
        .stride = dim * sizeof(float),                                          \
    },                                                                          \
}
    VAR(global_mat,  2, 2),
    VAR(global_off,  2, 1),
    VAR(global_conf, 1, 1),
#undef VAR
};

ident_t sh_motion_global(pl_shader sh, pl_shader_obj state, int w, int h,
                         ident_t *out_conf)
{
    float scale_x, scale_y;
    pl_buf global = pl_motion_get_global_buf(state);
    if (!global || !pl_motion_scale(state, w, h, &scale_x, &scale_y)) {
        PL_ERR(sh, "sh_motion_global: no global motion estimate available!");
        return NULL_IDENT;
    }

    pl_assert(global->params.size >= sizeof(struct global_buf_data));

    bind_buf(sh, "global_motion_desc", global, PL_DESC_ACCESS_READONLY,
             global_buf_vars, GLOBAL_BUF_NUM_VARS);

    ident_t sx = sh_var_float(sh, "scale_x", scale_x, true);
    ident_t sy = sh_var_float(sh, "scale_y", scale_y, true);
    ident_t gm = sh_fresh(sh, "global_motion");
    // clang-format off
#pragma GLSLH /* sh_motion_global */                                            \
    vec2 $gm(vec2 pos)                                                          \
    {                                                                           \
        vec2 p = 2.0 * pos - vec2(1.0);                                         \
        return vec2($sx, $sy) * (global_mat * p + global_off);                  \
    }

    // clang-format on
    if (out_conf) {
        *out_conf = sh_fresh(sh, "global_conf");
        GLSLH("#define "$" global_conf\n", *out_conf);
    }
    return gm;
}

bool pl_motion_get_global(pl_shader_obj state, float *out_x, float *out_y,
                          float *out_confidence)
{
    pl_buf global = pl_motion_get_global_buf(state);
    if (!global)
        return false;

    struct global_buf_data data;
    if (!pl_buf_read(state->gpu, global, 0, &data, sizeof(data)))
        return false;

    if (out_x)
        *out_x = data.global_off[0];
    if (out_y)
        *out_y = data.global_off[1];
    if (out_confidence)
        *out_confidence = data.global_conf;
    return true;
}

static bool params_eq(const struct pl_motion_estimate_params *a,
                      const struct pl_motion_estimate_params *b)
{
    return a->block_size_coarse == b->block_size_coarse &&
           a->block_size_fine == b->block_size_fine &&
           a->pyramid_levels == b->pyramid_levels &&
           a->search_radius_coarse == b->search_radius_coarse &&
           a->search_radius_fine == b->search_radius_fine &&
           a->inpaint_threshold == b->inpaint_threshold &&
           a->scale == b->scale &&
           a->quality_radius == b->quality_radius;
}

static bool validate(pl_gpu gpu, const struct pl_motion_estimate_input *input,
                     const struct pl_motion_estimate_params *params)
{
    if (!gpu->glsl.compute) {
        PL_ERR(gpu, "pl_motion_estimate: requires compute shader support!");
        return false;
    }

    if (!input->a.tex || !input->b.tex) {
        PL_ERR(gpu, "pl_motion_estimate: missing input texture!");
        return false;
    }

    const struct pl_tex_params *a = &input->a.tex->params;
    const struct pl_tex_params *b = &input->b.tex->params;
    if (a->w != b->w || a->h != b->h) {
        PL_ERR(gpu, "pl_motion_estimate: input dimensions differ (%dx%d vs "
               "%dx%d)!", a->w, a->h, b->w, b->h);
        return false;
    }

    if (!a->sampleable || !b->sampleable) {
        PL_ERR(gpu, "pl_motion_estimate: input textures must be sampleable!");
        return false;
    }

    if (input->a.sig == input->b.sig) {
        PL_ERR(gpu, "pl_motion_estimate: a.sig and b.sig must identify "
               "distinct frames (both 0x%llx)!",
               (unsigned long long) input->a.sig);
        return false;
    }

    if (input->direction & ~(unsigned) PL_MOTION_BOTH || !input->direction) {
        PL_ERR(gpu, "pl_motion_estimate: invalid direction %d!",
               (int) input->direction);
        return false;
    }

    if (params->block_size_coarse < 1) {
        PL_ERR(gpu, "pl_motion_estimate: block_size_coarse must be positive!");
        return false;
    }

    if (params->block_size_coarse > 64) {
        PL_ERR(gpu, "pl_motion_estimate: block_size_coarse must be <= 64!");
        return false;
    }

    if (params->block_size_coarse % 2) {
        PL_ERR(gpu, "pl_motion_estimate: block_size_coarse must be even!");
        return false;
    }

    if (params->block_size_fine < 1 ||
        params->block_size_fine > params->block_size_coarse)
    {
        PL_ERR(gpu, "pl_motion_estimate: block_size_fine must be in "
               "[1, block_size_coarse]!");
        return false;
    }

    if (params->pyramid_levels < 0) {
        PL_ERR(gpu, "pl_motion_estimate: pyramid_levels must be non-negative!");
        return false;
    }

    if (params->search_radius_coarse < 0 || params->search_radius_fine < 0) {
        PL_ERR(gpu, "pl_motion_estimate: search radii must be non-negative!");
        return false;
    }

    if (params->search_radius_coarse > 64 || params->search_radius_fine > 64) {
        PL_ERR(gpu, "pl_motion_estimate: search radii must be <= 64!");
        return false;
    }

    if (!(params->inpaint_threshold >= 0.0f && params->inpaint_threshold <= 1.0f)) {
        PL_ERR(gpu, "pl_motion_estimate: inpaint_threshold must be in [0, 1]!");
        return false;
    }

    if (params->scale < 0.5f || params->scale > 1.0f) {
        PL_ERR(gpu, "pl_motion_estimate: scale must be in [0.5, 1]!");
        return false;
    }

    return true;
}

static void fix_params(struct pl_motion_estimate_params *params)
{
    // Round to actually support refinement block sizes
    if (params->block_size_fine <= 1) {
        params->block_size_fine = 1;
    } else if (params->block_size_fine <= 4 && params->block_size_coarse > 4) {
        params->block_size_fine = 4;
    } else {
        params->block_size_fine = params->block_size_coarse;
    }
}

// Convert an input frame to luma and scale it down (if needed)
static bool convert_to_luma(pl_dispatch dispatch,
                            const struct pl_motion_estimate_frame *frame,
                            pl_tex out)
{
    struct pl_color_repr repr = frame->repr;
    struct pl_color_space color = frame->color;
    pl_color_space_infer(&color);

    pl_shader sh = pl_dispatch_begin(dispatch);
    if (!pl_shader_sample_direct(sh, pl_sample_src(
            .tex   = frame->tex,
            .new_w = out->params.w,
            .new_h = out->params.h,
        )))
    {
        pl_dispatch_abort(dispatch, &sh);
        return false;
    }

    // Decode frame to RGB if required. `pl_shader_decode_color_ex` also ensures
    // `PL_ALPHA_INDEPENDENT`, which is required by `pl_shader_extract_features`.
    pl_shader_decode_color_ex(sh, pl_color_decode_args( .repr = &repr ));

    // Convert to luma (IPT intensity). `pl_shader_extract_features` linearizes
    // for us.
    pl_shader_extract_features(sh, color);

    return pl_dispatch_finish(dispatch, pl_dispatch_params(
        .shader = &sh,
        .target = out,
    ));
}

// Layout of the gain buffer, see `motion_gain_pass`
static const struct pl_buffer_var gain_var = {
    .var = {
        .name  = "motion_gain",
        .type  = PL_VAR_FLOAT,
        .dim_v = 1,
        .dim_m = 1,
        .dim_a = 1,
    },
    .layout = {
        .offset = 0,
        .size   = sizeof(float),
        .stride = sizeof(float),
    },
};

// Returns the (float) gain factor needed to compensate for brightness changes
// between the target and the reference frame.
static ident_t get_target_gain(pl_shader sh, pl_buf gain_buf)
{
    ident_t gain = sh_fresh(sh, "gain");
    if (gain_buf) {
        bind_buf(sh, "gain_buf", gain_buf, PL_DESC_ACCESS_READONLY, &gain_var, 1);
        GLSL("float "$" = motion_gain;", gain);
    } else {
        GLSL("float "$" = 1.0;", gain);
    }

    return gain;
}

// Measures the change in brightness from `prev_tex` to `next_tex`, as on a
// fade, into the buffer `gain_buf`: the factor that brings `next_tex` to the
// brightness of `prev_tex`. It is the ratio of the mean luma of the blocks of
// `prev_tex` to that of the blocks in `next_tex` that their vectors in
// `s->input` lead to.
//
// Comparing the content that the vectors matched, instead of the means of the
// frames, keeps content that moves into or out of the frame from counting as
// a change in brightness. For the same reason, blocks whose vectors leave the
// frame are skipped, and the others are weighted by how well their textures
// match once their means are removed.
static bool motion_gain_pass(pl_dispatch dispatch, struct sh_motion_obj *obj,
                             const struct stage *s)
{
    const enum dir d = s->dir;
    const struct motion_dir *dir = &obj->dir[d];
    pl_tex prev_tex = pl_pyramid_tip(dir->input);
    pl_tex next_tex = pl_pyramid_tip(obj->dir[!d].input);
    pl_buf gain_buf = dir->gain;

    const int bs      = obj->params.block_size_coarse;
    const int tex_w   = prev_tex->params.w, tex_h  = prev_tex->params.h;
    const int grid_w  = s->input->params.w, grid_h = s->input->params.h;
    const int threads = 64;

    // SSD of a block at which a block without any texture counts half: a
    // mean squared error of 4 code values (8 bit) per pixel.
    const float flat = 4.0f * bs * bs / (255.0f * 255.0f);

    pl_shader sh = pass_begin(dispatch, threads, 1,
                              threads * sizeof(float[2]),
                              "motion brightness gain (%dx%d blocks)", grid_w,
                              grid_h);
    if (!sh)
        return false;

    ident_t prev    = bind_tex(sh, "prev", prev_tex);
    ident_t flow_in = bind_tex(sh, "flow_in", s->input);
    bind_buf(sh, "gain_out", gain_buf, PL_DESC_ACCESS_WRITEONLY, &gain_var, 1);
    ident_t next    = bind_tex_linear(sh, "next", next_tex, NULL, NULL);
    if (!next) {
        pl_dispatch_abort(dispatch, &sh);
        return false;
    }

    // Weighted sums of the block means of `prev` and `next`
    ident_t put_means, total_means;
    sh_partial_sums(sh, PL_VAR_FLOAT, 0x3, 1, threads, 1, &put_means,
                    &total_means);

    // clang-format off
#pragma GLSL /* motion_gain_pass */                                             \
    const int bs    = ${const int: bs};                                         \
    vec2 tex_size   = vec2(${int: tex_w}, ${int: tex_h});                       \
    ivec2 grid_size = ivec2(${int: grid_w}, ${int: grid_h});                    \
    int tid = int(gl_LocalInvocationIndex);                                     \
    vec2 sum = vec2(0.0);                                                       \
    /* A single work group shares all blocks among its threads. */              \
    int num_blocks = grid_size.x * grid_size.y;                                 \
    for (int i = tid; i < num_blocks; i += ${const int: threads}) {             \
        ivec2 flow_pos = ivec2(i % grid_size.x, i / grid_size.x);               \
        vec2 mv = texelFetch($flow_in, flow_pos, 0).xy;                         \
        vec2 luma_base = vec2(flow_pos * bs);                                   \
        vec2 to = luma_base + mv;                                               \
        vec2 end = max(luma_base, to) + float(bs);                              \
        if (any(lessThan(to, vec2(0.0))) || any(greaterThan(end, tex_size)))    \
            continue;                                                           \
                                                                                \
        vec2 mean = vec2(0.0);                                                  \
        for (int j = 0; j < bs * bs; j++) {                                     \
            ivec2 off = ivec2(j % bs, j / bs);                                  \
            vec2 luma_pos = luma_base + vec2(off);                              \
            mean.x += texelFetch($prev, ivec2(luma_pos), 0).r;                  \
            vec2 uv = (luma_pos + 0.5 + mv) / tex_size;                         \
            mean.y += textureLod($next, uv, 0.0).r;                             \
        }                                                                       \
        mean /= float(bs * bs);                                                 \
                                                                                \
        /* How far the textures of the two blocks differ, relative to how much  \
         * texture there is. */                                                 \
        float ssd = 0.0, energy = 0.0;                                          \
        for (int j = 0; j < bs * bs; j++) {                                     \
            ivec2 off = ivec2(j % bs, j / bs);                                  \
            vec2 luma_pos = luma_base + vec2(off);                              \
            float r = texelFetch($prev, ivec2(luma_pos), 0).r - mean.x;         \
            vec2 uv = (luma_pos + 0.5 + mv) / tex_size;                         \
            float t = textureLod($next, uv, 0.0).r - mean.y;                    \
            ssd += (r - t) * (r - t);                                           \
            energy += r * r + t * t;                                            \
        }                                                                       \
        sum += mean / (1.0 + ssd / (0.1 * energy + ${const float: flat}));      \
    }                                                                           \
                                                                                \
    $put_means(0, tid, 0, sum);                                                 \
    barrier();                                                                  \
    if (tid == 0) {                                                             \
        sum = $total_means(0, 0);                                               \
        float change = sum.x / max(sum.y, 1e-6) - 1.0;                          \
        const float deadzone = ${const float: MOTION_GAIN_DEADZONE};            \
        float excess = max(abs(change) - deadzone, 0.0);                        \
        change = sign(change) * excess;                                         \
        motion_gain = 1.0 + change;                                             \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader        = &sh,
        .dispatch_size = { 1, 1, 1 },
    ));
}

static void cand_lut_fill(void *data, const struct sh_lut_params *params)
{
    const struct stage *s = params->priv;
    cand_fill(s->radius, data);
}

enum motion_prior {
    MOTION_PRIOR_SAME,   // the same direction, of the previous frame pair
    MOTION_PRIOR_NEGATE, // the opposite direction, from the same frame
    MOTION_PRIOR_INVERT, // the opposite direction, from the other frame
};

// Dispatches the motion search shader for every block of `s->output`.
//
// Uses the sum of squared distances (SSD) to compute the most likely
// motion vector that describes the motion of a block of pixels from one
// frame to the next. The search is seeded by the vectors of `s->input`,
// if not NULL.
static bool motion_search_pass(pl_dispatch dispatch, struct sh_motion_obj *obj,
                               const struct stage *s)
{
    pl_gpu gpu = pl_dispatch_gpu(dispatch);
    const enum dir d = s->dir;
    const int level = s->level;
    const struct motion_dir *dir = &obj->dir[d];
    pl_tex prev_tex = dir->input.elem[level];
    pl_tex next_tex = obj->dir[!d].input.elem[level];
    pl_tex parent_tex = s->input;

    // The top level has no vectors of a coarser level to start from,
    // so it compares the blocks without their means: a change in
    // brightness between the frames, as on a fade, otherwise outweighs
    // the match of the content. Its vectors then measure that change,
    // which the levels below compensate.
    const bool is_top = level == dir->input.num - 1;
    const bool is_base = level == 0;
    const bool is_coarsest = is_top && !is_base;
    pl_buf gain_buf = is_top ? NULL : dir->gain;

    // Seed the motion search using the prior at the corresponding
    // level of the motion search pyramid.
    enum motion_prior prior_kind = MOTION_PRIOR_SAME;
    if (d == FWD && obj->valid) {
        prior_kind = MOTION_PRIOR_NEGATE;
    } else if (d == BWD) {
        prior_kind = MOTION_PRIOR_INVERT;
    }

    const bool use_prior = prior_kind != MOTION_PRIOR_SAME || obj->valid;
    pl_tex prior_tex = use_prior ? s->other : NULL;

    const struct motion_seeds seeds =
        motion_seeds_plan(parent_tex != NULL, prior_tex != NULL);

    const int bs      = obj->params.block_size_coarse;
    const int r       = s->radius;
    const int bpgx    = s->bpgx, bpgy = s->bpgy;
    const int bpg     = bpgx * bpgy;
    const int ncand   = PL_SQUARE(2 * r + 1);
    const int max_threads = PL_MIN(gpu->glsl.max_group_threads,
                                   gpu->glsl.max_group_size[0]);
    const int tpb     = PL_MIN(ncand, max_threads);
    const int threads = bpg * tpb;
    const int nseed   = seeds.num;
    const int wr      = r + is_base; // radius of the search window

    // Total size of tile.
    const int ref_w = bpgx * bs, ref_h = bpgy * bs;

    const struct motion_shmem_layout shmem =
        motion_compute_shmem_layout(bs, r, bpgx, bpgy, nseed, is_base, is_top);
    const int win          = shmem.win;
    const int win_stride   = shmem.win_stride;
    const int block_stride = shmem.block_stride;

    const int tex_w  = prev_tex->params.w, tex_h  = prev_tex->params.h;
    const int grid_w = s->output->params.w, grid_h = s->output->params.h;

    pl_shader sh = pass_begin(dispatch, threads, 1, shmem.size,
                              "exhaustive motion search (%dx%d blocks, radius "
                              "%d, %d seed candidates)", bs, bs, r, nseed);
    if (!sh)
        return false;

    // Fetch the luma 2x2 texels at a time: the cost of the search is mostly
    // that of its texture fetches.
    const int units = bs * bs / 4; // fetches per block
    const int parts = PL_MIN(tpb, units); // threads scoring a block's seeds

    PL_DEBUG(sh, "pl_motion_estimate: searching %dx%d -> %dx%d blocks: block "
             "size %d, radius %d, %d candidates, %dx%d block tile, %d threads, "
             "%zu bytes of shared memory",
             tex_w, tex_h, grid_w, grid_h, bs, r, ncand, bpgx, bpgy, threads,
             shmem.size);

    // The rank of a candidate is its index in the LUT, derived from its thread
    // index, so the reduction can minimize the rank to resolve ties
    // deterministically.
    ident_t cand = sh_lut(sh, sh_lut_params(
        .object   = &obj->cand_lut[is_coarsest],
        .var_type = PL_VAR_SINT,
        .lut_type = SH_LUT_UNIFORM,
        .method   = SH_LUT_NONE,
        .width    = ncand,
        .comps    = 2,
        .fill     = cand_lut_fill,
        .priv     = (void *) s,
    ));

    if (!cand) {
        PL_ERR(sh, "pl_motion_estimate: failed uploading candidate LUT!");
        goto error;
    }

    // Describe the textures for the reference frames and motion vector output.
    ident_t prev      = bind_tex(sh, "prev", prev_tex);
    ident_t next      = bind_tex(sh, "next", next_tex);
    ident_t prev_quad = sh_tex_quad(sh, 0x1, prev, &prev_tex->params);
    ident_t next_quad = sh_tex_quad(sh, 0x1, next, &next_tex->params);
    ident_t flow_out  = bind_img(sh, "flow_out", s->output);
    ident_t gain      = get_target_gain(sh, gain_buf);

    // Bind the flow field of the previous motion search image pyramid level,
    // unless this is the coarsest (first) level of the motion search.
    const bool has_parent = parent_tex != NULL;
    const int parent_w = has_parent ? parent_tex->params.w : 0;
    const int parent_h = has_parent ? parent_tex->params.h : 0;
    const int rank_parent = seeds.rank[MOTION_SEED_PARENT];
    const int rank_x      = seeds.rank[MOTION_SEED_PARENT_X];
    const int rank_y      = seeds.rank[MOTION_SEED_PARENT_Y];
    ident_t parent = NULL_IDENT;
    if (has_parent) {
        parent = bind_tex(sh, "parent", parent_tex);
    }

    // Bind the flow field of the same motion search image pyramid level that
    // provides the temporal prior. Don't bind anything when there is no usable
    // prior available (upon a cold start, after a reset, or a change in motion
    // estimation direction).
    const bool has_prior = prior_tex != NULL;
    const int prior_w = has_prior ? prior_tex->params.w : 0;
    const int prior_h = has_prior ? prior_tex->params.h : 0;
    const int rank_prior = seeds.rank[MOTION_SEED_PRIOR];
    const bool is_prior_negated = prior_kind != MOTION_PRIOR_SAME;
    const bool is_prior_inverted = prior_kind == MOTION_PRIOR_INVERT;
    ident_t prior = NULL_IDENT;
    if (has_prior) {
        prior = bind_tex(sh, "prior", prior_tex);
    }

    // Partial SSD of each seed candidate of each block of the tile, one per
    // thread of the block, and of the differences themselves for the
    // zero-mean SSD. Not needed if there is only a single candidate.
    ident_t put_sum2 = NULL_IDENT, total_sum2 = NULL_IDENT;
    ident_t put_sum  = NULL_IDENT, total_sum  = NULL_IDENT;
    if (nseed > 1) {
        sh_partial_sums(sh, PL_VAR_UINT, 0x1, bpg, parts, nseed, &put_sum2,
                        &total_sum2);
        if (is_top) {
            sh_partial_sums(sh, PL_VAR_SINT, 0x1, bpg, parts, nseed, &put_sum,
                            &total_sum);
        }
    }

    // clang-format off
#pragma GLSLH /* motion_search_pass */                                          \
    /* Shared memory allocations and helper functions.                          \
     * TODO: see if we can convert to int8 luma beforehand, or if we can pack   \
     * multiple texels into a single load or shared memory bank. */             \
                                                                                \
    const int bs           = ${const int: bs};                                  \
    const int tpb          = ${const int: tpb};                                 \
    const int nseed        = ${const int: nseed};                               \
    const int wr           = ${const int: wr};                                  \
    const int win          = ${const int: win};                                 \
    const int win_stride   = ${const int: win_stride};                          \
    const int block_stride = ${const int: block_stride};                        \
    const ivec2 tile_size  = ivec2(${const int: bpgx}, ${const int: bpgy});     \
    const int bpg          = ${const int: bpg};                                 \
    const int ref_w        = ${const int: ref_w};                               \
    const int ref_h        = ${const int: ref_h};                               \
                                                                                \
    ivec2 tex_size    = ivec2(${int: tex_w}, ${int: tex_h});                    \
    ivec2 grid_size   = ivec2(${int: grid_w}, ${int: grid_h});                  \
    ivec2 parent_size = ivec2(${int: parent_w}, ${int: parent_h});              \
    ivec2 prior_size  = ivec2(${int: prior_w}, ${int: prior_h});                \
                                                                                \
    /* All pixels of the tile in the reference frame. */                        \
    shared int sRef[ref_w * ref_h];                                             \
    /* Search windows in the target frame for each block of the tile. */        \
    shared int sTgt[bpg * block_stride];                                        \
    /* Minimum cost of all candidates for each block. */                        \
    shared uint best_cost[bpg];                                                 \
    /* Deterministic tie breaking rank. */                                      \
    shared uint best_rank[bpg];                                                 \
    @if (is_base) {                                                             \
        /* Cost one pixel before and after the winner of each block, on x and   \
         * then on y. */                                                        \
        shared uint near_cost[4 * bpg];                                         \
        int luma8b(float x) {                                                   \
            return int(round(clamp(x, 0.0, 1.0) * 255.0));                      \
        }                                                                       \
    @}                                                                          \
    ivec4 luma8b(vec4 x) {                                                      \
        return ivec4(round(clamp(x, 0.0, 1.0) * 255.0));                        \
    }                                                                           \
                                                                                \
    @if (has_parent) {                                                          \
        /* Use the winning motion search candidate from the previous motion     \
         * search pyramid level. We assume that the resolution of the image     \
         * pyramid could be perfectly halved at each level, and that block      \
         * (x,y) in the parent level corresponds to blocks (i,j) in the current \
         * level for i in {2*x, 2*x+1}, j in {2*y, 2*y+1}. */                   \
        ivec2 parent_seed(ivec2 flow_pos) {                                     \
            ivec2 parent_pos = clamp(flow_pos / 2, ivec2(0), parent_size - 1);  \
            /* Multiply by two to account for change in scale between pyramid   \
             * levels. */                                                       \
            return 2 * ivec2(texelFetch($parent, parent_pos, 0).xy);            \
        }                                                                       \
    @}                                                                          \
                                                                                \
    @if (has_prior) {                                                           \
        /* Use the vector of the corresponding block in the same motion search  \
         * pyramid level of the prior field, see `motion_prior`. */             \
        ivec2 prior_seed(ivec2 flow_pos) {                                      \
            ivec2 prior_pos = clamp(flow_pos, ivec2(0), prior_size - 1);        \
            vec2 mv = texelFetch($prior, prior_pos, 0).xy;                      \
            @if (is_prior_inverted) {                                           \
                /* The prior field maps its blocks onto the frame of this       \
                 * search. Find the block that lands on this one, i.e. solve    \
                 * `center = q + mv(q)` for `q`, by fixed point iteration. */   \
                vec2 center = (vec2(flow_pos) + 0.5) * float(bs);               \
                for (int i = 0; i < 2; i++) {                                   \
                    ivec2 q = ivec2(floor((center - mv) / float(bs)));          \
                    q = clamp(q, ivec2(0), prior_size - 1);                     \
                    mv = texelFetch($prior, q, 0).xy;                           \
                }                                                               \
            @}                                                                  \
            @if (is_prior_negated)                                              \
                mv = -mv;                                                       \
            return ivec2(round(mv));                                            \
        }                                                                       \
    @}                                                                          \
                                                                                \
    /* Sum of the (squared) differences between `a` and `b`. */                 \
    void sqdiff(ivec4 a, ivec4 b, inout int sum, inout uint sum2) {             \
        ivec4 d  = a - b;                                                       \
        uvec4 d2 = uvec4(d * d);                                                \
        sum  +=  d.x +  d.y +  d.z +  d.w;                                      \
        sum2 += d2.x + d2.y + d2.z + d2.w;                                      \
    }                                                                           \
                                                                                \
    /* The SSD of a block without the difference of the two blocks' means,      \
     * from the sum of its differences: sum((d - mean(d))^2). */                \
    uint zero_mean_ssd(uint ssd, int sum) {                                     \
        float dc = float(sum) * float(sum) / float(bs * bs);                    \
        return ssd - min(ssd, uint(dc));                                        \
    }                                                                           \
                                                                                \
    /* Whether each pixel of the 2x2 quad at `luma_pos` is outside the frame */ \
    ivec4 outside_quad(ivec2 luma_pos) {                                        \
        uvec2 size = uvec2(tex_size);                                           \
        uvec4 x = uvec4(luma_pos.xxxx + ivec4(0, 1, 0, 1));                     \
        uvec4 y = uvec4(luma_pos.yyyy + ivec4(0, 0, 1, 1));                     \
        ivec4 out_x = ivec4(greaterThanEqual(x, uvec4(size.x)));                \
        ivec4 out_y = ivec4(greaterThanEqual(y, uvec4(size.y)));                \
        return out_x | out_y;                                                   \
    }                                                                           \
                                                                                \
    /* Sum of squared differences between reference block `b` and the block     \
     * at `offset` within its search window in shared memory. */                \
    uint window_ssd(int b, ivec2 offset) {                                      \
        const int bs2 = bs * bs;                                                \
        int bx = b % tile_size.x;                                               \
        int by = b / tile_size.x;                                               \
        int ref_base = (by * ref_w + bx) * bs;                                  \
        int tgt_base = b * block_stride + offset.x;                             \
        uint ssd = 0u;                                                          \
        int sum = 0, n = 0;                                                     \
        for (int i = 0; i < bs; i++) {                                          \
            int ref_row = ref_base + i * ref_w;                                 \
            int tgt_row = tgt_base + (offset.y + i) * win_stride;               \
            for (int j = 0; j < bs; j++) {                                      \
                int t = sTgt[tgt_row + j];                                      \
                int inside = int(t >= 0);                                       \
                int diff = (sRef[ref_row + j] - t) * inside;                    \
                ssd += uint(diff * diff);                                       \
                sum += diff;                                                    \
                n += inside;                                                    \
            }                                                                   \
        }                                                                       \
                                                                                \
        /* A block that mostly leaves the frame cannot be reasonably matched. */\
        if (${const int: MOTION_SEARCH_MIN_INSIDE} * n < bs2)                   \
            return 0xFFFFFFFEu; /* still preferred over no result */            \
        if (n < bs2) {                                                          \
            float scale = float(bs2) / float(n);                                \
            ssd = uint(float(ssd) * scale);                                     \
            sum = int(float(sum) * scale);                                      \
        }                                                                       \
        @if (is_top)                                                            \
            ssd = zero_mean_ssd(ssd, sum);                                      \
        return ssd;                                                             \
    }                                                                           \
                                                                                \
    /* Returns seed candidate `i` of block `flow_pos`. */                       \
    ivec2 seed_candidate(ivec2 flow_pos, int i) {                               \
        @if (has_parent) {                                                      \
            if (i == ${const int: rank_parent})                                 \
                return parent_seed(flow_pos);                                   \
            /* The adjacent block towards the centre of the parent has the same \
             * parent, so only the one on the opposite side has a different one \
             * to seed with. */                                                 \
            ivec2 side = 2 * (flow_pos & 1) - 1;                                \
            if (i == ${const int: rank_x})                                      \
                return parent_seed(flow_pos + ivec2(side.x, 0));                \
            if (i == ${const int: rank_y})                                      \
                return parent_seed(flow_pos + ivec2(0, side.y));                \
        @}                                                                      \
        @if (has_prior) {                                                       \
            if (i == ${const int: rank_prior})                                  \
                return prior_seed(flow_pos);                                    \
        @}                                                                      \
        return ivec2(0);                                                        \
    }
    // clang-format on

    // clang-format off
#pragma GLSL /* motion_search_pass */                                           \
    uint tid = gl_LocalInvocationIndex;                                         \
    int b  = int(tid) / tpb;  /* block within the tile */                       \
    int c0 = int(tid) % tpb;  /* first candidate of thread */                   \
    /* The block of pixels within the window this thread will search. */        \
    int bx = b % tile_size.x;                                                   \
    int by = b / tile_size.x;                                                   \
    ivec2 tile = ivec2(gl_WorkGroupID.xy) * tile_size;                          \
    /* The index of this thread's block of pixels within the grid of blocks. */ \
    ivec2 flow_pos = tile + ivec2(bx, by);                                      \
                                                                                \
    if (tid < uint(bpg)) {                                                      \
        best_cost[tid] = 0xFFFFFFFFu;                                           \
        best_rank[tid] = 0xFFFFFFFFu;                                           \
    }                                                                           \
                                                                                \
    /* Score the seed candidates of this thread's block. Each thread of the     \
     * block sums a share of its pixels, read from the textures, so that none   \
     * has to wait for another. */                                              \
    ivec2 seed = ivec2(0);                                                      \
    @if (nseed > 1) {                                                           \
        ivec2 sd[nseed];                                                        \
        int psum[nseed];                                                        \
        uint psum2[nseed];                                                      \
        for (int i = 0; i < nseed; i++) {                                       \
            sd[i] = seed_candidate(flow_pos, i);                                \
            psum[i]  = 0;                                                       \
            psum2[i] = 0u;                                                      \
        }                                                                       \
        const int row_quads = bs / 2;                                           \
        for (int j = c0; j < bs * bs / 4; j += tpb) {                           \
            ivec2 quad = ivec2(j % row_quads, j / row_quads);                   \
            ivec2 luma_pos = flow_pos * bs + 2 * quad;                          \
            ivec4 ref_px = luma8b($prev_quad(luma_pos));                        \
            for (int i = 0; i < nseed; i++) {                                   \
                ivec4 tgt_px = luma8b($gain * $next_quad(luma_pos + sd[i]));    \
                sqdiff(ref_px, tgt_px, psum[i], psum2[i]);                      \
            }                                                                   \
        }                                                                       \
        if (c0 < ${const int: parts}) {                                         \
            for (int i = 0; i < nseed; i++) {                                   \
                $put_sum2(b, c0, i, psum2[i]);                                  \
                @if (is_top)                                                    \
                    $put_sum(b, c0, i, psum[i]);                                \
            }                                                                   \
        }                                                                       \
    @}                                                                          \
                                                                                \
    /* Load block from reference image into shared memory. We clamp coordinates \
     * and pad partial blocks that extend past the image boundaries. */         \
    const uint ref_quads    = uint(ref_w * ref_h / 4);                          \
    const int ref_row_quads = ref_w / 2;                                        \
    for (uint i = tid; i < ref_quads; i += ${const uint: threads}) {            \
        ivec2 elem = 2 * ivec2(int(i) % ref_row_quads, int(i) / ref_row_quads); \
        ivec4 px = luma8b($prev_quad(tile * bs + elem));                        \
        int j = elem.y * ref_w + elem.x;                                        \
        sRef[j]             = px.x;                                             \
        sRef[j + 1]         = px.y;                                             \
        sRef[j + ref_w]     = px.z;                                             \
        sRef[j + ref_w + 1] = px.w;                                             \
    }                                                                           \
                                                                                \
    /* Pick the seed candidate with the lowest SSD as the search center. */     \
    @if (nseed > 1) {                                                           \
        barrier();                                                              \
        const uint margin = ${const uint: MOTION_SEED_MARGIN * bs * bs};        \
        uint best_ssd = 0xFFFFFFFFu;                                            \
        for (int i = 0; i < nseed; i++) {                                       \
            uint ssd = $total_sum2(b, i);                                       \
            @if (is_top)                                                        \
                ssd = zero_mean_ssd(ssd, $total_sum(b, i));                     \
            if (ssd + margin < best_ssd) {                                      \
                best_ssd = ssd;                                                 \
                seed = sd[i];                                                   \
            }                                                                   \
        }                                                                       \
    @}                                                                          \
                                                                                \
    /* Load the search window of this thread's block from the target image into \
     * shared memory. Pad rows of the search window in shared memory to avoid   \
     * bank conflicts. */                                                       \
    ivec2 luma_base = flow_pos * bs + seed - wr;                                \
    int win_base    = b * block_stride;                                         \
    const int win_quads     = win * win / 4;                                    \
    const int win_row_quads = win / 2;                                          \
    for (int i = c0; i < win_quads; i += tpb) {                                 \
        ivec2 elem = 2 * ivec2(i % win_row_quads, i / win_row_quads);           \
        ivec4 px = luma8b($gain * $next_quad(luma_base + elem));                \
        /* Mark offscreen pixels (via the sign bit) */                          \
        px |= -outside_quad(luma_base + elem);                                  \
        int j = win_base + elem.y * win_stride + elem.x;                        \
        sTgt[j]                  = px.x;                                        \
        sTgt[j + 1]              = px.y;                                        \
        sTgt[j + win_stride]     = px.z;                                        \
        sTgt[j + win_stride + 1] = px.w;                                        \
    }                                                                           \
    barrier();  /* make sure all elements are loaded into shared memory */      \
                                                                                \
    /* Compute the sum of squared differences (SSD) of all candidates of each   \
     * block. One thread loads all elements of a given candidate. */            \
    uint best = 0xFFFFFFFFu, rank = 0xFFFFFFFFu;                                \
    for (int c = c0; c < ${const int: ncand}; c += tpb) {                       \
        ivec2 cand_offset = $cand(c);                                           \
        /* Change the candidate offset into coordinates within the window */    \
        cand_offset += wr;                                                      \
        uint ssd = window_ssd(b, cand_offset);                                  \
        /* For when a thread computes SSD of multiple candidates. */            \
        /* Strictly lower, so the order of candidates breaks ties. */           \
        if (ssd < best) {                                                       \
            best = ssd;                                                         \
            rank = uint(c);                                                     \
        }                                                                       \
    }                                                                           \
                                                                                \
    /* Reduce over SSD cost. */                                                 \
    atomicMin(best_cost[b], best);                                              \
    barrier();                                                                  \
    /* Reduce over rank for deterministic minimum */                            \
    if (best == best_cost[b])                                                   \
        atomicMin(best_rank[b], rank);                                          \
    barrier();                                                                  \
    ivec2 winner = $cand(int(best_rank[b]));                                    \
    @if (is_base) {                                                             \
        for (int i = c0; i < 4; i += tpb) {                                     \
            ivec2 adj = winner + (2 * (i % 2) - 1) * ivec2(1 - i / 2, i / 2);   \
            near_cost[4 * b + i] = window_ssd(b, adj + wr);                     \
        }                                                                       \
        barrier();                                                              \
    @}                                                                          \
    if (c0 == 0 && all(lessThan(flow_pos, grid_size))) {                        \
        vec2 mv = vec2(seed + winner);                                          \
        @if (is_base) {                                                         \
            /* Move to the vertex of the parabola through the cost of the       \
             * winner and of its two neighbours, separately for each axis. It   \
             * is within half a pixel if the winner is the lowest of the three, \
             * which the neighbours outside of the search need not respect. */  \
            vec2 prev = vec2(near_cost[4 * b], near_cost[4 * b + 2]);           \
            vec2 next = vec2(near_cost[4 * b + 1], near_cost[4 * b + 3]);       \
            vec2 curv = prev + next - vec2(2.0 * float(best_cost[b]));          \
            vec2 off  = 0.5 * (prev - next) / max(curv, vec2(1.0));             \
            mv += clamp(off, vec2(-0.5), vec2(0.5));                            \
        @}                                                                      \
        imageStore($flow_out, flow_pos, vec4(mv, 0.0, 0.0));                    \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader        = &sh,
        .dispatch_size = {
            PL_DIV_UP(grid_w, bpgx),
            PL_DIV_UP(grid_h, bpgy),
            1,
        },
    ));

error:
    pl_dispatch_abort(dispatch, &sh);
    return false;
}

// Replace every block's motion vector of `s->input` with one derived from the
// surrounding 3x3 neighbourhood of blocks, to suppress vectors that the search
// got wrong, into `s->output`.
static bool motion_smooth_pass(pl_dispatch dispatch, struct sh_motion_obj *obj,
                               const struct stage *s)
{
    const enum dir d = s->dir;
    const int level = s->level;
    const struct motion_dir *dir = &obj->dir[d];
    pl_tex prev_tex = dir->input.elem[level];
    pl_tex next_tex = obj->dir[!d].input.elem[level];
    const bool is_top = level == dir->input.num - 1;
    pl_buf gain_buf = is_top ? NULL : dir->gain;

    const int bs     = obj->params.block_size_coarse;
    const int grid_w = s->output->params.w, grid_h = s->output->params.h;
    const int tex_w  = prev_tex->params.w, tex_h  = prev_tex->params.h;

    // A work group covers `gx` x `gy` blocks, with one thread per row. Every
    // other row of a block tells the candidates apart as well as all of them,
    // so each thread takes half of an even row.
    const int gx = PL_CLAMP(64 / bs, 1, 8), gy = 4;
    const int bw = gx * bs, bh = gy;
    const size_t shmem = bw * bh * 8 * sizeof(float);

    pl_shader sh = pass_begin(dispatch, bw, bh, shmem,
                              "motion vector smoothing (3x3, %dx%d blocks)",
                              grid_w, grid_h);
    if (!sh)
        return false;

    ident_t flow_in    = bind_tex(sh, "flow_in", s->input);
    ident_t flow_out   = bind_img(sh, "flow_out", s->output);
    ident_t load_block = sh_tex_load_block(sh, 3, 3, 0x3, flow_in,
                                           &s->input->params);
    ident_t prev       = bind_tex(sh, "prev", prev_tex);
    ident_t gain       = get_target_gain(sh, gain_buf);

    // The vectors are fractional
    ident_t next_pt, next = bind_tex_linear(sh, "next", next_tex, NULL,
                                            &next_pt);
    if (!next)
        goto error;

    // SSD of each neighbour over each row of each block of the group
    ident_t put_sum, total_sum;
    sh_partial_sums(sh, PL_VAR_FLOAT, 0x1, gx * gy, bs, 8, &put_sum, &total_sum);

    // clang-format off
#pragma GLSL /* motion_smooth_pass */                                           \
    const int bs           = ${const int: bs};                                  \
    const int span         = bs / 2;                                            \
    const ivec2 group_size = ivec2(${const int: gx}, ${const int: gy});         \
    ivec2 grid_size = ivec2(${int: grid_w}, ${int: grid_h});                    \
    ivec2 tex_size  = ivec2(${int: tex_w}, ${int: tex_h});                      \
    ivec2 tid       = ivec2(gl_LocalInvocationID.xy);                           \
    int row         = tid.x % bs;                                               \
    ivec2 group_pos = ivec2(tid.x / bs, tid.y);                                 \
    ivec2 flow_pos  = ivec2(gl_WorkGroupID.xy) * group_size + group_pos;        \
    int group       = tid.y * group_size.x + tid.x / bs;                        \
                                                                                \
    /* The 3x3 neighbourhood around this block, clamped. */                     \
    vec2 mv[9];                                                                 \
    $load_block(flow_pos - 1, mv);                                              \
                                                                                \
    /* Take the vector of the neighbour that matches the block best. Every      \
     * thread matches its share of the block against the vectors of the 8       \
     * neighbours. The block's own vector is left out: the search already       \
     * preferred it over every vector it tried, usually including those of      \
     * the neighbours, so it would win exactly where its match is               \
     * ambiguous. */                                                            \
    float ssd[8];                                                               \
    for (int k = 0; k < 8; k++)                                                 \
        ssd[k] = 0.0;                                                           \
    for (int j = 0; j < span; j++) {                                            \
        ivec2 off = ivec2(j + (row & 1) * span, row & ~1);                      \
        ivec2 luma_pos = min(flow_pos * bs + off, tex_size - 1);                \
        float r = texelFetch($prev, luma_pos, 0).r;                             \
        vec2 center = vec2(luma_pos) + vec2(0.5);                               \
        for (int k = 0; k < 8; k++) {                                           \
            vec2 v = mv[k < 4 ? k : k + 1].xy;                                  \
            float t = $gain * textureLod($next, (center + v) * $next_pt, 0.0).r;\
            float d = r - t;                                                    \
            ssd[k] += d * d;                                                    \
        }                                                                       \
    }                                                                           \
    for (int k = 0; k < 8; k++)                                                 \
        $put_sum(group, row, k, ssd[k]);                                        \
    barrier();                                                                  \
                                                                                \
    if (all(lessThan(flow_pos, grid_size)) && row == 0) {                       \
        /* Without any neighbour inside the grid, keep the block's vector. */   \
        vec2 best = mv[4].xy;                                                   \
        float best_ssd = 1e30;                                                  \
        for (int k = 0; k < 8; k++) {                                           \
            int i = k < 4 ? k : k + 1;                                          \
            ivec2 neigh = flow_pos + ivec2(i % 3, i / 3) - 1;                   \
            float sum = $total_sum(group, k);                                   \
            ivec2 clamped = clamp(neigh, ivec2(0), grid_size - 1);              \
            bool inside = all(equal(neigh, clamped));                           \
            if (inside && sum < best_ssd) {                                     \
                best = mv[i].xy;                                                \
                best_ssd = sum;                                                 \
            }                                                                   \
        }                                                                       \
                                                                                \
        imageStore($flow_out, flow_pos, vec4(best, 0.0, 0.0));                  \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .dispatch_size = {
            PL_DIV_UP(grid_w, gx),
            PL_DIV_UP(grid_h, gy),
            1,
        },
    ));

error:
    pl_dispatch_abort(dispatch, &sh);
    return false;
}

// Writes a vector for every 4x4 sub-block of `s->output`: of the vectors of the
// 3x3 blocks around it in `s->input` (of `block_size_coarse` pixels squared),
// and of `MOTION_REFINE_4X4_RINGS` rings of blocks further away, the one that
// best matches the sub-block and a border of one pixel around it. The vector of
// the sub-block's own block is preferred by a margin of one code value (8 bit).
static bool
motion_refine_4x4_pass(pl_dispatch dispatch, struct sh_motion_obj *obj,
                       const struct stage *s)
{
    const enum dir d = s->dir;
    const struct motion_dir *dir = &obj->dir[d];
    pl_tex prev_tex = pl_pyramid_base(dir->input);
    pl_tex next_tex = pl_pyramid_base(obj->dir[!d].input);
    pl_buf gain_buf = dir->gain;

    const int bs     = obj->params.block_size_coarse;
    const int tex_w  = prev_tex->params.w, tex_h  = prev_tex->params.h;
    const int grid_w = s->input->params.w, grid_h = s->input->params.h;
    const int sub_w  = s->output->params.w, sub_h  = s->output->params.h;
    const int sub    = 4, win = sub + 2;
    const int ncand  = 9 + 4 * MOTION_REFINE_4X4_RINGS;

    pl_shader sh = pass_begin(dispatch, 8, 8, 0,
                              "motion vector refinement (4x4, %dx%d)", sub_w,
                              sub_h);
    if (!sh)
        return false;

    ident_t flow_in    = bind_tex(sh, "flow_in", s->input);
    ident_t flow_out   = bind_img(sh, "flow_out", s->output);
    ident_t prev       = bind_tex(sh, "prev", prev_tex);
    ident_t next       = bind_tex(sh, "next", next_tex);
    ident_t load_block = sh_tex_load_block(sh, win, win, 0x1, prev,
                                           &prev_tex->params);
    ident_t block_ssd  = sh_block_ssd(sh, win, win, 0, next, &next_tex->params);
    ident_t gain       = get_target_gain(sh, gain_buf);

    // clang-format off
#pragma GLSL /* motion_refine_4x4_pass */                                       \
    const int bs    = ${const int: bs};                                         \
    const int sub   = ${const int: sub};                                        \
    const int win   = ${const int: win};                                        \
    const int ncand = ${const int: ncand};                                      \
    ivec2 tex_size  = ivec2(${int: tex_w}, ${int: tex_h});                      \
    ivec2 grid_size = ivec2(${int: grid_w}, ${int: grid_h});                    \
    ivec2 sub_size  = ivec2(${int: sub_w}, ${int: sub_h});                      \
    ivec2 flow_pos = ivec2(gl_GlobalInvocationID.xy);                           \
    if (all(lessThan(flow_pos, sub_size))) {                                    \
        /* Origin of the sub-block in the frame, and the block its centre is    \
         * in. */                                                               \
        ivec2 luma_base = flow_pos * sub;                                       \
        ivec2 center    = min(luma_base + sub / 2, tex_size - 1);               \
        ivec2 in_pos    = center / bs;                                          \
        float ref_px[win * win];                                                \
        $load_block(luma_base - 1, ref_px);                                     \
                                                                                \
        /* The own block first, then its neighbours, then the far rings. */     \
        const ivec2 cand[ncand] = ivec2[ncand](                                 \
            ivec2( 0,  0),                                                      \
            ivec2(-1, -1), ivec2( 0, -1), ivec2( 1, -1), ivec2(-1,  0),         \
            ivec2( 1,  0), ivec2(-1,  1), ivec2( 0,  1), ivec2( 1,  1)          \
        @for (r < MOTION_REFINE_4X4_RINGS) {                                    \
            , ivec2(0, -(2 << @r)), ivec2(-(2 << @r), 0),                       \
              ivec2(2 << @r, 0), ivec2(0, 2 << @r)                              \
        @}                                                                      \
        );                                                                      \
                                                                                \
        /* Costs are mean squared errors over the window, times 255. */         \
        const float margin = ${const float: 1.0f / 255.0f};                     \
        const float scale  = ${const float: 255.0f / (win * win)};              \
        vec2 best = vec2(0.0), own = vec2(0.0), last = vec2(0.0);               \
        float best_cost = 1e9;                                                  \
        for (int k = 0; k < ncand; k++) {                                       \
            /* The others pay the margin: none can beat what is within it. */   \
            if (k > 0 && best_cost <= margin)                                   \
                break;                                                          \
                                                                                \
            ivec2 neigh = clamp(in_pos + cand[k], ivec2(0), grid_size - 1);     \
            vec2 mv = texelFetch($flow_in, neigh, 0).xy;                        \
                                                                                \
            /* Most candidates repeat the own, the previous or the best one. */ \
            vec2 d0 = mv - own, d1 = mv - last, d2 = mv - best;                 \
            vec3 sq_dist = vec3(dot(d0, d0), dot(d1, d1), dot(d2, d2));         \
            if (k > 0 && any(lessThan(sq_dist, vec3(0.01))))                    \
                continue;                                                       \
            if (k == 0)                                                         \
                own = mv;                                                       \
            last = mv;                                                          \
                                                                                \
            /* A candidate is dropped as soon as it has lost. */                \
            float pay = k == 0 ? 0.0 : margin;                                  \
            float limit = (best_cost - pay) / scale;                            \
            vec2 to = vec2(luma_base - 1) + mv;                                 \
            float ssd = $block_ssd(ref_px, to, $gain, limit);                   \
            float cost = pay + scale * ssd;                                     \
            if (cost < best_cost) {                                             \
                best_cost = cost;                                               \
                best = mv;                                                      \
            }                                                                   \
        }                                                                       \
        imageStore($flow_out, flow_pos, vec4(best, 0.0, 0.0));                  \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = sub_w,
        .height = sub_h,
    ));
}

// Writes a vector for every pixel of `s->output`, which has the dimensions of
// `prev_tex`: the vector of the pixel's block in `s->input` (of `bs` pixels
// squared), or that of one of the 8 neighbouring blocks if it matches the 3x3
// pixels around the pixel better by more than `MOTION_REFINE_1X1_MARGIN`.
static bool
motion_refine_1x1_pass(pl_dispatch dispatch, struct sh_motion_obj *obj,
                       const struct stage *s)
{
    const enum dir d = s->dir;
    const struct motion_dir *dir = &obj->dir[d];
    pl_tex prev_tex = pl_pyramid_base(dir->input);
    pl_tex next_tex = pl_pyramid_base(obj->dir[!d].input);
    pl_buf gain_buf = dir->gain;

    // Refines the output of the 4x4 pass, if there is one
    const int bs     = PL_MIN(obj->params.block_size_coarse, 4);
    const int tex_w  = s->output->params.w, tex_h  = s->output->params.h;
    const int grid_w = s->input->params.w, grid_h = s->input->params.h;

    // SSD over the 9 pixels of the window, in units of the luma textures
    const float margin = MOTION_REFINE_1X1_MARGIN * 9.0f / (255.0f * 255.0f);

    pl_shader sh = pass_begin(dispatch, 16, 16, 0,
                              "motion vector refinement (1x1, %dx%d)", tex_w, tex_h);
    if (!sh)
        return false;

    ident_t flow_in    = bind_tex(sh, "flow_in", s->input);
    ident_t flow_out   = bind_img(sh, "flow_out", s->output);
    ident_t prev       = bind_tex(sh, "prev", prev_tex);
    ident_t next       = bind_tex(sh, "next", next_tex);
    ident_t load_block = sh_tex_load_block(sh, 3, 3, 0x1, prev,
                                           &prev_tex->params);
    ident_t block_ssd  = sh_block_ssd(sh, 3, 3, 0, next, &next_tex->params);
    ident_t gain       = get_target_gain(sh, gain_buf);

    // clang-format off
#pragma GLSL /* motion_refine_1x1_pass */                                       \
    ivec2 tex_size  = ivec2(${int: tex_w}, ${int: tex_h});                      \
    ivec2 grid_size = ivec2(${int: grid_w}, ${int: grid_h});                    \
    const float margin = ${const float: margin};                                \
    ivec2 luma_pos = ivec2(gl_GlobalInvocationID.xy);                           \
    if (all(lessThan(luma_pos, tex_size))) {                                    \
        ivec2 in_pos   = luma_pos / ${const int: bs};                           \
        vec2 luma_base = vec2(luma_pos - 1);                                    \
        float ref_px[9];                                                        \
        $load_block(luma_pos - 1, ref_px);                                      \
                                                                                \
        /* The vector of the pixel's own block comes first. The others pay the  \
         * margin, so none of them can win once it matches within that. */      \
        vec2 cand[9];                                                           \
        cand[0] = texelFetch($flow_in, in_pos, 0).xy;                           \
        vec2 best = cand[0];                                                    \
        float best_ssd = $block_ssd(ref_px, luma_base + best, $gain, 1e30);     \
        if (best_ssd > margin) {                                                \
            for (int k = 1; k < 9; k++) {                                       \
                int i = k <= 4 ? k - 1 : k;                                     \
                ivec2 off = ivec2(i % 3, i / 3) - 1;                            \
                ivec2 neigh = clamp(in_pos + off, ivec2(0), grid_size - 1);     \
                cand[k] = texelFetch($flow_in, neigh, 0).xy;                    \
                /* A vector equal to an earlier one cannot win. */              \
                bool dup = false;                                               \
                for (int j = 0; j < k; j++)                                     \
                    dup = dup || cand[k] == cand[j];                            \
                if (dup)                                                        \
                    continue;                                                   \
                vec2 to = luma_base + cand[k];                                  \
                float limit = best_ssd - margin;                                \
                float ssd = margin + $block_ssd(ref_px, to, $gain, limit);      \
                if (ssd < best_ssd) {                                           \
                    best = cand[k];                                             \
                    best_ssd = ssd;                                             \
                }                                                               \
            }                                                                   \
        }                                                                       \
        imageStore($flow_out, luma_pos, vec4(best, 0.0, 0.0));                  \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = tex_w,
        .height = tex_h,
    ));
}

// Returns the number of refine passes needed, and the block size of each
static int refine_plan(const struct pl_motion_estimate_params *params,
                       int plan[MOTION_MAX_REFINE_PASSES])
{
    int num = 0;
    if (params->block_size_fine <= 1 && params->block_size_coarse > 1)
        plan[num++] = 1;
    if (params->block_size_fine <= 4 && params->block_size_coarse > 4)
        plan[num++] = 4;
    pl_static_assert(MOTION_MAX_REFINE_PASSES >= 2);
    pl_assert(num <= MOTION_MAX_REFINE_PASSES);
    return num;
}

// Performs a round-trip check of `s->input` against `s->other`, and writes
// the resulting vector confidence and visibility to the output. Low-quality
// vectors are automatically replaced by higher confidence parent vectors.
static bool motion_fill_inline(pl_dispatch dispatch, struct sh_motion_obj *obj,
                               const struct stage *s)
{
    pl_tex frame = obj->dir[s->dir].input.elem[s->level];
    const int tex_w  = frame->params.w, tex_h = frame->params.h;
    const int bs     = s->block_size;
    const int grid_w = s->input->params.w, grid_h = s->input->params.h;
    const bool has_parent = s->parent != NULL;

    // Each parent vector covers `blocks` x `blocks` vectors, and is scaled by
    // `scale`: the coarse levels are filled from the level above, the refined
    // ones from the same level.
    const int blocks = s->parent_size / bs;
    const float scale = bs == obj->params.block_size_coarse ? 2.0f : 1.0f;
    const int parent_w = has_parent ? s->parent->params.w : 1;
    const int parent_h = has_parent ? s->parent->params.h : 1;

    pl_shader sh = pass_begin(dispatch, 8, 8, 0,
                              "motion inline fill (%dx%d)", grid_w, grid_h);
    if (!sh)
        return false;

    ident_t flow_in  = bind_tex(sh, "flow_in", s->input);
    ident_t other    = bind_tex(sh, "other", s->other);
    ident_t flow_out = bind_img(sh, "flow_out", s->output);
    ident_t parent   = has_parent ? bind_tex(sh, "parent", s->parent) : NULL_IDENT;

    // clang-format off
#pragma GLSL /* motion_fill_inline */                                           \
    const int bs      = ${const int: bs};                                       \
    vec2 tex_size     = vec2(${int: tex_w}, ${int: tex_h});                     \
    ivec2 grid_size   = ivec2(${int: grid_w}, ${int: grid_h});                  \
    ivec2 parent_size = ivec2(${int: parent_w}, ${int: parent_h});              \
    ivec2 flow_pos = ivec2(gl_GlobalInvocationID.xy);                           \
    if (all(lessThan(flow_pos, grid_size))) {                                   \
        vec2 mv = texelFetch($flow_in, flow_pos, 0).xy;                         \
        vec2 to = (vec2(flow_pos) + 0.5) * float(bs) + mv;                      \
                                                                                \
        /* How close the vectors of the other direction around where the        \
         * vector lands come to leading back. */                                \
        float dist = 1e30;                                                      \
        ivec2 other_base = ivec2(floor(to / float(bs) - 0.5));                  \
        for (int k = 0; k < 4; k++) {                                           \
            ivec2 off = ivec2(k & 1, k >> 1);                                   \
            ivec2 other_pos = clamp(other_base + off, ivec2(0), grid_size - 1); \
            dist = min(dist, length(mv + texelFetch($other, other_pos, 0).xy)); \
        }                                                                       \
                                                                                \
        /* The confidence is a function of the round-trip distance. */          \
        float conf = dist * ${const float: 1.0f / MOTION_FILL_INLINE_FALLOFF};  \
        conf = exp(-conf * conf);                                               \
                                                                                \
        /* The visibility of a vector is initially equal to its confidence,  */ \
        /* but vectors that leave the frame are always considered visible.   */ \
        /* `local` indicates how much of the visibility score comes from     */ \
        /* this pixel, rather than a higher pyramid level.                   */ \
        float vis = 1.0, local = 1.0;                                           \
        bool lo_inside = all(greaterThanEqual(to, vec2(0.0)));                  \
        bool hi_inside = all(lessThan(to, tex_size));                           \
        if (lo_inside && hi_inside)                                             \
            vis = conf;                                                         \
                                                                                \
        @if (has_parent) {                                                      \
            /* Filled in vectors agree with the other direction, which is    */ \
            /* filled in from the same content, whether right or not.        */ \
            ivec2 parent_max = parent_size - 1;                                 \
            ivec2 parent_pos = min(flow_pos / ${const int: blocks}, parent_max);\
            vec4 best = texelFetch($parent, parent_pos, 0);                     \
            local = best.w;                                                     \
                                                                                \
            /* The vector around the parent with the best quality as found,  */ \
            /* rather than filled in. The parent itself wins ties.           */ \
            float best_found = best.z * best.w;                                 \
            for (int k = 0; k < 8; k++) {                                       \
                int i = k < 4 ? k : k + 1;                                      \
                ivec2 off = ivec2(i % 3, i / 3) - 1;                            \
                ivec2 neigh = clamp(parent_pos + off, ivec2(0), parent_max);    \
                vec4 pv = texelFetch($parent, neigh, 0);                        \
                float f = pv.z * pv.w;                                          \
                if (f > best_found) {                                           \
                    best = pv;                                                  \
                    best_found = f;                                             \
                }                                                               \
            }                                                                   \
            best.xy *= ${const float: scale};                                   \
                                                                                \
            if (best.z > vis) {                                                 \
                float wp = best.z * (1.0 - vis);                                \
                float fr = wp / (vis + wp);                                     \
                conf  = mix(conf, min(conf, best.z), fr);                       \
                local = min(local, 1.0 - fr);                                   \
                mv = (vis * mv + wp * best.xy) / (vis + wp);                    \
            }                                                                   \
        @}                                                                      \
                                                                                \
        imageStore($flow_out, flow_pos, vec4(mv, conf, local));                 \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = grid_w,
        .height = grid_h,
    ));
}

static const struct pl_buffer_var global_sums_var = {
    .var = {
        .name  = "global_sums",
        .type  = PL_VAR_SINT,
        .dim_v = 1,
        .dim_m = 1,
        .dim_a = MOTION_GLOBAL_SUMS,
    },
    .layout = {
        .offset = 0,
        .size   = MOTION_GLOBAL_SUMS * sizeof(int32_t),
        .stride = sizeof(int32_t),
    },
};

// Reusable helper to create global motion and scratch buffers.
static bool global_buf_create(pl_gpu gpu, pl_buf *buf, size_t size,
                              bool host_readable)
{
    // .initial_data doesn't care if it is larger than .size
    static const uint32_t zero[16] = { 0 };
    pl_assert(size <= sizeof(zero));
    *buf = pl_buf_create(
        gpu, pl_buf_params(.size = size, .storable = true,
                           .host_readable = host_readable,
                           .memory_type = host_readable ? PL_BUF_MEM_AUTO
                                                        : PL_BUF_MEM_DEVICE,
                           .initial_data = zero, .debug_tag = PL_DEBUG_TAG, ));

    if (!*buf) {
        PL_ERR(gpu,
               "pl_motion_estimate: failed creating %zu byte global "
               "motion buffer!",
               size);
        return false;
    }

    return true;
}

// Adds the blocks of `s->input` to the sums of the global motion fit, weighted
// by their quality. Positions and vectors are relative to the center of the
// frame, in units of half its longer side, which keeps the sums well
// conditioned.
static bool motion_global_sum_pass(pl_dispatch dispatch,
                                   struct sh_motion_obj *obj,
                                   const struct stage *s)
{
    const int grid_w = s->input->params.w, grid_h = s->input->params.h;
    const int dim = MOTION_GLOBAL_WORKGROUP_DIM;
    const float norm = 2.0f / PL_MAX(obj->frame_w, obj->frame_h);
    // The sums are means, so that they cannot overflow
    const float scale = (float) MOTION_GLOBAL_SCALE / (2 * grid_w * grid_h);

    pl_shader sh = pass_begin(dispatch, dim, dim,
                              MOTION_GLOBAL_SUMS * sizeof(int32_t),
                              "global motion sums (%dx%d blocks)", grid_w,
                              grid_h);
    if (!sh)
        return false;

    const bool has_subgroups = sh_glsl(sh).subgroup_size > 0;
    const bool is_refit = s->is_refit;
    const int num_sums = MOTION_GLOBAL_SUMS - is_refit * 2; // no confidence
    ident_t flow_in = bind_tex(sh, "flow_in", s->input);
    ident_t other   = bind_tex(sh, "other", s->other);
    // At L0, the weights are the fields themselves, which can only be bound once
    ident_t wfwd = s->level ? bind_tex(sh, "weights_fwd", s->weights[FWD]) : flow_in;
    ident_t wbwd = s->level ? bind_tex(sh, "weights_bwd", s->weights[BWD]) : other;
    const int weights_w = s->weights[FWD]->params.w;
    const int weights_h = s->weights[FWD]->params.h;
    bind_buf(sh, "global_sums_buf", obj->scratch.sums, PL_DESC_ACCESS_READWRITE,
             &global_sums_var, 1);
    if (is_refit) {
        bind_buf(sh, "global_motion_in", obj->global_flow,
                 PL_DESC_ACCESS_READONLY, global_buf_vars, GLOBAL_BUF_NUM_VARS);
    }

    ident_t blocks_out = NULL_IDENT;
    if (s->blocks_out)
        blocks_out = bind_img(sh, "blocks_out", s->blocks_out);

    // clang-format off
#pragma GLSLH /* motion_global_sum_pass */                                      \
    const int num_sums = ${const int: num_sums};                                \
    shared int s_sums[num_sums];

#pragma GLSL /* motion_global_sum_pass */                                       \
    int tid = int(gl_LocalInvocationIndex);                                     \
    if (tid < num_sums)                                                         \
        s_sums[tid] = 0;                                                        \
    barrier();                                                                  \
                                                                                \
    ivec2 grid_size = ivec2(${int: grid_w}, ${int: grid_h});                    \
    ivec2 flow_pos  = ivec2(gl_GlobalInvocationID.xy);                          \
    vec2 size       = vec2(${int: obj->frame_w}, ${int: obj->frame_h});         \
    ivec2 fetch_pos = min(flow_pos, grid_size - ivec2(1));                      \
    vec4 flow_fwd = texelFetch($flow_in, fetch_pos, 0);                         \
    vec4 flow_bwd = texelFetch($other,   fetch_pos, 0);                         \
    flow_bwd.xy = -flow_bwd.xy;                                                 \
    bool valid = all(lessThan(flow_pos, grid_size));                            \
    /* The quality of the vectors, taken from the coarser parents */            \
    ivec2 weights_size = ivec2(${int: weights_w}, ${int: weights_h});           \
    ivec2 weights_pos = min(fetch_pos >> ${const int: s->level},                \
                            weights_size - ivec2(1));                           \
    vec4 weight_fwd = texelFetch($wfwd, weights_pos, 0);                        \
    vec4 weight_bwd = texelFetch($wbwd, weights_pos, 0);                        \
    float qf = weight_fwd.z * weight_fwd.w;                                     \
    float qb = weight_bwd.z * weight_bwd.w;                                     \
    float wf = valid ? qf : 0.0;                                                \
    float wb = valid ? qb : 0.0;                                                \
    const int bs = ${const int: obj->params.block_size_coarse};                 \
    const float scale = ${const float: scale};                                  \
    float norm = ${float: norm};                                                \
    vec2 lo = vec2(flow_pos * bs);                                              \
    vec2 hi = min(lo + vec2(bs), size);                                         \
    vec2 center = 0.5 * (lo + hi) - 0.5 * size;                                 \
    @if (is_refit) {                                                            \
        vec2 pos = center / (0.5 * size);                                       \
        vec2 fit = global_mat * pos + global_off;                               \
        const float dist = ${const float: MOTION_GLOBAL_INLIER_DIST};           \
        if (distance(flow_fwd.xy, fit) > dist)                                  \
            wf = 0.0;                                                           \
        if (distance(flow_bwd.xy, fit) > dist)                                  \
            wb = 0.0;                                                           \
    @}                                                                          \
    vec2 p = center * norm;                                                     \
    vec2 mv = (wf * flow_fwd.xy + wb * flow_bwd.xy) * norm;                     \
    float w = wf + wb;                                                          \
                                                                                \
    /* Content occluded in one direction is still seen by the other one */      \
    vec2 to   = 0.5 * (lo + hi) + flow_fwd.xy;                                  \
    vec2 from = 0.5 * (lo + hi) - flow_bwd.xy;                                  \
    bool in_fwd = valid && all(greaterThanEqual(to, vec2(0.0))) &&              \
                  all(lessThan(to, size));                                      \
    bool in_bwd = valid && all(greaterThanEqual(from, vec2(0.0))) &&            \
                  all(lessThan(from, size));                                    \
    float quality = max(in_fwd ? qf : 0.0, in_bwd ? qb : 0.0);                  \
    bool inside = in_fwd || in_bwd;                                             \
                                                                                \
    /* Every thread adds to every sum, for the subgroup operations */           \
    float sums[] = float[](                                                     \
        w,             w * p.x,        w * p.y,                                 \
        w * p.x * p.x, w * p.x * p.y,  w * p.y * p.y,                           \
        mv.x,          p.x * mv.x,     p.y * mv.x,                              \
        mv.y,          p.x * mv.y,     p.y * mv.y,                              \
        quality,       inside ? 1.0 : 0.0);                                     \
    for (int i = 0; i < num_sums; i++) {                                        \
        @if (has_subgroups) {                                                   \
            /* One thread per sum adds the total of the subgroup */             \
            float sum = subgroupAdd(sums[i]);                                   \
            if (uint(i) % gl_SubgroupSize == gl_SubgroupInvocationID)           \
                atomicAdd(s_sums[i], int(round(sum * scale)));                  \
        @} else {                                                               \
            atomicAdd(s_sums[i], int(round(sums[i] * scale)));                  \
        @}                                                                      \
    }                                                                           \
    barrier();                                                                  \
                                                                                \
    if (tid < num_sums && s_sums[tid] != 0)                                     \
        atomicAdd(global_sums[tid], s_sums[tid]);                               \
                                                                                \
    @if (blocks_out != NULL_IDENT) {                                            \
        const float scene_lo = ${const float: MOTION_SCENE_THRESHOLD_LO};       \
        const float scene_hi = ${const float: MOTION_SCENE_THRESHOLD_HI};       \
        float block_qf = in_fwd ? flow_fwd.z * flow_fwd.w : 0.0;                \
        float block_qb = in_bwd ? flow_bwd.z * flow_bwd.w : 0.0;                \
        vec2 block = vec2(max(block_qf, block_qb), inside ? 1.0 : 0.0);         \
        block.x *= smoothstep(scene_lo, scene_hi, global_conf);                 \
        if (valid)                                                              \
            imageStore($blocks_out, flow_pos, vec4(block, 0.0, 0.0));           \
    @}
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = grid_w,
        .height = grid_h,
    ));
}

// Solves the sums for the affine model of the global motion, and clears them
// for the next fit. Without any blocks to fit, the model is zero motion. The
// confidence is the mean quality of the blocks that stay in the frame, which
// is low where the frames have little in common, as at scene changes.
static bool motion_global_solve_pass(pl_dispatch dispatch,
                                     struct sh_motion_obj *obj,
                                     const struct stage *s)
{
    const bool is_refit = s->is_refit;
    const int w = obj->frame_w, h = obj->frame_h;
    const float norm = 2.0f / PL_MAX(w, h);

    pl_shader sh = pass_begin(dispatch, 1, 1, 0, "global motion solve");
    if (!sh)
        return false;

    bind_buf(sh, "global_sums_buf", obj->scratch.sums, PL_DESC_ACCESS_READWRITE,
             &global_sums_var, 1);
    bind_buf(sh, "global_motion_out", obj->global_flow,
             PL_DESC_ACCESS_WRITEONLY, global_buf_vars, GLOBAL_BUF_NUM_VARS);

    // clang-format off
#pragma GLSL /* motion_global_solve_pass */                                     \
    const int num_sums = ${const int: MOTION_GLOBAL_SUMS};                      \
    const float scale = ${const float: MOTION_GLOBAL_SCALE};                    \
    float s[num_sums];                                                          \
    /* atomicExchange() is a workaround, FXC reorders a plain load and store */ \
    for (int i = 0; i < num_sums; i++)                                          \
        s[i] = float(atomicExchange(global_sums[i], 0)) / scale;                \
                                                                                \
    /* The normal matrix, which both components share. The ridge (Tikhonov   */ \
    /* regularization) keeps the slopes near zero where the blocks do not    */ \
    /* span the frame.                                                       */ \
    float ridge = 1e-4 * s[0];                                                  \
    float a00 = s[0],         a01 = s[1], a02 = s[2];                           \
    float a11 = s[3] + ridge, a12 = s[4], a22 = s[5] + ridge;                   \
    mat3 adj = mat3(a11 * a22 - a12 * a12,                                      \
                    a02 * a12 - a01 * a22,                                      \
                    a01 * a12 - a02 * a11,                                      \
                    a02 * a12 - a01 * a22,                                      \
                    a00 * a22 - a02 * a02,                                      \
                    a01 * a02 - a00 * a12,                                      \
                    a01 * a12 - a02 * a11,                                      \
                    a01 * a02 - a00 * a12,                                      \
                    a00 * a11 - a01 * a01);                                     \
    float det = a00 * adj[0][0] + a01 * adj[0][1] + a02 * adj[0][2];            \
    vec3 cx = vec3(0.0), cy = vec3(0.0);                                        \
    if (s[0] > 1e-6 && det > 0.0) {                                             \
        cx = adj * vec3(s[6], s[7], s[8]) / det;                                \
        cy = adj * vec3(s[9], s[10], s[11]) / det;                              \
    }                                                                           \
                                                                                \
    /* From the units of the fit to normalized positions and pixels */          \
    vec2 half_size = vec2(${const float: 0.5f * w}, ${const float: 0.5f * h});  \
    global_mat = mat2(cx.y * half_size.x, cy.y * half_size.x,                   \
                      cx.z * half_size.y, cy.z * half_size.y);                  \
    global_off = vec2(cx.x, cy.x) / ${const float: norm};                       \
    @if (!is_refit)                                                             \
        global_conf = s[13] > 0.0 ? s[12] / s[13] : 0.0;
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader        = &sh,
        .dispatch_size = { 1, 1, 1 },
    ));
}

// Standard deviation of the quality blur, in blocks
static float quality_sigma(const struct sh_motion_obj *obj)
{
    const int block_px = obj->params.block_size_coarse;
    const float radius = obj->params.quality_radius;
    return radius > 0.0f ? radius * obj->frame_h / block_px : 0.0f;
}

// Even, so that the blurred texels are centered between two blocks
static int quality_scale(const struct sh_motion_obj *obj)
{
    const float sigma = quality_sigma(obj);
    if (!sigma)
        return 1; // not blurred
    const int scale = sigma / (2 * MOTION_QUALITY_TEXELS_PER_SIGMA);
    return 2 * PL_MAX(1, scale);
}

// `s->dir` indicates the direction (0=horizontal, 1=vertical).
static bool motion_quality_blur(pl_dispatch dispatch, struct sh_motion_obj *obj,
                                const struct stage *s)
{
    const int out_w = s->output->params.w;
    const int out_h = s->output->params.h;

    const float sigma   = quality_sigma(obj);
    const float falloff = sigma > 0.0f ? -0.5f / (sigma * sigma) : 0.0f;
    const int scale     = quality_scale(obj);
    const int pairs     = ceilf((3.0f * sigma + 0.5f) / 2.0f);

    const bool is_vertical = s->dir == 1;
    pl_shader sh = pass_begin(dispatch, 8, 8, 0, "motion quality blur %s",
                              is_vertical ? "vertical" : "horizontal");
    if (!sh)
        return false;

    // Mirroring the edges keeps the weights the same for every output texel
    ident_t in  = sh_bind(sh, s->input, PL_TEX_ADDRESS_MIRROR,
                          PL_TEX_SAMPLE_LINEAR, "input", NULL, NULL, NULL);
    ident_t out = bind_img(sh, "output", s->output);
    if (is_vertical) {
        bind_buf(sh, "global_motion_in", obj->global_flow,
                 PL_DESC_ACCESS_READONLY, global_buf_vars, GLOBAL_BUF_NUM_VARS);
    }

    // clang-format off
#pragma GLSL /* motion_quality_blur */                                          \
    vec2 in_size    = ${texSize: in};                                           \
    ivec2 out_size  = ivec2(${int: out_w}, ${int: out_h});                      \
    ivec2 out_pos   = ivec2(gl_GlobalInvocationID.xy);                          \
    float falloff   = ${dynamic float: falloff};                                \
    const int pairs = ${const int: pairs};                                      \
    @if (is_vertical) {                                                         \
        const vec2 dir = vec2(0.0, 1.0);                                        \
    @} else {                                                                   \
        const vec2 dir = vec2(1.0, 0.0);                                        \
    @}                                                                          \
    if (!all(lessThan(out_pos, out_size)))                                      \
        return;                                                                 \
                                                                                \
    /* Center of the output texel, in input texels */                           \
    vec2 scale  = mix(vec2(1.0), vec2(${dynamic float: scale}), dir);           \
    vec2 center = (vec2(out_pos) + vec2(0.5)) * scale;                          \
    vec2 sum = vec2(0.0);                                                       \
    for (int i = 0; i < pairs; i++) {                                           \
        /* Two adjacent taps, in a single bilinear sample */                    \
        float offset0 = 2.0 * float(i) + 0.5;                                   \
        float offset1 = offset0 + 1.0;                                          \
        float weight0 = exp(falloff * offset0 * offset0);                       \
        float weight1 = exp(falloff * offset1 * offset1);                       \
        float weight  = weight0 + weight1;                                      \
        vec2 offset   = (offset0 + weight1 / weight) * dir;                     \
        sum += weight * textureLod($in, (center - offset) / in_size, 0.0).xy;   \
        sum += weight * textureLod($in, (center + offset) / in_size, 0.0).xy;   \
    }                                                                           \
    @if (is_vertical) {                                                         \
        /* Mean over the blocks inside the frame, if there are any */           \
        float quality = sum.y > 1e-3 ? sum.x / sum.y : global_conf;             \
        imageStore($out, out_pos, vec4(quality));                               \
    @} else {                                                                   \
        imageStore($out, out_pos, vec4(sum, 0.0, 0.0));                         \
    @}
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = out_w,
        .height = out_h,
    ));
}

// 2x2 reduction pass for `motion_inpaint`
static bool motion_inpaint_reduce(pl_dispatch dispatch,
                                  struct sh_motion_obj *obj,
                                  const struct stage *s)
{
    const int in_w  = s->input->params.w,  in_h  = s->input->params.h;
    const int out_w = s->output->params.w, out_h = s->output->params.h;

    pl_shader sh = pass_begin(dispatch, 16, 16, 0,
                              "motion inpaint reduce (%dx%d)",
                              out_w, out_h);
    if (!sh)
        return false;

    ident_t flow_in  = bind_tex(sh, "flow_in",  s->input);
    ident_t flow_out = bind_img(sh, "flow_out", s->output);

    // clang-format off
#pragma GLSL /* motion_inpaint_reduce */                                        \
    ivec2 out_size = ivec2(${int: out_w}, ${int: out_h});                       \
    ivec2 in_size  = ivec2(${int: in_w},  ${int: in_h});                        \
    ivec2 flow_pos = ivec2(gl_GlobalInvocationID.xy);                           \
    if (all(lessThan(flow_pos, out_size))) {                                    \
        vec4 best = vec4(0.0, 0.0, -1.0, 0.0);                                  \
        float least = 1.0;                                                      \
        for (int j = 0; j < 4; j++) {                                           \
            ivec2 in_pos = 2 * flow_pos + ivec2(j & 1, j >> 1);                 \
            vec4 f = texelFetch($flow_in, min(in_pos, in_size - ivec2(1)), 0);  \
            least = min(least, f.z);                                            \
            if (f.z > best.z)                                                   \
                best = f;                                                       \
        }                                                                       \
        imageStore($flow_out, flow_pos, vec4(best.xyz, least));                 \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = out_w,
        .height = out_h,
    ));
}

// Fills in low-visibility vectors from their high-visibility neighbours.
static bool motion_inpaint(pl_dispatch dispatch, struct sh_motion_obj *obj,
                           const struct stage *s)
{
    const pl_tex base_tex = s->pyramid.elem[0];
    const int grid_w = s->input->params.w, grid_h = s->input->params.h;
    const int base_w = base_tex->params.w, base_h = base_tex->params.h;
    const float thresh = obj->params.inpaint_threshold;
    const int top = s->pyramid.num - 1;

    pl_shader sh = pass_begin(dispatch, 16, 16, 0,
                              "motion inpaint (%dx%d)", grid_w, grid_h);
    if (!sh)
        return false;

    ident_t flow_in  = bind_tex(sh, "flow_in",  s->input);
    ident_t flow_out = bind_img(sh, "flow_out", s->output);
    ident_t base     = bind_tex(sh, "base", base_tex);

    // One thread per 2x2 texels, which share the blocks they are filled from
    // clang-format off
#pragma GLSL /* motion_inpaint */                                               \
    ivec2 base_size = ivec2(${int: base_w}, ${int: base_h});                    \
    ivec2 grid_size = ivec2(${int: grid_w}, ${int: grid_h});                    \
    float thresh    = ${float: thresh};                                         \
    ivec2 base_pos = ivec2(gl_GlobalInvocationID.xy);                           \
    vec2 fill_mv = vec2(0.0), mv_i;                                             \
    float fill_vis = 0.0, vis_i, near_i;                                        \
    bool inside = all(lessThan(base_pos, base_size));                           \
    if (inside && texelFetch($base, base_pos, 0).w < thresh) {
    // clang-format on

    for (int i = top; i >= 0; i--) {
        pl_tex lvl_tex = s->pyramid.elem[i];
        ident_t lvl = i ? bind_tex(sh, "lvl", lvl_tex) : base;
        ident_t vis_quad = i ? sh_tex_quad(sh, 0x4, lvl, &lvl_tex->params)
                             : NULL_IDENT;
        const int lvl_w = lvl_tex->params.w, lvl_h = lvl_tex->params.h;
        // The blocks of level `i` span 2^(i + 1) texels
        const float falloff = expf(-(float) (2 << i) / MOTION_INPAINT_FALLOFF);

        // clang-format off
#pragma GLSL /* motion_inpaint */                                               \
        {                                                                       \
            ivec2 lmax = ivec2(${int: lvl_w - 1}, ${int: lvl_h - 1});           \
            @if (i > 0) {                                                       \
            const float lvl_scale = ${const float: 1.0f / (1 << i)};            \
            vec2 q = (vec2(base_pos) + 0.5) * lvl_scale - 0.5;                  \
            ivec2 q0 = ivec2(floor(q));                                         \
            vec2 f = q - vec2(q0);                                              \
            vec4 vq = $vis_quad(q0);                                            \
            vec2 wx = vec2(1.0 - f.x, f.x), wy = vec2(1.0 - f.y, f.y);          \
            vec4 wq = vec4(wx, wx) * vec4(wy.xx, wy.yy) * (vq + 1e-3);          \
            int best = 0;                                                       \
            for (int j = 1; j < 4; j++) {                                       \
                if (wq[j] > wq[best])                                           \
                    best = j;                                                   \
            }                                                                   \
            ivec2 off = ivec2(best & 1, best >> 1);                             \
            ivec2 lvl_pos = clamp(q0 + off, ivec2(0), lmax);                    \
            vis_i = vq[best];                                                   \
            @} else {                                                           \
            ivec2 lvl_pos = min(base_pos, lmax);                                \
            vis_i = texelFetch($lvl, lvl_pos, 0).z;                             \
            @}                                                                  \
            mv_i = texelFetch($lvl, lvl_pos, 0).xy;                             \
            near_i = vis_i * ${const float: falloff};                           \
        }                                                                       \
        @if (i == top) {                                                        \
            fill_mv = mv_i;                                                     \
            fill_vis = near_i;                                                  \
        @} else {                                                               \
            if (vis_i < thresh && fill_vis > near_i) {                          \
                float w_sum = near_i + fill_vis;                                \
                fill_mv = (near_i * mv_i + fill_vis * fill_mv) / w_sum;         \
            } else {                                                            \
                fill_mv = mv_i;                                                 \
                fill_vis = near_i;                                              \
            }                                                                   \
        @}
        // clang-format on
    }

    // clang-format off
#pragma GLSL /* motion_inpaint */                                               \
    }                                                                           \
    for (int j = 0; inside && j < 4; j++) {                                     \
        ivec2 flow_pos = 2 * base_pos + ivec2(j & 1, j >> 1);                   \
        if (any(greaterThanEqual(flow_pos, grid_size)))                         \
            continue;                                                           \
        vec4 res = texelFetch($flow_in, flow_pos, 0);                           \
        float vis = res.z;                                                      \
        if (vis < thresh && fill_vis > vis)                                     \
            res.xy = (vis * res.xy + fill_vis * fill_mv) / (vis + fill_vis);    \
        imageStore($flow_out, flow_pos, res);                                   \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = base_w,
        .height = base_h,
    ));
}

// Allocate a new texture pyramid owned by the state object, or {0} on failure
static pl_tex_pyramid
pyramid_create(pl_gpu gpu, struct sh_motion_obj *obj, int levels, int w, int h,
               enum pl_fmt_type type, int comps, int bits)
{
    pl_tex_pyramid pyramid = {0};
    pl_fmt fmt = pl_find_fmt(gpu, type, comps, bits, 0,
                             PL_FMT_CAP_STORABLE | PL_FMT_CAP_LINEAR);
    if (!fmt) {
        PL_ERR(gpu, "pl_motion_estimate: no storable, linearly filterable "
                    "%d component %s format available!", comps,
               type == PL_FMT_UNORM ? "unorm" : "float");
        return pyramid;
    }

    bool ok = pl_pyramid_recreate(gpu, obj, &pyramid, levels, pl_tex_params(
        .w          = w,
        .h          = h,
        .format     = fmt,
        .sampleable = true,
        .storable   = true,
    ));

    if (!ok) {
        PL_ERR(gpu, "pl_motion_estimate: failed creating %dx%d texture%s!",
               w, h, levels > 1 ? " pyramid" : "");
        pl_pyramid_destroy(gpu, &pyramid);
        return pyramid;
    }

    PL_ARRAY_APPEND(obj, obj->textures, pyramid);
    return pyramid;
}

static inline pl_tex field_create(pl_gpu gpu, struct sh_motion_obj *obj, int w, int h,
                                  enum pl_fmt_type type, int comps, int bits)
{
    const pl_tex_pyramid pyramid = pyramid_create(gpu, obj, 1, w, h, type, comps, bits);
    return pyramid.num ? pyramid.elem[0] : NULL;
}

// Append a new motion estimation stage and update `input` in-place
static void add_stage(struct sh_motion_obj *obj, pl_tex *input, struct stage stage)
{
    pl_assert(!stage.input);
    stage.input = *input;
    PL_ARRAY_APPEND(obj, obj->stages, stage);
    if (stage.output)
        *input = stage.output;
}

#define ADD_STAGE(obj, input, ...) \
    add_stage(obj, input, (struct stage){ __VA_ARGS__ })

static void add_inline_fill(struct sh_motion_obj *obj, enum dir d, int level,
                            int bs, int pbs, pl_tex *field, pl_tex other,
                            pl_tex parent, pl_tex output)
{
    ADD_STAGE(obj, field, motion_fill_inline, d, output,
        .level      = level,
        .other      = other,
        .parent     = parent,
        .block_size = bs,
        .parent_size = pbs,
    );
}

static bool add_inpaint(pl_gpu gpu, struct sh_motion_obj *obj, enum dir d,
                        pl_tex *field)
{
    const int fw = PL_DIV_UP((*field)->params.w, 2);
    const int fh = PL_DIV_UP((*field)->params.h, 2);
    const int levels = PL_MIN(MOTION_INPAINT_LEVELS,
                              pl_pyramid_max_levels(fw, fh));
    const pl_tex_pyramid pyramid = pyramid_create(gpu, obj, levels, fw, fh,
                                                  PL_FMT_FLOAT, 4, 16);
    if (!pyramid.num)
        return false;

    pl_tex reduced = *field;
    for (int i = 0; i < levels; i++)
        ADD_STAGE(obj, &reduced, motion_inpaint_reduce, d, pyramid.elem[i]);

    const int ow = (*field)->params.w, oh = (*field)->params.h;
    pl_tex output = field_create(gpu, obj, ow, oh, PL_FMT_FLOAT, 4, 16);
    if (!output)
        return false;

    ADD_STAGE(obj, field, motion_inpaint, d, output, .pyramid = pyramid);
    return true;
}

// Returns the filled fields of level `weights_level` in `weights`
static bool motion_setup_search(pl_gpu gpu, struct sh_motion_obj *obj,
                                int w, int h, int levels, pl_tex flow[NUM_DIRS],
                                int weights_level, pl_tex weights[NUM_DIRS])
{
    // The search covers the trailing partial blocks as well
    const int bs = obj->params.block_size_coarse;
    const int fw = PL_DIV_UP(w, bs), fh = PL_DIV_UP(h, bs);
    pl_tex_pyramid raw[NUM_DIRS], smoothed[NUM_DIRS], coarse[NUM_DIRS];

    for (enum dir d = 0; d < NUM_DIRS; d++) {
        raw[d]      = pyramid_create(gpu, obj, levels, fw, fh, PL_FMT_FLOAT, 2, 16);
        smoothed[d] = pyramid_create(gpu, obj, levels, fw, fh, PL_FMT_FLOAT, 2, 16);
        coarse[d]   = pyramid_create(gpu, obj, levels, fw, fh, PL_FMT_FLOAT, 4, 16);
        if (!raw[d].num || !smoothed[d].num || !coarse[d].num)
            return false;
    }

    // Alternate directions in each level, starting with the coarsest.
    for (int i = levels - 1; i >= 0; i--) {
        const pl_tex parent[NUM_DIRS] = { flow[FWD], flow[BWD] };
        for (enum dir d = 0; d < NUM_DIRS; d++) {
            // The forward motion search is seeded from the previous frame
            // pair's backwards vectors, if available. The backwards motion
            // search is seeded from this pass's (smoothed) forwards vectors.
            // We can't use the filled forwards vectors because the fill pass
            // depends on both directions being available.
            const pl_tex prior = d == FWD ? coarse[BWD].elem[i] : smoothed[FWD].elem[i];
            struct stage search = {
                motion_search_pass, d, raw[d].elem[i],
                .level = i,
                .other = prior,
            };
            if (!motion_plan(gpu, &obj->params, levels, flow[d] != NULL, &search))
                return false;
            add_stage(obj, &flow[d], search);

            ADD_STAGE(obj, &flow[d], motion_smooth_pass, d, smoothed[d].elem[i],
                .level = i,
            );
        }

        const pl_tex unfilled[NUM_DIRS] = { flow[FWD], flow[BWD] };
        for (enum dir d = 0; d < NUM_DIRS; d++) {
            add_inline_fill(obj, d, i, bs, 2 * bs, &flow[d], unfilled[!d],
                            parent[d], coarse[d].elem[i]);

            if (i == levels - 1)
                ADD_STAGE(obj, &flow[d], motion_gain_pass, d);
        }
    }

    for (enum dir d = 0; d < NUM_DIRS; d++)
        weights[d] = coarse[d].elem[weights_level];
    return true;
}

static bool motion_setup_refine(pl_gpu gpu, struct sh_motion_obj *obj,
                                int w, int h, pl_tex flow[NUM_DIRS])
{
    int refine[MOTION_MAX_REFINE_PASSES];
    const int num = refine_plan(&obj->params, refine);

    // Interleave directions, starting with the coarsest, and fill each level
    // inline before the next one is refined from it
    int pbs = obj->params.block_size_coarse;
    for (int i = num - 1; i >= 0; i--) {
        const int bs = refine[i];
        const int fw = PL_DIV_UP(w, bs);
        const int fh = PL_DIV_UP(h, bs);
        stage_fn pass = bs == 4 ? motion_refine_4x4_pass : motion_refine_1x1_pass;
        const pl_tex parent[NUM_DIRS] = { flow[FWD], flow[BWD] };
        for (enum dir d = 0; d < NUM_DIRS; d++) {
            pl_tex fine = field_create(gpu, obj, fw, fh, PL_FMT_FLOAT, 2, 16);
            if (!fine)
                return false;
            ADD_STAGE(obj, &flow[d], pass, d, fine);
        }

        const pl_tex unfilled[NUM_DIRS] = { flow[FWD], flow[BWD] };
        for (enum dir d = 0; d < NUM_DIRS; d++) {
            pl_tex filled = field_create(gpu, obj, fw, fh, PL_FMT_FLOAT, 4, 16);
            if (!filled)
                return false;
            add_inline_fill(obj, d, 0, bs, pbs, &flow[d], unfilled[!d],
                            parent[d], filled);
        }

        pbs = bs;
    }

    return true;
}

// Creates all GPU objects needed for this motion estimation call. Whenever the
// dimensions, parameters, directions or features change, this recreates the
// entire state from scratch, discarding the temporal state.
static bool motion_setup(pl_gpu gpu, struct sh_motion_obj *obj, int w, int h,
                         const struct pl_motion_estimate_params *params,
                         enum pl_motion_direction direction,
                         enum pl_motion_feature features)
{
    if (w == obj->frame_w && h == obj->frame_h &&
        direction == obj->direction && features == obj->features &&
        params_eq(&obj->params, params))
        return true;

    PL_DEBUG(gpu, "pl_motion: (re)initializing motion state");
    motion_uninit(gpu, obj);
    obj->params = *params;
    obj->frame_w = w;
    obj->frame_h = h;
    obj->direction = direction;
    obj->features = features;

    const int levels = pyramid_num_levels(w, h, params);
    pl_fmt fmt = pl_find_fmt(gpu, PL_FMT_FLOAT, 1, 16, 0,
                             PL_FMT_CAP_LINEAR | PL_FMT_CAP_RENDERABLE);
    if (!fmt) {
        PL_ERR(gpu, "pl_motion_estimate: no renderable, linearly filterable "
                    "single component float format available!");
        goto error;
    }

    const struct pl_tex_params *input_params = pl_tex_params(
        .w          = w,
        .h          = h,
        .format     = fmt,
        .sampleable = true,
        .renderable = true,
        .storable   = fmt->caps & PL_FMT_CAP_STORABLE,
    );

    // The level of the search pyramid to take the weights from
    const int weights_level = PL_MIN(MOTION_GLOBAL_WEIGHT_LEVEL, levels - 1);

    // The latest field of each direction, that the next stages start from
    pl_tex field[NUM_DIRS] = {0}, weights[NUM_DIRS] = {0};
    if (!motion_setup_search(gpu, obj, w, h, levels, field, weights_level, weights))
        goto error;

    const pl_tex coarse[NUM_DIRS] = { field[FWD], field[BWD] };
    if (!motion_setup_refine(gpu, obj, w, h, field))
        goto error;

    for (enum dir d = 0; params->inpaint_threshold > 0.0f && d < NUM_DIRS; d++) {
        if (!add_inpaint(gpu, obj, d, &field[d]))
            goto error;
    }

    for (enum dir d = 0; d < NUM_DIRS; d++)
        obj->dir[d].output = field[d];

    for (enum dir d = 0; d < NUM_DIRS; d++) {
        obj->dir[d].gain = pl_buf_create(gpu, pl_buf_params(
            .size        = sizeof(float),
            .storable    = true,
            .memory_type = PL_BUF_MEM_DEVICE,
            .debug_tag   = PL_DEBUG_TAG,
        ));

        if (!obj->dir[d].gain) {
            PL_ERR(gpu, "pl_motion_estimate: failed creating gain buffer!");
            goto error;
        }
    }

    for (enum dir d = 0; d < NUM_DIRS; d++) {
        if (!pl_pyramid_recreate(gpu, obj, &obj->dir[d].input, levels,
                                 input_params))
            goto error;
    }

    if (features & PL_MOTION_GLOBAL) {
        if (!global_buf_create(gpu, &obj->scratch.sums,
                               MOTION_GLOBAL_SUMS * sizeof(int32_t), false))
            goto error;

        if (!global_buf_create(gpu, &obj->global_flow,
                               sizeof(struct global_buf_data), true))
            goto error;

        // From the blocks, even if the field is refined
        pl_tex flow = coarse[FWD];
        const int flow_w = flow->params.w;
        const int flow_h = flow->params.h;

        pl_tex quality = NULL;
        if (params->quality_radius < 1.0f) {
            /* At radius 1.0, we just use the global quality directly */
            quality = field_create(gpu, obj, flow_w, flow_h, PL_FMT_FLOAT, 2, 16);
            if (!quality)
                goto error;
            obj->quality = quality;
        }

        ADD_STAGE(obj, &flow, motion_global_sum_pass,
            .other      = coarse[BWD],
            .level      = weights_level,
            .weights    = { weights[FWD], weights[BWD] },
        );
        ADD_STAGE(obj, &flow, motion_global_solve_pass);
        ADD_STAGE(obj, &flow, motion_global_sum_pass,
            .other      = coarse[BWD],
            .level      = weights_level,
            .weights    = { weights[FWD], weights[BWD] },
            .blocks_out = quality,
            .is_refit   = true,
        );
        ADD_STAGE(obj, &flow, motion_global_solve_pass, .is_refit = true);

        // Quality blur pass, only if needed (radius == 0.0 implies no blur)
        if (quality && params->quality_radius > 0.0f) {
            // The blurred map is smooth, so it can be stored at a lower resolution
            const int scale = quality_scale(obj);
            const int out_w = PL_DIV_UP(flow_w, scale);
            const int out_h = PL_DIV_UP(flow_h, scale);
            pl_tex tmp = field_create(gpu, obj, out_w, flow_h, PL_FMT_FLOAT, 2, 16);
            if (!tmp)
                goto error;

            obj->quality = field_create(gpu, obj, out_w, out_h, PL_FMT_FLOAT, 2, 16);
            if (!obj->quality)
                goto error;

            ADD_STAGE(obj, &quality, motion_quality_blur, 0, tmp);
            ADD_STAGE(obj, &quality, motion_quality_blur, 1, obj->quality);
        }
    }

    return true;

error:
    motion_uninit(gpu, obj);
    return false;
}

bool pl_motion_estimate(const struct pl_motion_estimate_input *input,
                        const struct pl_motion_estimate_params *params)
{
    if (!input || !input->gpu || !input->dispatch || !input->state)
        return false;

    struct pl_motion_estimate_params fixed;
    if (!params) {
        params = &pl_motion_estimate_default_params;
    } else {
        fixed = *params;
        fix_params(&fixed);
        params = &fixed;
    }

    pl_gpu gpu = input->gpu;
    struct sh_motion_obj *obj =
        sh_alloc_obj(gpu, input->state, PL_SHADER_OBJ_MOTION,
                     sizeof(struct sh_motion_obj), motion_uninit);
    if (!obj)
        return false;

    if (!validate(gpu, input, params)) {
        invalidate_temporal(gpu, obj, "invalid input");
        return false;
    }

    // The upscaling that applies to both frames, ignoring any downscaling
    const float src_scale = fmaxf(fminf(input->a.src_scale, input->b.src_scale), 1.0f);

    const int frame_w = input->a.tex->params.w;
    const int frame_h = input->a.tex->params.h;
    const int w = scaled_size(frame_w, params->scale / src_scale);
    const int h = scaled_size(frame_h, params->scale / src_scale);
    if (!motion_setup(gpu, obj, w, h, params, input->direction,
                      input->features))
        return false;

    if (obj->sig_prev == input->a.sig && obj->sig_next == input->b.sig && obj->valid) {
        // Same frame pair as the previous call
        return true;
    }

    if (obj->sig_next != input->a.sig) {
        invalidate_temporal(
            gpu, obj,
            "frame signature of first frame not equal to frame signature "
            "of second frame from previous call");
    }

    obj->sig_prev = input->a.sig;
    obj->sig_next = input->b.sig;

    // Upon cold start or after reset, build the image pyramid for frame `a`,
    // use cached pyramid otherwise.
    if (!obj->valid) {
        if (!convert_to_luma(input->dispatch, &input->a,
                             obj->dir[FWD].input.elem[0]))
        {
            PL_ERR(gpu, "pl_motion_estimate: failed converting frame a to "
                        "luma!");
            goto error;
        }
        if (!pl_pyramid_build(gpu, input->dispatch, &obj->dir[FWD].input))
            goto error;
    }

    if (!convert_to_luma(input->dispatch, &input->b,
                         obj->dir[BWD].input.elem[0]))
    {
        PL_ERR(gpu, "pl_motion_estimate: failed converting frame b to luma!");
        goto error;
    }
    if (!pl_pyramid_build(gpu, input->dispatch, &obj->dir[BWD].input))
        goto error;

    bool ok = true;
    for (int i = 0; ok && i < obj->stages.num; i++) {
        const struct stage *s = &obj->stages.elem[i];
        ok = s->pass(input->dispatch, obj, s);
    }

    if (!ok)
        goto error;


    // Reuse frame `b`'s luma pyramid as the next frame `a`, and `a`'s buffers
    // for the next frame `b`.
    PL_SWAP(obj->dir[FWD].input, obj->dir[BWD].input);
    obj->valid = true;

    return true;

error:
    // Don't leave behind partially updated or allocated objects
    motion_uninit(gpu, obj);
    return false;
}

// Converts `color`, as sampled from `frame`, to `out_color` with premultiplied
// alpha.
static void interp_convert(pl_shader sh,
                           const struct pl_motion_estimate_frame *frame,
                           const struct pl_color_space *out_color)
{
    struct pl_color_repr repr = frame->repr;
    struct pl_color_space csp = frame->color;
    pl_color_space_infer(&csp);
    if (!pl_color_space_equal(&csp, out_color)) {
        pl_shader_set_alpha(sh, &repr, PL_ALPHA_INDEPENDENT);
        pl_shader_color_map_ex(sh, NULL, pl_color_map_args(csp, *out_color));
    }
    pl_shader_set_alpha(sh, &repr, PL_ALPHA_PREMULTIPLIED);
}

// Both frames of `input`, bound to a shader for sampling any number of times
struct interp_frames {
    ident_t tex[2];  // bound with linear sampling, where supported
    ident_t pos[2];  // position of the output pixel
    ident_t pt[2];   // size of a texel
    ident_t conv[2]; // convert from the texture to the output color space
    ident_t mix;     // vec4 mix(vec2 pa, vec2 pb, float t, float wa, float wb)
};

static bool bind_frames(pl_shader sh, const struct pl_frame_interp_input *input,
                        const struct pl_color_space *out_color,
                        struct interp_frames *out)
{
    const struct pl_motion_estimate_frame *frames[2] = { &input->a, &input->b };
    for (int i = 0; i < 2; i++) {
        pl_shader sub = pl_dispatch_begin_ex(input->dispatch, true);
        if (sub->prefix == sh->prefix) {
            // `sh` may not come from `input->dispatch`, so the first unique
            // prefix of the latter can be the one `sh` already has
            pl_dispatch_abort(input->dispatch, &sub);
            sub = pl_dispatch_begin_ex(input->dispatch, true);
        }

        sh_require(sub, PL_SHADER_SIG_COLOR, 0, 0);
        interp_convert(sub, frames[i], out_color);

        out->conv[i] = sh_subpass(sh, sub);
        pl_dispatch_abort(input->dispatch, &sub);
        if (!out->conv[i])
            return false;
    }

    for (int i = 0; i < 2; i++) {
        pl_tex tex = frames[i]->tex;
        enum pl_tex_sample_mode sample_mode = PL_TEX_SAMPLE_NEAREST;
        if (tex->params.format->caps & PL_FMT_CAP_LINEAR)
            sample_mode = PL_TEX_SAMPLE_LINEAR; // offsets are fractional

        out->tex[i] = sh_bind(sh, tex, PL_TEX_ADDRESS_CLAMP, sample_mode,
                              "frame", NULL, &out->pos[i], &out->pt[i]);
        if (!out->tex[i])
            return false;
    }

    ident_t conva = out->conv[0], convb = out->conv[1];
    ident_t texa  = out->tex[0],  texb  = out->tex[1];
    ident_t mix   = out->mix = sh_fresh(sh, "interp_mix");

    // clang-format off
#pragma GLSLH /* bind_frames */                                                 \
    /* The mix of the frames sampled at `pa` and `pb`, weighted by `wa` and     \
     * `wb`, leaving out the samples from outside the frame unless both are */  \
    vec4 $mix(vec2 pa, vec2 pb, float t, float wa, float wb)                    \
    {                                                                           \
        vec4 ca = $conva(textureLod($texa, pa, 0.0));                           \
        vec4 cb = $convb(textureLod($texb, pb, 0.0));                           \
        wa = pa == clamp(pa, 0.0, 1.0) ? (1.0 - t) * wa : 0.0;                  \
        wb = pb == clamp(pb, 0.0, 1.0) ? t * wb : 0.0;                          \
        return wa + wb > 0.0 ? (wa * ca + wb * cb) / (wa + wb)                  \
                             : mix(ca, cb, t);                                  \
    }
    // clang-format on

    return true;
}

// Defines `vec4 $interp_global(vec2 pos_a, vec2 pos_b, float t)`: the mix of
// the frames, each sampled at the position offset by the global motion,
// scaled by the frame's distance in time to the intermediate frame. Also
// returns the global quality of the frame pair in `*out_conf`.
static ident_t interp_global(pl_shader sh,
                             const struct pl_frame_interp_input *input,
                             const struct interp_frames *fr, ident_t *out_conf)
{
    const struct pl_tex_params *tpars = &input->a.tex->params;
    ident_t gm = sh_motion_global(sh, *input->state, tpars->w, tpars->h, out_conf);
    if (!gm)
        return NULL_IDENT;

    ident_t fn = sh_fresh(sh, "interp_global");
    // clang-format off
#pragma GLSLH /* interp_global */                                               \
    vec4 $fn(vec2 pos_a, vec2 pos_b, float t)                                   \
    {                                                                           \
        /* A pixel in the intermediate frame finds its corresponding pixel in */\
        /* frame `a` at (x,y) - t*gm, and in frame `b` at (x,y) + (1-t)*gm.   */\
        vec2 pa = pos_a - t * $gm(pos_a) * ${fr->pt[0]};                        \
        vec2 pb = pos_b + (1.0 - t) * $gm(pos_b) * ${fr->pt[1]};                \
        return ${fr->mix}(pa, pb, t, 1.0, 1.0);                                 \
    }
    // clang-format on

    return fn;
}

// Defines `vec4 $mix(vec4 a, vec4 b, float q)`, which behaves like mix()
// but with a constant bias; range [-1.0, 1.0], see `params->strength`.
static ident_t interp_mix(pl_shader sh, float bias)
{
    // Fade in as the q parameter rises from `lo` to `hi`
    const float lo = PL_CLAMP(-bias, 0.0f, 1.0f);
    const float hi = PL_CLAMP(1.0f - bias, 0.0f, 1.0f);
    ident_t fn = sh_fresh(sh, "mix");

    // clang-format off
#pragma GLSLH /* interp_mix */                                                  \
    vec4 $fn(vec4 a, vec4 b, float q)                                           \
    {                                                                           \
        @if (bias <= -1.0)                                                      \
            return a;                                                           \
        @else if (bias >= 1.0)                                                  \
            return b;                                                           \
        @else                                                                   \
            return mix(a, b, smoothstep(${float: lo}, ${float: hi}, q));        \
    }
    // clang-format on

    return fn;
}

// Defines `float $quality(vec2 pos)`, the quality of the motion around `pos`
static ident_t interp_quality(pl_shader sh, const struct pl_frame_interp_input *input)
{
    const pl_shader_obj state = *input->state;
    struct sh_motion_obj *obj = SH_OBJ_LOOKUP(state, PL_SHADER_OBJ_MOTION,
                                              struct sh_motion_obj);

    ident_t fn = sh_fresh(sh, "quality");
    if (!obj->quality) {
        /* Fall back to global quality average instead */
        ident_t gconf;
        if (!sh_motion_global(sh, state, obj->frame_w, obj->frame_h, &gconf))
            return NULL_IDENT;
        GLSLH("#define "$"(pos) "$"\n", fn, gconf);
        return fn;
    }

    pl_tex tex = obj->quality;
    ident_t quality = bind_tex_linear(sh, "quality", tex, NULL, NULL);
    if (!quality)
        return NULL_IDENT;

    // The blocks span past the edges of the frame
    const int texel_px  = obj->params.block_size_coarse * quality_scale(obj);
    const float scale_x = (float) obj->frame_w / (tex->params.w * texel_px);
    const float scale_y = (float) obj->frame_h / (tex->params.h * texel_px);

    // clang-format off
#pragma GLSLH /* interp_quality */                                              \
    float $fn(vec2 pos)                                                         \
    {                                                                           \
        vec2 blocks_scale = vec2(${float: scale_x}, ${float: scale_y});         \
        return texture($quality, pos * blocks_scale).x;                         \
    }
    // clang-format on

    return fn;
}

// Mixes the two frames along the global motion, see `interp_global`
static bool frame_interp_global(pl_shader sh,
                                const struct pl_frame_interp_input *input,
                                const struct pl_color_space *out_color,
                                const struct pl_frame_interp_params *params)
{
    const struct pl_tex_params *tpars = &input->a.tex->params;
    if (!sh_require(sh, PL_SHADER_SIG_NONE, tpars->w, tpars->h))
        return false;

    struct interp_frames fr;
    if (!bind_frames(sh, input, out_color, &fr))
        return false;

    sh_describe(sh, "frame interpolation (global motion)");
    ident_t conf, global = interp_global(sh, input, &fr, &conf);
    ident_t mix = interp_mix(sh, params->strength);
    if (!global)
        return false;

    const float t = PL_CLAMP(input->t, 0.0f, 1.0f);

    // clang-format off
#pragma GLSL /* pl_shader_frame_interp (global motion) */                       \
    vec4 color;                                                                 \
    {                                                                           \
    float t = ${dynamic float: t};                                              \
    vec2 pos_a = ${fr.pos[0]}, pos_b = ${fr.pos[1]};                            \
    vec4 fallback = ${fr.mix}(pos_a, pos_b, t, 1.0, 1.0);                       \
    color = $global(pos_a, pos_b, t);                                           \
    color = $mix(fallback, color, $conf);                                       \
    }
    // clang-format on

    return true;
}

// Draws the forward flow with the Middlebury color wheel
static bool frame_interp_visualize(pl_shader sh,
                                   const struct pl_frame_interp_input *input,
                                   const struct pl_color_space *out_color)
{
    const struct pl_tex_params *tpars = &input->a.tex->params;
    if (!sh_require(sh, PL_SHADER_SIG_NONE, tpars->w, tpars->h))
        return false;

    ident_t flow = sh_motion_flow(sh, *input->state, PL_MOTION_FORWARD,
                                  tpars->w, tpars->h);
    if (!flow) {
        PL_ERR(sh, "pl_shader_frame_interp: no flow field available!");
        return false;
    }

    ident_t pos, frame = sh_bind(sh, input->a.tex, PL_TEX_ADDRESS_CLAMP,
                                 PL_TEX_SAMPLE_NEAREST, "frame", NULL, &pos,
                                 NULL);
    if (!frame)
        return false;

    sh_describe(sh, "frame interpolation (visualize motion)");

    // clang-format off
#pragma GLSL /* pl_shader_frame_interp (visualize motion) */                    \
    vec4 color;                                                                 \
    {                                                                           \
    color = textureLod($frame, $pos, 0.0);
    // clang-format on

    interp_convert(sh, &input->a, out_color);

    // The wheel is piecewise linear between red, yellow, green, cyan, blue and
    // magenta, with segment lengths 15, 6, 4, 11, 13, 6. As in the original
    // implementation, the hue spans only [0, 54], leaving the last segment
    // incomplete.
    // clang-format off
#pragma GLSL /* pl_shader_frame_interp (visualize motion) */                    \
    vec4 frame_color = color;                                                   \
    const vec3 R = vec3(1.0, 0.0, 0.0), Y = vec3(1.0, 1.0, 0.0),                \
               G = vec3(0.0, 1.0, 0.0), C = vec3(0.0, 1.0, 1.0),                \
               B = vec3(0.0, 0.0, 1.0), M = vec3(1.0, 0.0, 1.0);                \
    vec2 uv = $flow($pos).xy;                                                   \
    float rad = length(uv);                                                     \
    vec3 col = vec3(1.0);                                                       \
    if (rad > 0.0) {                                                            \
        float fk = (atan(-uv.y, -uv.x) / ${const float: M_PI} + 1.0) * 27.0;    \
        if (fk < 15.0)      col = mix(R, Y, fk / 15.0);                         \
        else if (fk < 21.0) col = mix(Y, G, (fk - 15.0) / 6.0);                 \
        else if (fk < 25.0) col = mix(G, C, (fk - 21.0) / 4.0);                 \
        else if (fk < 36.0) col = mix(C, B, (fk - 25.0) / 11.0);                \
        else if (fk < 49.0) col = mix(B, M, (fk - 36.0) / 13.0);                \
        else                col = mix(M, R, (fk - 49.0) / 6.0);                 \
        col = vec3(1.0) - rad / (rad + 4.0) * (vec3(1.0) - col);                \
    }                                                                           \
    color = vec4(col, 1.0);
    // clang-format on

    struct pl_color_space csp = pl_color_space_srgb;
    pl_color_space_infer(&csp);
    pl_shader_color_map_ex(sh, NULL, pl_color_map_args(csp, *out_color));

    // clang-format off
#pragma GLSL /* pl_shader_frame_interp (visualize motion) */                    \
    color = mix(frame_color, color, 0.95);                                      \
    }
    // clang-format on

    return true;
}

// Draws the (inverted) flow quality maps of both directions: the forward one
// in magenta and the backward one in cyan, so that they add up to white where
// both are 0.0
static bool frame_interp_map(pl_shader sh,
                             const struct pl_frame_interp_input *input,
                             const int comp, const char *name,
                             const struct pl_color_space *out_color)
{
    const struct pl_tex_params *tpars = &input->a.tex->params;
    if (!sh_require(sh, PL_SHADER_SIG_NONE, tpars->w, tpars->h))
        return false;

    pl_tex fwd_tex = pl_motion_get_flow(*input->state, PL_MOTION_FORWARD);
    pl_tex bwd_tex = pl_motion_get_flow(*input->state, PL_MOTION_BACKWARD);
    if (!fwd_tex || !bwd_tex) {
        PL_ERR(sh, "pl_shader_frame_interp: no %s available!", name);
        return false;
    }

    ident_t pos, fwd = bind_tex_linear(sh, "map_fwd", fwd_tex, &pos, NULL);
    ident_t      bwd = bind_tex_linear(sh, "map_bwd", bwd_tex, NULL, NULL);
    if (!fwd || !bwd)
        return false;

    sh_describef(sh, "frame interpolation (visualize %s)", name);

    // clang-format off
#pragma GLSL /* pl_shader_frame_interp (visualize map) */                       \
    const int comp = ${const int: comp};                                        \
    float f = 1.0 - textureLod($fwd, $pos, 0.0)[comp];                          \
    float b = 1.0 - textureLod($bwd, $pos, 0.0)[comp];                          \
    vec4 color = vec4(f * vec3(1.0, 0.0, 0.5) + b * vec3(0.0, 1.0, 0.5), 1.0);
    // clang-format on

    struct pl_color_space csp = pl_color_space_srgb;
    pl_color_space_infer(&csp);
    pl_shader_color_map_ex(sh, NULL, pl_color_map_args(csp, *out_color));
    return true;
}

// Visualize the local quality map
static bool frame_interp_quality(pl_shader sh,
                                 const struct pl_frame_interp_input *input,
                                 const struct pl_color_space *out_color)
{
    const struct pl_tex_params *tpars = &input->a.tex->params;
    if (!sh_require(sh, PL_SHADER_SIG_NONE, tpars->w, tpars->h))
        return false;

    ident_t quality = interp_quality(sh, input);
    ident_t pos = sh_attr_vec2(sh, "pos", &(pl_rect2df) { 0, 0, 1, 1 });
    if (!quality || !pos)
        return false;

    sh_describe(sh, "frame interpolation (visualize quality)");

    // clang-format off
#pragma GLSL /* pl_shader_frame_interp (visualize quality) */                   \
    float q = 1.0 - $quality($pos);                                             \
    vec4 color = vec4(vec3(q), 1.0);
    // clang-format on

    struct pl_color_space csp = pl_color_space_srgb;
    pl_color_space_infer(&csp);
    pl_shader_color_map_ex(sh, NULL, pl_color_map_args(csp, *out_color));
    return true;
}

// Gathers every pixel from both frames along a handful of vectors
static bool frame_interp_gather(pl_shader sh,
                                const struct pl_frame_interp_input *input,
                                const struct pl_color_space *out_color,
                                const struct pl_frame_interp_params *params)
{
    const struct pl_tex_params *tpars = &input->a.tex->params;
    if (!sh_require(sh, PL_SHADER_SIG_NONE, tpars->w, tpars->h))
        return false;

    struct interp_frames fr;
    if (!bind_frames(sh, input, out_color, &fr))
        return false;

    const pl_shader_obj state = *input->state;
    ident_t fwd = sh_motion_flow(sh, state, PL_MOTION_FORWARD,  tpars->w, tpars->h);
    ident_t bwd = sh_motion_flow(sh, state, PL_MOTION_BACKWARD, tpars->w, tpars->h);
    if (!fwd || !bwd) {
        PL_ERR(sh, "pl_shader_frame_interp: no flow fields available!");
        return false;
    }

    ident_t mix = interp_mix(sh, params->strength);
    ident_t quality = interp_quality(sh, input);
    if (!quality)
        return false;

    sh_describe(sh, "frame interpolation (gather)");
    const float t = PL_CLAMP(input->t, 0.0f, 1.0f);
    const int trace_steps = PL_MAX(params->trace_steps, 0);
    const int num_mv = trace_steps > 0 ? 4 : 2;

    // clang-format off
#pragma GLSLH /* frame_interp_gather */                                         \
    vec4 gather_sample(vec2 pos_a, vec2 pos_b, vec2 mv, float t,                \
                       out float quality, out float consistency)                \
    {                                                                           \
        vec2 pa = pos_a - t * mv * ${fr.pt[0]};                                 \
        vec2 pb = pos_b + (1.0 - t) * mv * ${fr.pt[1]};                         \
        bool in_a = pa == clamp(pa, 0.0, 1.0);                                  \
        bool in_b = pb == clamp(pb, 0.0, 1.0);                                  \
        float tol = ${const float: MOTION_GATHER_TOLERANCE}                     \
                  + ${const float: MOTION_GATHER_TOLERANCE_REL} * length(mv);   \
        vec4 fa = $fwd(pa);                                                     \
        vec4 fb = $bwd(pb);                                                     \
        float sa = in_a ? exp(-length(fa.xy - mv) / tol) : 0.0;                 \
        float sb = in_b ? exp(-length(fb.xy + mv) / tol) : 0.0;                 \
        consistency = max(sa, sb);                                              \
        quality     = min(in_a ? fa.z : 1.0, in_b ? fb.z : 1.0);                \
        if (!in_a && !in_b)                                                     \
            quality = 0.0;                                                      \
        return ${fr.mix}(pa, pb, t, sa + 1e-3, sb + 1e-3);                      \
    }                                                                           \
                                                                                \
    bool gather_similar(vec2 a, vec2 b)                                         \
    {                                                                           \
        vec2 tol = vec2(${const float: MOTION_GATHER_DUPLICATE_PX});            \
        return all(lessThanEqual(abs(a - b), tol));                             \
    }

#pragma GLSL /* frame_interp_gather */                                          \
    vec4 color;                                                                 \
    {                                                                           \
    float t = ${dynamic float: t};                                              \
    vec2 pos_a = ${fr.pos[0]}, pos_b = ${fr.pos[1]};                            \
    vec2 pt_a  = ${fr.pt[0]},  pt_b  = ${fr.pt[1]};                             \
                                                                                \
    const int num_mv = ${const int: num_mv};                                    \
    vec2 v, mv[num_mv];                                                         \
    float mv_w[num_mv];                                                         \
    @for (k < num_mv) {                                                         \
        @switch @(k) {                                                          \
        @case 0:                                                                \
            v = $fwd(pos_a).xy;                                                 \
            @break;                                                             \
        @case 1:                                                                \
            v = -$bwd(pos_a).xy;                                                \
            @break;                                                             \
        @case 2:                                                                \
        @case 3:                                                                \
            /* Trace forward/backward along the flow */                         \
            v = mv[@k - 2];                                                     \
            @for (step < trace_steps) {                                         \
                @if @(k == 2) {                                                 \
                    v = $fwd(pos_a - t * v * pt_a).xy;                          \
                @} else {                                                       \
                    v = -$bwd(pos_b + (1.0 - t) * v * pt_b).xy;                 \
                @}                                                              \
            @}                                                                  \
        @}                                                                      \
        mv[@k]   = v;                                                           \
        mv_w[@k] = 1.0;                                                         \
        /* Skip near-duplicate vectors */                                       \
        @for (j < @k) {                                                         \
            if (mv_w[@k] > 0.0 && mv_w[@j] > 0.0 && gather_similar(v, mv[@j])) {\
                mv_w[@j] += 1.0;                                                \
                mv_w[@k] = 0.0;                                                 \
            }                                                                   \
        @}                                                                      \
    @}                                                                          \
                                                                                \
    color = vec4(0.0);         /* The weighted result of the main gather */     \
    vec4 fallback = vec4(0.0); /* The color weighted by the consistency alone */\
    float consistency = 0.0;   /* The best consistency among candidates */      \
    float confidence  = 0.0;   /* The quality-weighted mean consistency */      \
                                                                                \
    /* Denominators for the means above */                                      \
    float color_num = 0.0, fallback_num = 0.0, confidence_num = 0.0;            \
                                                                                \
    for (int k = 0; k < num_mv; k++) {                                          \
        if (mv_w[k] == 0.0)                                                     \
            continue;                                                           \
        /* Weighted by quality, consistency, or both */                         \
        float qual, cons;                                                       \
        vec4 col  = gather_sample(pos_a, pos_b, mv[k], t, qual, cons);          \
        float w   = mv_w[k];                                                    \
        float wq  = w  * (qual + 0.02);                                         \
        float wc  = w  * cons;                                                  \
        float wqc = wq * cons;                                                  \
        /* The main color and our confidence in it */                           \
        color           += wqc * col;                                           \
        color_num       += wqc;                                                 \
        confidence      += wqc;                                                 \
        confidence_num  += wq;                                                  \
        /* The fallback color and our confidence in it */                       \
        fallback        += wc * col;                                            \
        fallback_num    += wc;                                                  \
        consistency      = max(consistency, cons);                              \
    }                                                                           \
                                                                                \
    color       /= max(color_num,    1e-6);                                     \
    fallback    /= max(fallback_num, 1e-6);                                     \
    confidence  /= confidence_num;  /* denom is > 0, see `q` bias */            \
                                                                                \
    /* Fallback to a plain weighted sum, or a plain blend if all else fails */  \
    vec4 blend = ${fr.mix}(pos_a, pos_b, t, 1.0, 1.0);                          \
    fallback   = $mix(blend, fallback, consistency);                            \
    color      = $mix(fallback, color, confidence);                             \
    color      = $mix(blend, color, $quality(pos_a));                           \
    }
    // clang-format on

    return true;
}

bool pl_shader_frame_interp(pl_shader sh,
                            const struct pl_frame_interp_input *input,
                            const struct pl_frame_interp_params *params)
{
    params = PL_DEF(params, &pl_frame_interp_default_params);
    if (!input || !input->state)
        return false;

    struct pl_motion_estimate_params me_params = params->motion;
    enum pl_motion_direction me_dir;
    enum pl_motion_feature me_features = 0;
    switch (params->algo) {
    case PL_FRAME_INTERP_GLOBAL_MOTION:
        me_dir = PL_MOTION_FORWARD;
        me_features = PL_MOTION_GLOBAL;
        // The global motion is estimated from the blocks, refining the
        // fields would be wasted
        me_params.block_size_fine = me_params.block_size_coarse;
        break;
    case PL_FRAME_INTERP_VISUALIZE:
        me_dir = PL_MOTION_FORWARD;
        break;
    case PL_FRAME_INTERP_OCCLUSION:
        me_dir = PL_MOTION_BOTH;
        break;
    case PL_FRAME_INTERP_GATHER:
    case PL_FRAME_INTERP_QUALITY:
        me_dir = PL_MOTION_BOTH;
        me_features = PL_MOTION_GLOBAL;
        break;
    case PL_FRAME_INTERP_ALGO_COUNT:
    default:
        PL_ERR(sh, "pl_shader_frame_interp: invalid algorithm %d!",
               (int) params->algo);
        return false;
    }

    // A no-op if the motion between this pair of frames is already known.
    bool ok = pl_motion_estimate(pl_motion_estimate_input(
        .gpu       = input->gpu,
        .dispatch  = input->dispatch,
        .a         = input->a,
        .b         = input->b,
        .direction = me_dir,
        .features  = me_features,
        .state     = input->state,
    ), &me_params);
    if (!ok)
        return false;

    struct pl_color_space out_color = input->out_color;
    pl_color_space_infer(&out_color);

    // Each algorithm must fail before modifying `sh` where possible, see
    // `pl_shader_frame_interp` documentation
    switch (params->algo) {
    case PL_FRAME_INTERP_GLOBAL_MOTION:
        ok = frame_interp_global(sh, input, &out_color, params);
        break;
    case PL_FRAME_INTERP_VISUALIZE:
        ok = frame_interp_visualize(sh, input, &out_color);
        break;
    case PL_FRAME_INTERP_QUALITY:
        ok = frame_interp_quality(sh, input, &out_color);
        break;
    case PL_FRAME_INTERP_OCCLUSION:
        ok = frame_interp_map(sh, input, 2, "occlusion", &out_color);
        break;
    case PL_FRAME_INTERP_GATHER:
        ok = frame_interp_gather(sh, input, &out_color, params);
        break;
    case PL_FRAME_INTERP_ALGO_COUNT:
        pl_unreachable(); // rejected above
    }

    if (!ok)
        return false;

    if (input->a.repr.alpha == PL_ALPHA_NONE && input->b.repr.alpha == PL_ALPHA_NONE)
        GLSL("color.a = 1.0; \n");

    return ok;
}
