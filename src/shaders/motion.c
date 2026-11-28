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

const struct pl_frame_interp_params pl_frame_interp_fast_params = {
    PL_FRAME_INTERP_DEFAULTS
    .motion = {
        PL_MOTION_ESTIMATE_DEFAULTS
        .scale = 0.5,
    },
};

enum dir {
    FWD = 0,
    BWD = 1,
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

// One pass of the estimation
struct stage {
    stage_fn pass; // dispatches it
    enum dir dir;  // direction it estimates
    int level;     // level of the luma pyramids it works on
    pl_tex input;  // field it reads, or NULL
    pl_tex output; // field it writes, or NULL
    pl_tex other;  // field of the other direction it reads, or NULL

    // Only for the round trip checks, see `motion_check_pass`
    pl_tex parent;     // checked field that `input` was refined from, or NULL
    pl_tex filled_in;  // how much of each vector of `parent` was filled in
    pl_tex filled_out; // the same for `output`, or NULL for the final field
    int block_size;    // pixels of `level` per vector of `input`
    int parent_size;   // the same for `parent`

    // Only for the fill, see `motion_fill_pass`
    pl_tex_pyramid fill; // most visible vectors of the blocks of each level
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

    // Size of a pixel of the estimation in pixels of the frames, see
    // `pl_motion_estimate_params.scale`
    float mv_scale[2];

    // Whether `dir` was successfully computed for the previous frame pair
    bool valid;

    // --- Inputs/outputs for the current frame pair, in each direction
    struct motion_dir {
        pl_tex_pyramid input;  // input features
        pl_buf gain;           // brightness gain (float), or NULL
        pl_tex output;         // final flow field, see `pl_motion_get_flow`
        pl_buf global_flow;    // global flow buffer, or NULL
    } dir[NUM_DIRS];

    // Passes of the estimation, in the order they run
    PL_ARRAY(struct stage) stages;

    // Fields the stages read and write, see `field_create`
    PL_ARRAY(pl_tex) fields;
    PL_ARRAY(pl_tex_pyramid) pyramids;

    // --- Temporary buffers used only within a motion estimation call
    struct {
        pl_buf hist;          // Histogram for global motion estimation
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

// Round trip distance, in pixels, at which `motion_check_pass` keeps 1/e of
// its confidence in a vector.
#define MOTION_CHECK_FALLOFF 4.0f

// Number of levels of blocks that `motion_fill_pass` takes the vectors of
// occluded content from, the largest being 2^MOTION_FILL_LEVELS flow texels
// across.
#define MOTION_FILL_LEVELS 7

// Distance, in flow texels, over which a vector to fill in with counts as
// 1/e as visible: the further it comes from, the more visible it must be to
// win, and the less of it is mixed in.
#define MOTION_FILL_FALLOFF 16.0f

// Distance, in pixels, along the motion at a pixel, of the neighbouring vectors
// `frame_interp_gather` uses besides those at the pixel.
#define MOTION_GATHER_MIX_NEIGHBOUR 4

// Difference, in pixels, between a gathered vector and the flow field at either
// end of its trajectory at which the sample along it is trusted 1/e as much,
// plus this fraction of the length of the vector.
#define MOTION_GATHER_TOLERANCE     2.0f
#define MOTION_GATHER_TOLERANCE_REL 0.25f

// Number of steps that `frame_interp_gather_mix` follows the flow fields for
// to find the vectors that pass through a pixel.
#define MOTION_GATHER_TRACE_STEPS 3

// Total number of bins considered when creating the histogram of global
// motion. NOTE: if the median motion is outside of [-`MOTION_GLOBAL_BINS/2`,
// `MOTION_GLOBAL_BINS-1`], the global motion is clamped.
#define MOTION_GLOBAL_BINS 256

// The shader that creates the histogram of motion uses a workgroup with the
// dimensions (`MOTION_GLOBAL_BINS`, `MOTION_GLOBAL_BINS`)
#define MOTION_GLOBAL_WORKGROUP_DIM 16
pl_static_assert(MOTION_GLOBAL_WORKGROUP_DIM *MOTION_GLOBAL_WORKGROUP_DIM ==
                 MOTION_GLOBAL_BINS);

// The different seed candidates that the motion search will consider, in the
// order that breaks ties.
enum motion_seed_kind {
    MOTION_SEED_ZERO,
    MOTION_SEED_PARENT,
    MOTION_SEED_PARENT_X, // the parent's horizontal neighbour nearest the block
    MOTION_SEED_PARENT_Y, // the parent's vertical neighbour nearest the block
    MOTION_SEED_PRIOR,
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

    seeds.rank[MOTION_SEED_ZERO] = seeds.num++;

    if (has_parent) {
        seeds.rank[MOTION_SEED_PARENT] = seeds.num++;
        seeds.rank[MOTION_SEED_PARENT_X] = seeds.num++;
        seeds.rank[MOTION_SEED_PARENT_Y] = seeds.num++;
    }

    if (has_prior)
        seeds.rank[MOTION_SEED_PRIOR] = seeds.num++;

    return seeds;
}

// Constants that will be used for motion estimation. Varies depending on
// device capabilities and user selected parameters.
struct motion_geometry {
    int block_size;    // dimensions of square block size
    int radius;        // search radius, in pixels of the current image pyramid
                       // level
    int bpgx, bpgy;    // dimensions of tile
    int threads_block; // threads per block in the tile
    bool subpixel;     // refine the vectors to a fraction of a pixel
    bool zero_mean;    // compare the blocks without their means

    // The seed candidates every block of this level scores before searching.
    struct motion_seeds seeds;
};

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
    const int win = block_size + 2 * (radius + subpixel);
    const int win_stride = win | 1;
    const int block_stride = (win * win_stride) | 1;
    const int blocks = bpgx * bpgy;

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

// Selects an appropriate shader geometry (grid and workgroup dimensions) for
// the motion estimation. Iteratively reduces the tile size that each workgroup
// will process until a size is found that fits in shared memory. `coarsest`
// selects the search radius of the coarsest pyramid level.
static bool motion_plan(pl_gpu gpu,
                        const struct pl_motion_estimate_params *params,
                        bool coarsest, struct motion_seeds seeds,
                        bool subpixel, bool zero_mean, int grid_w, int grid_h,
                        struct motion_geometry *out)
{
    const int block_size = params->block_size_coarse;
    const int radius = coarsest ? params->search_radius_coarse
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
            block_size, radius, bpgx, bpgy, seeds.num, subpixel, zero_mean);

        if (bpgx * bpgy * threads_block <= max_threads &&
            shmem.size <= gpu->glsl.max_shmem_size)
            break;

        if (bpgx >= bpgy)
            bpgx--;
        else
            bpgy--;
    }

    const struct motion_shmem_layout shmem = motion_compute_shmem_layout(
        block_size, radius, bpgx, bpgy, seeds.num, subpixel, zero_mean);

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

    *out = (struct motion_geometry) {
        .block_size = block_size,
        .radius = radius,
        .bpgx = bpgx,
        .bpgy = bpgy,
        .threads_block = threads_block,
        .subpixel = subpixel,
        .zero_mean = zero_mean,
        .seeds = seeds,
    };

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
        pl_buf_destroy(gpu, &obj->dir[d].global_flow);
    }
    for (int i = 0; i < obj->fields.num; i++)
        pl_tex_destroy(gpu, &obj->fields.elem[i]);
    for (int i = 0; i < obj->pyramids.num; i++)
        pl_pyramid_destroy(gpu, &obj->pyramids.elem[i]);
    pl_buf_destroy(gpu, &obj->scratch.hist);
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

// Size of a frame dimension at the resolution the motion is estimated at
static int scaled_size(int size, const struct pl_motion_estimate_params *params)
{
    return PL_MAX(1, lrintf(size * params->scale));
}

int pl_motion_num_blocks(int w, int h,
                         const struct pl_motion_estimate_params *params)
{
    const int bs = params->block_size_coarse;
    if (w <= 0 || h <= 0 || bs <= 0)
        return 0;

    w = scaled_size(w, params);
    h = scaled_size(h, params);

    // Must match the grid computed by `pl_motion_estimate`.
    return PL_DIV_UP(w, bs) * PL_DIV_UP(h, bs);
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

ident_t sh_motion_flow(pl_shader sh, pl_shader_obj state,
                       enum pl_motion_direction dir)
{
    pl_tex flow = pl_motion_get_flow(state, dir);
    if (!flow)
        return NULL_IDENT;

    return bind_tex(sh, "motion_flow", flow);
}

pl_buf pl_motion_get_global_buf(pl_shader_obj state,
                                enum pl_motion_direction dir)
{
    struct sh_motion_obj *obj = SH_OBJ_LOOKUP(state, PL_SHADER_OBJ_MOTION,
                                              struct sh_motion_obj);
    // `dir` cannot name `PL_MOTION_BOTH`, we can only return one global
    // motion vector.
    const int d = dir_index(dir);
    if (!obj || d < 0 || !(obj->features & PL_MOTION_GLOBAL) ||
        !obj->valid || !(obj->direction & dir))
        return NULL;

    return obj->dir[d].global_flow;
}

struct global_buf_data {
    float global_mv[2];
    float global_confidence;
};

// Names differ per direction, so that both can be bound to one shader
#define GLOBAL_BUF_NUM_VARS 2
static const struct pl_buffer_var
    global_buf_vars[PL_MOTION_BACKWARD + 1][GLOBAL_BUF_NUM_VARS] = {
#define VAR(field, suffix, dim) {                                               \
    .var = {                                                                    \
        .name = #field "_" #suffix,                                             \
        .type = PL_VAR_FLOAT,                                                   \
        .dim_v = dim,                                                           \
        .dim_m = 1,                                                             \
        .dim_a = 1,                                                             \
    },                                                                          \
    .layout = {                                                                 \
        .offset = offsetof(struct global_buf_data, field),                      \
        .size   = sizeof(((struct global_buf_data *) NULL)->field),             \
        .stride = sizeof(((struct global_buf_data *) NULL)->field),             \
    },                                                                          \
}
    // NOTE: index 0 is empty.
    [PL_MOTION_FORWARD] = {
        VAR(global_mv, fwd, 2),
        VAR(global_confidence, fwd, 1),
    },
    [PL_MOTION_BACKWARD] = {
        VAR(global_mv, bwd, 2),
        VAR(global_confidence, bwd, 1),
    },
#undef VAR
};

ident_t sh_motion_global(pl_shader sh, pl_shader_obj state,
                         enum pl_motion_direction dir)
{
    pl_buf global = pl_motion_get_global_buf(state, dir);
    if (!global)
        return NULL_IDENT;

    pl_assert(global->params.size >= sizeof(struct global_buf_data));

    bind_buf(sh, "global_motion_desc", global, PL_DESC_ACCESS_READONLY,
             global_buf_vars[dir], GLOBAL_BUF_NUM_VARS);

    ident_t gm = sh_fresh(sh, "global_motion");
    // clang-format off
#pragma GLSLP /* sh_motion_global */                                            \
    @if (dir == PL_MOTION_FORWARD)                                              \
    #define $gm vec3(global_mv_fwd, global_confidence_fwd)                      \
    @else                                                                       \
    #define $gm vec3(global_mv_bwd, global_confidence_bwd)                      \

    // clang-format on
    return gm;
}

bool pl_motion_get_global(pl_shader_obj state, enum pl_motion_direction dir,
                          float *out_x, float *out_y, float *out_confidence)
{
    pl_buf global = pl_motion_get_global_buf(state, dir);
    if (!global)
        return false;

    struct global_buf_data data;
    if (!pl_buf_read(state->gpu, global, 0, &data, sizeof(data)))
        return false;

    if (out_x)
        *out_x = data.global_mv[0];
    if (out_y)
        *out_y = data.global_mv[1];
    if (out_confidence)
        *out_confidence = data.global_confidence;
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
           a->fill_threshold == b->fill_threshold &&
           a->scale == b->scale;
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

    if (!(params->fill_threshold >= 0.0f && params->fill_threshold <= 1.0f)) {
        PL_ERR(gpu, "pl_motion_estimate: fill_threshold must be in [0, 1]!");
        return false;
    }

    if (!(params->scale > 0.0f && params->scale <= 1.0f)) {
        PL_ERR(gpu, "pl_motion_estimate: scale must be in (0, 1]!");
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

// Convert an input frame to luma, at the resolution of `out`.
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
    pl_tex flow_tex = s->input;
    pl_buf gain_buf = dir->gain;

    const int bs = obj->params.block_size_coarse;
    const int tex_w = prev_tex->params.w, tex_h = prev_tex->params.h;
    const int grid_w = flow_tex->params.w, grid_h = flow_tex->params.h;
    const int threads = 64;
    const float fbs = bs;

    // SSD of a block at which a block without any texture counts half: a
    // mean squared error of 4 code values (8 bit) per pixel.
    const float flat = 4.0f * bs * bs / (255.0f * 255.0f);

    pl_shader sh = pass_begin(dispatch, threads, 1,
                              threads * sizeof(float[2]),
                              "motion brightness gain (%dx%d blocks)", grid_w,
                              grid_h);
    if (!sh)
        return false;

    ident_t prev  = bind_tex(sh, "prev", prev_tex);
    ident_t flow = bind_tex(sh, "flow", flow_tex);
    bind_buf(sh, "gain_out", gain_buf, PL_DESC_ACCESS_WRITEONLY, &gain_var, 1);
    ident_t next  = bind_tex_linear(sh, "next", next_tex, NULL, NULL);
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
    int tid = int(gl_LocalInvocationIndex);                                     \
    vec2 size = vec2(${const int: tex_w}, ${const int: tex_h});                 \
    vec2 sum = vec2(0.0);                                                       \
    /* A single work group shares all blocks among its threads. */              \
    for (int i = tid; i < ${const int: grid_w * grid_h};                        \
         i += ${const int: threads})                                            \
    {                                                                           \
        ivec2 blk = ivec2(i % ${const int: grid_w}, i / ${const int: grid_w});  \
        vec2 mv = texelFetch($flow, blk, 0).xy;                                 \
        vec2 org = vec2(blk * ${const int: bs});                                \
        if (any(lessThan(org + mv, vec2(0.0))) ||                               \
            any(greaterThan(org + mv + ${const float: fbs}, size)) ||           \
            any(greaterThan(org + ${const float: fbs}, size)))                  \
            continue;                                                           \
                                                                                \
        vec2 mean = vec2(0.0);                                                  \
        for (int j = 0; j < ${const int: bs * bs}; j++) {                       \
            vec2 pos = org + vec2(j % ${const int: bs}, j / ${const int: bs});  \
            mean.x += texelFetch($prev, ivec2(pos), 0).r;                       \
            mean.y += textureLod($next, (pos + 0.5 + mv) / size, 0.0).r;        \
        }                                                                       \
        mean /= ${const float: fbs * fbs};                                      \
                                                                                \
        /* How far the textures of the two blocks differ, relative to how much  \
         * texture there is. */                                                 \
        float ssd = 0.0, energy = 0.0;                                          \
        for (int j = 0; j < ${const int: bs * bs}; j++) {                       \
            vec2 pos = org + vec2(j % ${const int: bs}, j / ${const int: bs});  \
            float r = texelFetch($prev, ivec2(pos), 0).r - mean.x;              \
            float t = textureLod($next, (pos + 0.5 + mv) / size, 0.0).r         \
                    - mean.y;                                                   \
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
        change = sign(change) *                                                 \
                 max(abs(change) - ${const float: MOTION_GAIN_DEADZONE}, 0.0);  \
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
    const struct motion_geometry *geom = params->priv;
    cand_fill(geom->radius, data);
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
    pl_tex parent_tex = s->input, out_tex = s->output;

    // The top level has no vectors of a coarser level to start from,
    // so it compares the blocks without their means: a change in
    // brightness between the frames, as on a fade, otherwise outweighs
    // the match of the content. Its vectors then measure that change,
    // which the levels below compensate.
    const bool top = level == dir->input.num - 1;
    const bool base = level == 0;
    const bool coarsest = top && !base;
    pl_buf gain_buf = top ? NULL : dir->gain;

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

    struct motion_geometry geometry;
    if (!motion_plan(gpu, &obj->params, coarsest,
                     motion_seeds_plan(parent_tex != NULL, prior_tex != NULL),
                     base, top, out_tex->params.w, out_tex->params.h,
                     &geometry))
        return false;

    const struct motion_geometry *geom = &geometry;
    const int bs      = geom->block_size;
    const int r       = geom->radius;
    const int bpgx    = geom->bpgx, bpgy = geom->bpgy;
    const int bpg     = bpgx * bpgy;
    const int tpb     = geom->threads_block;
    const int threads = bpg * tpb;
    const int ncand   = PL_SQUARE(2 * r + 1);
    const int nseed = geom->seeds.num;
    const bool subpixel = geom->subpixel;
    const int wr = r + subpixel; // radius of the search window

    // Total size of tile.
    const int ref_w = bpgx * bs, ref_h = bpgy * bs;

    const bool zero_mean = geom->zero_mean;
    const float block_px = bs * bs;

    const struct motion_shmem_layout shmem =
        motion_compute_shmem_layout(bs, r, bpgx, bpgy, nseed, subpixel,
                                    zero_mean);
    const int win = shmem.win;
    const int win_stride = shmem.win_stride;
    const int block_stride = shmem.block_stride;

    const int tex_w = prev_tex->params.w, tex_h = prev_tex->params.h;
    const int grid_w = out_tex->params.w, grid_h = out_tex->params.h;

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
        .object   = &obj->cand_lut[coarsest],
        .var_type = PL_VAR_SINT,
        .lut_type = SH_LUT_UNIFORM,
        .method   = SH_LUT_NONE,
        .width    = ncand,
        .comps    = 2,
        .fill     = cand_lut_fill,
        .priv     = (void *) geom,
    ));

    if (!cand) {
        PL_ERR(sh, "pl_motion_estimate: failed uploading candidate LUT!");
        goto error;
    }

    // Describe the textures for the reference frames and motion vector output.
    ident_t prev = bind_tex(sh, "prev", prev_tex);
    ident_t next = bind_tex(sh, "next", next_tex);
    ident_t prev_quad = sh_tex_quad(sh, 0x1, prev, &prev_tex->params);
    ident_t next_quad = sh_tex_quad(sh, 0x1, next, &next_tex->params);
    ident_t out = bind_img(sh, "out_mv", out_tex);
    ident_t gain = get_target_gain(sh, gain_buf);

    // Bind the flow field of the previous motion search image pyramid level,
    // unless this is the coarsest (first) level of the motion search.
    const bool has_parent = parent_tex != NULL;
    const int parent_w = has_parent ? parent_tex->params.w : 0;
    const int parent_h = has_parent ? parent_tex->params.h : 0;
    const int rank_parent = geom->seeds.rank[MOTION_SEED_PARENT];
    const int rank_x = geom->seeds.rank[MOTION_SEED_PARENT_X];
    const int rank_y = geom->seeds.rank[MOTION_SEED_PARENT_Y];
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
    const int rank_prior = geom->seeds.rank[MOTION_SEED_PRIOR];
    const bool prior_neg = prior_kind != MOTION_PRIOR_SAME;
    const bool prior_inv = prior_kind == MOTION_PRIOR_INVERT;
    const float fbs = bs;
    ident_t prior = NULL_IDENT;
    if (has_prior) {
        prior = bind_tex(sh, "prior", prior_tex);
    }

    // Partial SSD of each seed candidate of each block of the tile, one per
    // thread of the block, and of the differences themselves for the
    // zero-mean SSD. Not needed if there is only a single candidate.
    ident_t put_sum2 = NULL_IDENT, total_sum2 = NULL_IDENT;
    ident_t put_sum = NULL_IDENT, total_sum = NULL_IDENT;
    if (nseed > 1) {
        sh_partial_sums(sh, PL_VAR_UINT, 0x1, bpg, parts, nseed, &put_sum2,
                        &total_sum2);
        if (zero_mean) {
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
    /* All pixels of the tile in the reference frame. */                        \
    shared uint sRef[${const int: ref_w * ref_h}];                              \
    /* Search windows in the target frame for each block of the tile. */        \
    shared uint sTgt[${const int: bpg * block_stride}];                         \
    /* Minimum cost of all candidates for each block. */                        \
    shared uint best_cost[${const int: bpg}];                                   \
    /* Deterministic tie breaking rank. */                                      \
    shared uint best_rank[${const int: bpg}];                                   \
    @if (subpixel) {                                                            \
        /* Cost one pixel before and after the winner of each block, on x and   \
         * then on y. */                                                        \
        shared uint near_cost[${const int: 4 * bpg}];                           \
        uint luma8b(float x) {                                                  \
            return uint(round(clamp(x, 0.0, 1.0) * 255.0));                     \
        }                                                                       \
    @}                                                                          \
    uvec4 luma8b(vec4 x) {                                                      \
        return uvec4(round(clamp(x, 0.0, 1.0) * 255.0));                        \
    }                                                                           \
                                                                                \
    @if (has_parent) {                                                          \
        /* Use the winning motion search candidate from the previous motion     \
         * search pyramid level. We assume that the resolution of the image     \
         * pyramid could be perfectly halved at each level, and that block      \
         * (x,y) in the parent level corresponds to blocks (i,j) in the current \
         * level for i in {2*x, 2*x+1}, j in {2*y, 2*y+1}. */                   \
        ivec2 parent_seed(ivec2 blk) {                                          \
            ivec2 p = clamp(blk / 2, ivec2(0),                                  \
                            ivec2(${const int: parent_w},                       \
                                  ${const int: parent_h}) - 1);                 \
            /* Multiply by two to account for change in scale between pyramid   \
             * levels. */                                                       \
            return 2 * ivec2(texelFetch($parent, p, 0).xy);                     \
        }                                                                       \
    @}                                                                          \
                                                                                \
    @if (has_prior) {                                                           \
        /* Use the vector of the corresponding block in the same motion search  \
         * pyramid level of the prior field, see `motion_prior`. */             \
        ivec2 prior_seed(ivec2 blk) {                                           \
            ivec2 p = clamp(blk, ivec2(0),                                      \
                            ivec2(${const int: prior_w},                        \
                                  ${const int: prior_h}) - 1);                  \
            vec2 mv = texelFetch($prior, p, 0).xy;                              \
            @if (prior_inv) {                                                   \
                /* The prior field maps its blocks onto the frame of this       \
                 * search. Find the block that lands on this one, i.e. solve    \
                 * `pos = q + mv(q)` for `q`, by fixed point iteration. */      \
                vec2 pos = (vec2(blk) + 0.5) * ${const float: fbs};             \
                for (int i = 0; i < 2; i++) {                                   \
                    ivec2 q = ivec2(floor((pos - mv) / ${const float: fbs}));   \
                    q = clamp(q, ivec2(0), ivec2(${const int: prior_w},         \
                                                 ${const int: prior_h}) - 1);   \
                    mv = texelFetch($prior, q, 0).xy;                           \
                }                                                               \
            @}                                                                  \
            @if (prior_neg)                                                     \
                mv = -mv;                                                       \
            return ivec2(round(mv));                                            \
        }                                                                       \
    @}                                                                          \
                                                                                \
    /* Sum of the (squared) differences between `a` and `b`. */                 \
    void sqdiff(uvec4 a, uvec4 b, inout int sum, inout uint sum2) {             \
        ivec4 d = ivec4(a) - ivec4(b);                                          \
        uvec4 d2 = uvec4(d * d);                                                \
        sum  +=  d.x +  d.y +  d.z +  d.w;                                      \
        sum2 += d2.x + d2.y + d2.z + d2.w;                                      \
    }                                                                           \
                                                                                \
    /* The SSD of a block without the difference of the two blocks' means,      \
     * from the sum of its differences: sum((d - mean(d))^2). */                \
    uint zero_mean_ssd(uint ssd, int sum) {                                     \
        float dc = float(sum) * float(sum) / ${const float: block_px};          \
        return ssd - min(ssd, uint(dc));                                        \
    }                                                                           \
                                                                                \
    /* Sum of squared differences between reference block `b` and the block     \
     * at `offset` within its search window in shared memory. */                \
    uint window_ssd(int b, ivec2 offset) {                                      \
        int bx = b % ${const int: bpgx};                                        \
        int by = b / ${const int: bpgx};                                        \
        uint ssd = 0u;                                                          \
        int sum = 0;                                                            \
        for (int i = 0; i < ${const int: bs}; i++) {                            \
            int ref_row = (by * ${const int: bs} + i) * ${const int: ref_w}     \
                        + bx * ${const int: bs};                                \
            int tgt_row = b * ${const int: block_stride}                        \
                        + (offset.y + i) * ${const int: win_stride}             \
                        + offset.x;                                             \
            for (int j = 0; j < ${const int: bs}; j++) {                        \
                int diff = int(sRef[ref_row + j]) - int(sTgt[tgt_row + j]);     \
                ssd += uint(diff * diff);                                       \
                sum += diff;                                                    \
            }                                                                   \
        }                                                                       \
        @if (zero_mean)                                                         \
            ssd = zero_mean_ssd(ssd, sum);                                      \
        return ssd;                                                             \
    }                                                                           \
                                                                                \
    /* Returns seed candidate `i` of block `blk`. */                            \
    ivec2 seed_candidate(ivec2 blk, int i) {                                    \
        @if (has_parent) {                                                      \
            if (i == ${const int: rank_parent})                                 \
                return parent_seed(blk);                                        \
            /* The adjacent block towards the centre of the parent has the same \
             * parent, so only the one on the opposite side has a different one \
             * to seed with. */                                                 \
            ivec2 side = 2 * (blk & 1) - 1;                                     \
            if (i == ${const int: rank_x})                                      \
                return parent_seed(blk + ivec2(side.x, 0));                     \
            if (i == ${const int: rank_y})                                      \
                return parent_seed(blk + ivec2(0, side.y));                     \
        @}                                                                      \
        @if (has_prior) {                                                       \
            if (i == ${const int: rank_prior})                                  \
                return prior_seed(blk);                                         \
        @}                                                                      \
        return ivec2(0);                                                        \
    }
    // clang-format on

    // clang-format off
#pragma GLSL /* motion_search_pass */                                           \
    uint tid = gl_LocalInvocationIndex;                                         \
    int b  = int(tid) / ${const int: tpb};  /* block within the tile */         \
    int c0 = int(tid) % ${const int: tpb};  /* first candidate of thread */     \
    /* The block of pixels within the window this thread will search. */        \
    int bx = b % ${const int: bpgx};                                            \
    int by = b / ${const int: bpgx};                                            \
    ivec2 tile = ivec2(gl_WorkGroupID.xy) * ivec2(${const int: bpgx},           \
                                                  ${const int: bpgy});          \
    /* The index of this thread's block of pixels within the grid of blocks. */ \
    ivec2 blk  = tile + ivec2(bx, by);                                          \
    ivec2 size = ivec2(${const int: tex_w}, ${const int: tex_h});               \
                                                                                \
    if (tid < ${const uint: bpg}) {                                             \
        best_cost[tid] = 0xFFFFFFFFu;                                           \
        best_rank[tid] = 0xFFFFFFFFu;                                           \
    }                                                                           \
                                                                                \
    /* Score the seed candidates of this thread's block. Each thread of the     \
     * block sums a share of its pixels, read from the textures, so that none   \
     * has to wait for another. */                                              \
    ivec2 seed = ivec2(0);                                                      \
    @if (nseed > 1) {                                                           \
        ivec2 sd[${const int: nseed}];                                          \
        int psum[${const int: nseed}];                                          \
        uint psum2[${const int: nseed}];                                        \
        for (int i = 0; i < ${const int: nseed}; i++) {                         \
            sd[i] = seed_candidate(blk, i);                                     \
            psum[i]  = 0;                                                       \
            psum2[i] = 0u;                                                      \
        }                                                                       \
        for (int j = c0; j < ${const int: units}; j += ${const int: tpb}) {     \
            ivec2 pos = blk * ${const int: bs}                                  \
                      + 2 * ivec2(j % ${const int: bs / 2},                     \
                                  j / ${const int: bs / 2});                    \
            uvec4 ref_px = luma8b($prev_quad(pos));                             \
            for (int i = 0; i < ${const int: nseed}; i++)                       \
                sqdiff(ref_px, luma8b($gain * $next_quad(pos + sd[i])),         \
                       psum[i], psum2[i]);                                      \
        }                                                                       \
        if (c0 < ${const int: parts}) {                                         \
            for (int i = 0; i < ${const int: nseed}; i++) {                     \
                $put_sum2(b, c0, i, psum2[i]);                                  \
                @if (zero_mean)                                                 \
                    $put_sum(b, c0, i, psum[i]);                                \
            }                                                                   \
        }                                                                       \
    @}                                                                          \
                                                                                \
    /* Load block from reference image into shared memory. We clamp coordinates \
     * and pad partial blocks that extend past the image boundaries. */         \
    for (uint i = tid; i < ${const uint: ref_w * ref_h / 4};                    \
         i += ${const uint: threads})                                           \
    {                                                                           \
        ivec2 elem = 2 * ivec2(int(i) % ${const int: ref_w / 2},                \
                               int(i) / ${const int: ref_w / 2});               \
        uvec4 px = luma8b($prev_quad(tile * ${const int: bs} + elem));          \
        int j = elem.y * ${const int: ref_w} + elem.x;                          \
        sRef[j] = px.x;                                                         \
        sRef[j + 1] = px.y;                                                     \
        sRef[j + ${const int: ref_w}] = px.z;                                   \
        sRef[j + ${const int: ref_w + 1}] = px.w;                               \
    }                                                                           \
                                                                                \
    /* Pick the seed candidate with the lowest SSD, the first one on ties, to   \
     * center the search window of the block on. */                             \
    @if (nseed > 1) {                                                           \
        barrier();                                                              \
        uint best_ssd = 0xFFFFFFFFu;                                            \
        for (int i = 0; i < ${const int: nseed}; i++) {                         \
            uint ssd = $total_sum2(b, i);                                       \
            @if (zero_mean)                                                     \
                ssd = zero_mean_ssd(ssd, $total_sum(b, i));                     \
            if (ssd < best_ssd) {                                               \
                best_ssd = ssd;                                                 \
                seed = sd[i];                                                   \
            }                                                                   \
        }                                                                       \
    @}                                                                          \
                                                                                \
    /* Load the search window of this thread's block from the target image into \
     * shared memory. Pad rows of the search window in shared memory to avoid   \
     * bank conflicts. */                                                       \
    ivec2 origin = blk * ${const int: bs} + seed - ${const int: wr};            \
    int win_base = b * ${const int: block_stride};                              \
    for (int i = c0; i < ${const int: win * win / 4}; i += ${const int: tpb}) { \
        ivec2 elem = 2 * ivec2(i % ${const int: win / 2},                       \
                               i / ${const int: win / 2});                      \
        uvec4 px = luma8b($gain * $next_quad(origin + elem));                   \
        int j = win_base + elem.y * ${const int: win_stride} + elem.x;          \
        sTgt[j] = px.x;                                                         \
        sTgt[j + 1] = px.y;                                                     \
        sTgt[j + ${const int: win_stride}] = px.z;                              \
        sTgt[j + ${const int: win_stride + 1}] = px.w;                          \
    }                                                                           \
    barrier();  /* make sure all elements are loaded into shared memory */      \
                                                                                \
    /* Compute the sum of squared differences (SSD) of all candidates of each   \
     * block. One thread loads all elements of a given candidate. */            \
    uint best = 0xFFFFFFFFu, rank = 0xFFFFFFFFu;                                \
    for (int c = c0; c < ${const int: ncand}; c += ${const int: tpb}) {         \
        ivec2 cand_offset = $cand(c);                                           \
        /* Change the candidate offset into coordinates within the window */    \
        cand_offset += ${const int: wr};                                        \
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
    @if (subpixel) {                                                            \
        for (int i = c0; i < 4; i += ${const int: tpb}) {                       \
            ivec2 adj = winner;                                                 \
            adj[i / 2] += 2 * (i % 2) - 1;                                      \
            near_cost[4 * b + i] = window_ssd(b, adj + ${const int: wr});       \
        }                                                                       \
        barrier();                                                              \
    @}                                                                          \
    if (c0 == 0 && blk.x < ${const int: grid_w} &&                              \
        blk.y < ${const int: grid_h})                                           \
    {                                                                           \
        vec2 mv = vec2(seed + winner);                                          \
        @if (subpixel) {                                                        \
            /* Move to the vertex of the parabola through the cost of the       \
             * winner and of its two neighbours, separately for each axis. It   \
             * is within half a pixel if the winner is the lowest of the three, \
             * which the neighbours outside of the search need not respect. */  \
            vec2 prev = vec2(near_cost[4 * b], near_cost[4 * b + 2]);           \
            vec2 next = vec2(near_cost[4 * b + 1], near_cost[4 * b + 3]);       \
            vec2 curv = prev + next - vec2(2.0 * float(best_cost[b]));          \
            vec2 off = 0.5 * (prev - next) / max(curv, vec2(1.0));              \
            mv += clamp(off, vec2(-0.5), vec2(0.5));                            \
        @}                                                                      \
        imageStore($out, blk, vec4(mv, 0.0, 0.0));                              \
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
    pl_tex flow_tex = s->input, out_tex = s->output;
    const bool top = level == dir->input.num - 1;
    pl_buf gain_buf = top ? NULL : dir->gain;

    const int bs = obj->params.block_size_coarse;
    const int grid_w = out_tex->params.w, grid_h = out_tex->params.h;
    const int tex_w = prev_tex->params.w, tex_h = prev_tex->params.h;

    // A work group covers `gx` x `gy` blocks, with one thread per row. Every
    // other row of a block tells the candidates apart as well as all of them,
    // so each thread takes half of an even row.
    const int gx = PL_CLAMP(64 / bs, 1, 8), gy = 4;
    const int span = bs / 2;
    const int bw = gx * bs, bh = gy;
    const size_t shmem = bw * bh * 8 * sizeof(float);

    pl_shader sh = pass_begin(dispatch, bw, bh, shmem,
                              "motion vector smoothing (3x3, %dx%d blocks)",
                              grid_w, grid_h);
    if (!sh)
        return false;

    ident_t flow = bind_tex(sh, "flow_in", flow_tex);
    ident_t out = bind_img(sh, "flow_out", out_tex);
    ident_t load_block = sh_tex_load_block(sh, 3, 3, 0x3, flow,
                                           &flow_tex->params);
    ident_t prev = bind_tex(sh, "prev", prev_tex);
    ident_t gain = get_target_gain(sh, gain_buf);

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
    ivec2 grid = ivec2(${const int: grid_w}, ${const int: grid_h});             \
    ivec2 size = ivec2(${const int: tex_w}, ${const int: tex_h});               \
    ivec2 tid  = ivec2(gl_LocalInvocationID.xy);                                \
    int row    = tid.x % ${const int: bs};                                      \
    ivec2 blk  = ivec2(gl_WorkGroupID.xy) *                                     \
                 ivec2(${const int: gx}, ${const int: gy}) +                    \
                 ivec2(tid.x / ${const int: bs}, tid.y);                        \
    int group  = tid.y * ${const int: gx} + tid.x / ${const int: bs};           \
                                                                                \
    /* The 3x3 neighbourhood around this block, clamped. */                     \
    vec2 mv[9];                                                                 \
    $load_block(blk - 1, mv);                                                   \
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
    for (int j = 0; j < ${const int: span}; j++) {                              \
        ivec2 off = ivec2(j + (row & 1) * ${const int: span}, row & ~1);        \
        ivec2 pos = min(blk * ${const int: bs} + off, size - 1);                \
        float r = texelFetch($prev, pos, 0).r;                                  \
        vec2 c = vec2(pos) + vec2(0.5);                                         \
        for (int k = 0; k < 8; k++) {                                           \
            vec2 v = mv[k < 4 ? k : k + 1].xy;                                  \
            float t = $gain * textureLod($next, (c + v) * $next_pt, 0.0).r;     \
            float d = r - t;                                                    \
            ssd[k] += d * d;                                                    \
        }                                                                       \
    }                                                                           \
    for (int k = 0; k < 8; k++)                                                 \
        $put_sum(group, row, k, ssd[k]);                                        \
    barrier();                                                                  \
                                                                                \
    if (all(lessThan(blk, grid)) && row == 0) {                                 \
        /* Without any neighbour inside the grid, keep the block's vector. */   \
        vec2 best = mv[4].xy;                                                   \
        float best_ssd = 1e30;                                                  \
        for (int k = 0; k < 8; k++) {                                           \
            int i = k < 4 ? k : k + 1;                                          \
            ivec2 p = blk + ivec2(i % 3, i / 3) - 1;                            \
            float sum = $total_sum(group, k);                                   \
            bool inside = all(equal(p, clamp(p, ivec2(0), grid - 1)));          \
            if (inside && sum < best_ssd) {                                     \
                best = mv[i].xy;                                                \
                best_ssd = sum;                                                 \
            }                                                                   \
        }                                                                       \
                                                                                \
        imageStore($out, blk, vec4(best, 0.0, 0.0));                            \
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
    pl_tex flow_tex = s->input, out_tex = s->output;
    pl_tex prev_tex = pl_pyramid_base(dir->input);
    pl_tex next_tex = pl_pyramid_base(obj->dir[!d].input);
    pl_buf gain_buf = dir->gain;

    const int bs = obj->params.block_size_coarse;
    const int w = prev_tex->params.w, h = prev_tex->params.h;
    const int grid_w = flow_tex->params.w, grid_h = flow_tex->params.h;
    const int sub_w = out_tex->params.w, sub_h = out_tex->params.h;
    const int sub = 4, win = sub + 2;
    const int ncand = 9 + 4 * MOTION_REFINE_4X4_RINGS;

    pl_shader sh = pass_begin(dispatch, 8, 8, 0,
                              "motion vector refinement (4x4, %dx%d)", sub_w,
                              sub_h);
    if (!sh)
        return false;

    ident_t flow = bind_tex(sh, "blocks", flow_tex);
    ident_t out = bind_img(sh, "sub_out", out_tex);
    ident_t prev = bind_tex(sh, "prev", prev_tex);
    ident_t next = bind_tex(sh, "next", next_tex);
    ident_t load_block = sh_tex_load_block(sh, win, win, 0x1, prev,
                                           &prev_tex->params);
    ident_t block_ssd = sh_block_ssd(sh, win, win, 0, next, &next_tex->params);
    ident_t gain = get_target_gain(sh, gain_buf);

    // clang-format off
#pragma GLSL /* motion_refine_4x4_pass */                                       \
    ivec2 size = ivec2(${const int: w}, ${const int: h});                       \
    ivec2 grid = ivec2(${const int: grid_w}, ${const int: grid_h});             \
    ivec2 sb = ivec2(gl_GlobalInvocationID.xy);                                 \
    if (all(lessThan(sb, ivec2(${const int: sub_w}, ${const int: sub_h})))) {   \
        /* Origin of the sub-block in the frame, and the block its centre is    \
         * in. */                                                               \
        ivec2 org = sb * ${const int: sub};                                     \
        ivec2 blk = min(org + ${const int: sub / 2}, size - 1)                  \
                  / ${const int: bs};                                           \
        float ref_px[${const int: win * win}];                                  \
        $load_block(org - 1, ref_px);                                           \
                                                                                \
        /* The own block first, then its neighbours, then the far rings. */     \
        const ivec2 cand[${const int: ncand}] = ivec2[${const int: ncand}](     \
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
        const float scale = ${const float: 255.0f / (win * win)};               \
        vec2 best = vec2(0.0), own = vec2(0.0), last = vec2(0.0);               \
        float best_cost = 1e9;                                                  \
        for (int k = 0; k < ${const int: ncand}; k++) {                         \
            /* The others pay the margin: none can beat what is within it. */   \
            if (k > 0 && best_cost <= margin)                                   \
                break;                                                          \
                                                                                \
            ivec2 p = clamp(blk + cand[k], ivec2(0), grid - 1);                 \
            vec2 mv = texelFetch($flow, p, 0).xy;                               \
                                                                                \
            /* Most candidates repeat the own, the previous or the best one. */ \
            vec2 d0 = mv - own, d1 = mv - last, d2 = mv - best;                 \
            if (k > 0 && (dot(d0, d0) < 0.01 || dot(d1, d1) < 0.01 ||           \
                          dot(d2, d2) < 0.01))                                  \
                continue;                                                       \
            if (k == 0)                                                         \
                own = mv;                                                       \
            last = mv;                                                          \
                                                                                \
            /* A candidate is dropped as soon as it has lost. */                \
            float pay = k == 0 ? 0.0 : margin;                                  \
            float limit = (best_cost - pay) / scale;                            \
            float cost = pay + scale * $block_ssd(ref_px, vec2(org - 1) + mv,   \
                                                  $gain, limit);                \
            if (cost < best_cost) {                                             \
                best_cost = cost;                                               \
                best = mv;                                                      \
            }                                                                   \
        }                                                                       \
        imageStore($out, sb, vec4(best, 0.0, 0.0));                             \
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
    pl_tex flow_tex = s->input, out_tex = s->output;
    pl_tex prev_tex = pl_pyramid_base(dir->input);
    pl_tex next_tex = pl_pyramid_base(obj->dir[!d].input);
    pl_buf gain_buf = dir->gain;

    // Refines the output of the 4x4 pass, if there is one
    const int bs = PL_MIN(obj->params.block_size_coarse, 4);
    const int w = out_tex->params.w, h = out_tex->params.h;
    const int grid_w = flow_tex->params.w, grid_h = flow_tex->params.h;

    // SSD over the 9 pixels of the window, in units of the luma textures
    const float margin = MOTION_REFINE_1X1_MARGIN * 9.0f / (255.0f * 255.0f);

    pl_shader sh = pass_begin(dispatch, 16, 16, 0,
                              "motion vector refinement (1x1, %dx%d)", w, h);
    if (!sh)
        return false;

    ident_t flow = bind_tex(sh, "flow_in", flow_tex);
    ident_t out = bind_img(sh, "flow_out", out_tex);
    ident_t prev = bind_tex(sh, "prev", prev_tex);
    ident_t next = bind_tex(sh, "next", next_tex);
    ident_t load_block = sh_tex_load_block(sh, 3, 3, 0x1, prev,
                                           &prev_tex->params);
    ident_t block_ssd = sh_block_ssd(sh, 3, 3, 0, next, &next_tex->params);
    ident_t gain = get_target_gain(sh, gain_buf);

    // clang-format off
#pragma GLSL /* motion_refine_1x1_pass */                                       \
    ivec2 size = ivec2(${const int: w}, ${const int: h});                       \
    ivec2 grid = ivec2(${const int: grid_w}, ${const int: grid_h});             \
    ivec2 pos  = ivec2(gl_GlobalInvocationID.xy);                               \
    if (all(lessThan(pos, size))) {                                             \
        ivec2 blk = pos / ${const int: bs};                                     \
        vec2 org = vec2(pos - 1);                                               \
        float ref_px[9];                                                        \
        $load_block(pos - 1, ref_px);                                           \
                                                                                \
        /* The vector of the pixel's own block comes first. The others pay the  \
         * margin, so none of them can win once it matches within that. */      \
        vec2 cand[9];                                                           \
        cand[0] = texelFetch($flow, blk, 0).xy;                                 \
        vec2 best = cand[0];                                                    \
        float best_ssd = $block_ssd(ref_px, org + best, $gain, 1e30);           \
        if (best_ssd > ${const float: margin}) {                                \
            for (int k = 1; k < 9; k++) {                                       \
                int i = k <= 4 ? k - 1 : k;                                     \
                ivec2 p = clamp(blk + ivec2(i % 3, i / 3) - 1, ivec2(0),        \
                                grid - 1);                                      \
                cand[k] = texelFetch($flow, p, 0).xy;                           \
                /* A vector equal to an earlier one cannot win. */              \
                bool dup = false;                                               \
                for (int j = 0; j < k; j++)                                     \
                    dup = dup || cand[k] == cand[j];                            \
                if (dup)                                                        \
                    continue;                                                   \
                float ssd = ${const float: margin}                              \
                          + $block_ssd(ref_px, org + cand[k], $gain,            \
                                       best_ssd - ${const float: margin});      \
                if (ssd < best_ssd) {                                           \
                    best = cand[k];                                             \
                    best_ssd = ssd;                                             \
                }                                                               \
            }                                                                   \
        }                                                                       \
        imageStore($out, pos, vec4(best, 0.0, 0.0));                            \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = w,
        .height = h,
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

// Checks each vector of `s->input` against `s->other`, by how close the vector
// where it lands comes to leading back, and mixes those that fail with the
// most visible vector around their parent. Writes (mv, conf, vis), and how
// much of each vector was filled in. The final field instead holds the
// confidence in the vector as found, before it was mixed, as `vis`.
static bool motion_check_pass(pl_dispatch dispatch, struct sh_motion_obj *obj,
                              const struct stage *s)
{
    pl_tex frame = obj->dir[s->dir].input.elem[s->level];
    const int w = frame->params.w, h = frame->params.h;
    const int bs = s->block_size;
    const int grid_w = s->input->params.w, grid_h = s->input->params.h;
    const bool has_parent = s->parent != NULL;

    // The coarse fields are refined from the level above, the others from
    // the same level. `blocks` of them make up a block of the parent.
    const int ratio = bs == obj->params.block_size_coarse ? 2 : 1;
    const int blocks = s->parent_size / bs;
    const bool final = s->filled_out == NULL;
    const int pw = has_parent ? s->parent->params.w : 1;
    const int ph = has_parent ? s->parent->params.h : 1;

    pl_shader sh = pass_begin(dispatch, 8, 8, 0,
                              "motion round trip check (%dx%d)", grid_w, grid_h);
    if (!sh)
        return false;

    ident_t flow = bind_tex(sh, "flow", s->input);
    ident_t other = bind_tex(sh, "other", s->other);
    ident_t out = bind_img(sh, "flow_out", s->output);
    ident_t parent = NULL_IDENT, filled_in = NULL_IDENT, filled_out = NULL_IDENT;
    if (has_parent) {
        parent = bind_tex(sh, "parent", s->parent);
        filled_in = bind_tex(sh, "filled_in", s->filled_in);
    }
    if (!final)
        filled_out = bind_img(sh, "filled_out", s->filled_out);

    ident_t conf_fn = sh_fresh(sh, "check_conf");

    // clang-format off
#pragma GLSLH /* motion_check_pass */                                           \
    /* The confidence in a vector, by how far it misses on the round trip. */   \
    float $conf_fn(float dist)                                                  \
    {                                                                           \
        float x = dist * ${const float: 1.0f / MOTION_CHECK_FALLOFF};           \
        return exp(-x * x);                                                     \
    }

#pragma GLSL /* motion_check_pass */                                            \
    ivec2 blk = ivec2(gl_GlobalInvocationID.xy);                                \
    ivec2 grid = ivec2(${const int: grid_w}, ${const int: grid_h});             \
    if (all(lessThan(blk, grid))) {                                             \
        vec2 mv = texelFetch($flow, blk, 0).xy;                                 \
        vec2 to = (vec2(blk) + 0.5) * ${const float: (float) bs} + mv;          \
                                                                                \
        /* How close the vectors of the other direction around where the        \
         * vector lands come to leading back. */                                \
        float dist = 1e30;                                                      \
        ivec2 b0 = ivec2(floor(to / ${const float: (float) bs} - 0.5));         \
        for (int k = 0; k < 4; k++) {                                           \
            ivec2 b = clamp(b0 + ivec2(k & 1, k >> 1), ivec2(0), grid - 1);     \
            dist = min(dist, length(mv + texelFetch($other, b, 0).xy));         \
        }                                                                       \
        float conf = $conf_fn(dist);                                            \
        float found = conf;                                                     \
                                                                                \
        /* The visibility of a vector is the confidence in it, but one that */  \
        /* leaves the frame cannot be checked, so it is kept.               */  \
        float vis = 1.0, filled = 0.0;                                          \
        if (all(greaterThanEqual(to, vec2(0.0))) &&                             \
            all(lessThan(to, vec2(${const int: w}, ${const int: h}))))          \
            vis = conf;                                                         \
                                                                                \
        @if (has_parent) {                                                      \
            /* Filled in vectors agree with the other direction, which is    */ \
            /* filled in from the same content, whether right or not.        */ \
            ivec2 pgrid = ivec2(${const int: pw}, ${const int: ph});            \
            ivec2 pblk = min(blk / ${const int: blocks}, pgrid - 1);            \
            filled = texelFetch($filled_in, pblk, 0).x;                         \
            conf = mix(conf, min(conf, texelFetch($parent, pblk, 0).z), filled);\
                                                                                \
            /* The vector around the parent that is most visible as found,   */ \
            /* rather than filled in. The parent itself wins ties.           */ \
            vec4 best = texelFetch($parent, pblk, 0);                           \
            float best_found = best.w * (1.0 - filled);                         \
            for (int k = 0; k < 9; k++) {                                       \
                ivec2 p = clamp(pblk + ivec2(k % 3, k / 3) - 1, ivec2(0),       \
                                pgrid - 1);                                     \
                vec4 pv = texelFetch($parent, p, 0);                            \
                float f = pv.w * (1.0 - texelFetch($filled_in, p, 0).x);        \
                if (f > best_found) {                                           \
                    best = pv;                                                  \
                    best_found = f;                                             \
                }                                                               \
            }                                                                   \
                                                                                \
            float best_vis = best.w;                                            \
            if (best_vis > vis) {                                               \
                float wp = best_vis * (1.0 - vis);                              \
                float fr = wp / (vis + wp);                                     \
                conf = mix(conf, min(conf, best.z), fr);                        \
                filled = max(filled, fr);                                       \
                mv = (vis * mv + wp * ${const float: (float) ratio} * best.xy)  \
                   / (vis + wp);                                                \
                vis = (vis * vis + wp * best_vis) / (vis + wp);                 \
            }                                                                   \
        @}                                                                      \
                                                                                \
        @if (final) {                                                           \
            imageStore($out, blk, vec4(mv, conf, found));                       \
        @} else {                                                               \
            imageStore($out, blk, vec4(mv, conf, vis));                         \
            imageStore($filled_out, blk, vec4(filled, 0.0, 0.0, 0.0));          \
        @}                                                                      \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = grid_w,
        .height = grid_h,
    ));
}

// Two contiguous histograms describing the global motion in the frame.
// One histogram for each component of the motion vector (x,y).
static const struct pl_buffer_var global_hist_var = {
    .var = {
        .name  = "global_hist",
        .type  = PL_VAR_UINT,
        .dim_v = 1,
        .dim_m = 1,
        .dim_a = 2 * MOTION_GLOBAL_BINS,
    },
    .layout = {
        .offset = 0,
        .size   = 2 * MOTION_GLOBAL_BINS * sizeof(uint32_t),
        .stride = sizeof(uint32_t),
    },
};

// Reusable helper to create global motion and histogram scratch buffers.
static bool global_buf_create(pl_gpu gpu, pl_buf *buf, size_t size,
                              bool host_readable)
{
    // .initial_data doesn't care if it is larger than .size
    static const uint32_t zero[2 * MOTION_GLOBAL_BINS] = { 0 };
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

// Create a histogram of motion from the blocks of `flow_tex` into `hist`.
// NOTE: if the median motion is outside of [-`MOTION_GLOBAL_BINS/2`,
// `MOTION_GLOBAL_BINS-1`], the global motion is clamped.
static bool motion_global_hist_pass(pl_dispatch dispatch,
                                    struct sh_motion_obj *obj,
                                    const struct stage *s)
{
    pl_tex flow_tex = s->input;
    pl_buf hist = obj->scratch.hist;
    const int grid_w = flow_tex->params.w, grid_h = flow_tex->params.h;
    const int dim = MOTION_GLOBAL_WORKGROUP_DIM;
    const size_t shmem = 2 * MOTION_GLOBAL_BINS * sizeof(uint32_t);

    pl_shader sh = pass_begin(dispatch, dim, dim, shmem,
                              "global motion histogram (%dx%d blocks)", grid_w,
                              grid_h);
    if (!sh)
        return false;

    ident_t flow = bind_tex(sh, "flow_in", flow_tex);
    bind_buf(sh, "global_hist_buf", hist, PL_DESC_ACCESS_READWRITE,
             &global_hist_var, 1);

    // clang-format off
#pragma GLSLH /* motion_global_hist_pass */                                     \
    shared uint s_hist[2][${const int: MOTION_GLOBAL_BINS}];

#pragma GLSL /* motion_global_hist_pass */                                      \
    /* One thread per bin. */                                                   \
    int tid = int(gl_LocalInvocationIndex);                                     \
    s_hist[0][tid] = s_hist[1][tid] = 0u; /* zero shared memory */              \
    barrier();                                                                  \
                                                                                \
    ivec2 grid = ivec2(${const int: grid_w}, ${const int: grid_h});             \
    ivec2 blk = ivec2(gl_GlobalInvocationID.xy);                                \
    if (all(lessThan(blk, grid))) {                                             \
        vec2 mv = texelFetch($flow, blk, 0).xy;                                 \
        /* Shift mv in [-128, 128] to bin index in [0, 256). */                 \
        ivec2 bin = ivec2(round(mv)) + ${const int: MOTION_GLOBAL_BINS / 2};    \
        bin = clamp(bin, ivec2(0), ivec2(${const int: MOTION_GLOBAL_BINS - 1}));\
        atomicAdd(s_hist[0][bin.x], 1u);                                        \
        atomicAdd(s_hist[1][bin.y], 1u);                                        \
    }                                                                           \
    barrier();                                                                  \
                                                                                \
    for (int c = 0; c < 2; c++) {                                               \
        if (s_hist[c][tid] != 0u) /* prefer branching over unnecessary atomic */\
            atomicAdd(global_hist[c * ${const int: MOTION_GLOBAL_BINS} + tid],  \
                      s_hist[c][tid]);                                          \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = grid_w,
        .height = grid_h,
    ));
}

// Reads the median from the histogram. Needs to be in a separate shader because
// the shader that builds the histogram uses many blocks.
// TODO: estimate a confidence. It is always 1 for now. One approach would be
// using the proportion of bins in the histogram that are close to the median.
static bool motion_global_median_pass(pl_dispatch dispatch,
                                      struct sh_motion_obj *obj,
                                      const struct stage *s)
{
    const enum dir d = s->dir;
    pl_tex flow = s->input;
    pl_buf hist = obj->scratch.hist, out = obj->dir[d].global_flow;
    const int num = flow->params.w * flow->params.h;
    const size_t shmem = 2 * MOTION_GLOBAL_BINS * sizeof(uint32_t);

    pl_shader sh = pass_begin(dispatch, MOTION_GLOBAL_BINS, 1, shmem,
                              "global motion median (%d blocks)", num);
    if (!sh)
        return false;

    bind_buf(sh, "global_hist_buf", hist, PL_DESC_ACCESS_READWRITE,
             &global_hist_var, 1);
    bind_buf(sh, "global_motion_out", out, PL_DESC_ACCESS_WRITEONLY,
             global_buf_vars[1 << d], GLOBAL_BUF_NUM_VARS);

    // clang-format off
#pragma GLSLH /* motion_global_median_pass */                                   \
    shared uint s_hist[2][${const int: MOTION_GLOBAL_BINS}];

#pragma GLSL /* motion_global_median_pass */                                    \
    /* One thread per bin for loading and clearing the histogram. */            \
    int tid = int(gl_LocalInvocationIndex);                                     \
    for (int c = 0; c < 2; c++) {                                               \
        int g = c * ${const int: MOTION_GLOBAL_BINS} + tid;                     \
        s_hist[c][tid] = global_hist[g];                                        \
        global_hist[g] = 0u;                                                    \
    }                                                                           \
    barrier();                                                                  \
                                                                                \
    /* Single-threaded prefix sum to find the median. */                        \
    if (tid < 2) {                                                              \
        uint sum = 0u;                                                          \
        int i = 0;                                                              \
        for (; i < ${const int: MOTION_GLOBAL_BINS}; i++) {                     \
            sum += s_hist[tid][i];                                              \
            if (sum > ${const uint: num / 2})                                   \
                break;                                                          \
        }                                                                       \
        /* Shift bin index in [0, 256) to mv in [-128, 128). */                 \
        float mv = float(i - ${const int: MOTION_GLOBAL_BINS / 2})              \
                 * vec2(${float: obj->mv_scale[0]},                             \
                        ${float: obj->mv_scale[1]})[tid];                       \
        @if (d == FWD) {                                                        \
            global_mv_fwd[tid] = mv;                                            \
            if (tid == 0)                                                       \
                global_confidence_fwd = 1.0;                                    \
        @} else {                                                               \
            global_mv_bwd[tid] = mv;                                            \
            if (tid == 0)                                                       \
                global_confidence_bwd = 1.0;                                    \
        @}                                                                      \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader        = &sh,
        .dispatch_size = { 1, 1, 1 },
    ));
}

static pl_fmt field_fmt(pl_gpu gpu, enum pl_fmt_type type, int comps, int bits)
{
    pl_fmt fmt = pl_find_fmt(gpu, type, comps, bits, 0,
                             PL_FMT_CAP_STORABLE | PL_FMT_CAP_LINEAR);
    if (!fmt) {
        PL_ERR(gpu, "pl_motion_estimate: no storable, linearly filterable "
                    "%d component %s format available!", comps,
               type == PL_FMT_UNORM ? "unorm" : "float");
    }

    return fmt;
}

// Reduces each 2x2 vectors of `s->input` to the most visible one, by `.w`,
// into `s->output`, a level of the pyramid of `motion_fill_pass`. Also keeps
// the least visibility, for `motion_fill_pass` to skip the blocks that need no
// filling.
static bool motion_fill_reduce_pass(pl_dispatch dispatch,
                                    struct sh_motion_obj *obj,
                                    const struct stage *s)
{
    const int in_w = s->input->params.w, in_h = s->input->params.h;
    const int out_w = s->output->params.w, out_h = s->output->params.h;

    pl_shader sh = pass_begin(dispatch, 16, 16, 0,
                              "motion fill reduce (%dx%d)", out_w, out_h);
    if (!sh)
        return false;

    ident_t in  = bind_tex(sh, "fill_in", s->input);
    ident_t out = bind_img(sh, "fill_out", s->output);

    // clang-format off
#pragma GLSL /* motion_fill_reduce_pass */                                      \
    ivec2 blk = ivec2(gl_GlobalInvocationID.xy);                                \
    if (all(lessThan(blk, ivec2(${const int: out_w}, ${const int: out_h})))) {  \
        vec4 best = vec4(0.0, 0.0, 0.0, -1.0);                                  \
        float least = 1.0;                                                      \
        for (int j = 0; j < 4; j++) {                                           \
            ivec2 c = min(2 * blk + ivec2(j & 1, j >> 1), ivec2(                \
                          ${const int: in_w - 1}, ${const int: in_h - 1}));     \
            vec4 f = texelFetch($in, c, 0);                                     \
            least = min(least, f.w);                                            \
            if (f.w > best.w)                                                   \
                best = f;                                                       \
        }                                                                       \
        imageStore($out, blk, vec4(best.xy, least, best.w));                    \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = out_w,
        .height = out_h,
    ));
}

// Fills in the vectors of `s->input` that are less visible than
// `fill_threshold`, into `s->output`.
//
// Content that is occluded in the other frame cannot be matched, so its vector
// is whatever happened to look similar. It most likely moves like the visible
// content around it. So, from the largest block of `s->fill` down, each block
// that holds such a vector takes over the result of the block around it if
// that is more visible, mixed with its own vector by visibility, and so does
// the vector.
//
// Each level offers the vector of whichever of the 4 blocks nearest to the
// texels is most visible, weighted by how near it is, rather than that of the
// block they are in: the latter would fill a large occluded area with
// squares. Vectors from further away count as less visible when weighed
// against others, see MOTION_FILL_FALLOFF.
static bool motion_fill_pass(pl_dispatch dispatch, struct sh_motion_obj *obj,
                             const struct stage *s)
{
    const int out_w = s->input->params.w, out_h = s->input->params.h;
    pl_tex base_tex = s->fill.elem[0];
    const int grid_w = base_tex->params.w, grid_h = base_tex->params.h;
    const float thresh = obj->params.fill_threshold;
    const int top = s->fill.num - 1;

    pl_shader sh = pass_begin(dispatch, 16, 16, 0,
                              "motion fill (%dx%d)", out_w, out_h);
    if (!sh)
        return false;

    ident_t flow = bind_tex(sh, "flow", s->input);
    ident_t out  = bind_img(sh, "flow_out", s->output);
    ident_t base = bind_tex(sh, "fill_base", base_tex);

    // One thread per 2x2 texels, which share the blocks they are filled from
    // clang-format off
#pragma GLSL /* motion_fill_pass */                                             \
    ivec2 blk = ivec2(gl_GlobalInvocationID.xy);                                \
    const float thresh = ${const float: thresh};                                \
    vec2 fill_mv = vec2(0.0), mv_i;                                             \
    float fill_vis = 0.0, vis_i, near_i;                                        \
    bool inside = all(lessThan(blk, ivec2(${const int: grid_w},                 \
                                          ${const int: grid_h})));              \
    if (inside && texelFetch($base, blk, 0).z < thresh) {
    // clang-format on

    for (int i = top; i >= 0; i--) {
        pl_tex lvl_tex = s->fill.elem[i];
        ident_t lvl = i ? bind_tex(sh, "fill", lvl_tex) : base;
        ident_t vis_quad = i ? sh_tex_quad(sh, 0x8, lvl, &lvl_tex->params)
                             : NULL_IDENT;
        const int lvl_w = lvl_tex->params.w, lvl_h = lvl_tex->params.h;
        // The blocks of level `i` span 2^(i + 1) texels
        const float falloff = expf(-(float) (2 << i) / MOTION_FILL_FALLOFF);

        // clang-format off
#pragma GLSL /* motion_fill_pass */                                             \
        {                                                                       \
            ivec2 lmax = ivec2(${const int: lvl_w - 1},                         \
                               ${const int: lvl_h - 1});                        \
            @if (i > 0) {                                                       \
            vec2 q = (vec2(blk) + 0.5) * ${const float: 1.0f / (1 << i)} - 0.5; \
            ivec2 q0 = ivec2(floor(q));                                         \
            vec2 f = q - vec2(q0);                                              \
            vec4 vq = $vis_quad(q0);                                            \
            vec4 wq = vec4(1.0 - f.x, f.x, 1.0 - f.x, f.x)                      \
                    * vec4(1.0 - f.y, 1.0 - f.y, f.y, f.y) * (vq + 1e-3);       \
            int best = 0;                                                       \
            for (int j = 1; j < 4; j++) {                                       \
                if (wq[j] > wq[best])                                           \
                    best = j;                                                   \
            }                                                                   \
            ivec2 p = clamp(q0 + ivec2(best & 1, best >> 1), ivec2(0), lmax);   \
            vis_i = vq[best];                                                   \
            @} else {                                                           \
            ivec2 p = min(blk, lmax);                                           \
            vis_i = texelFetch($lvl, p, 0).w;                                   \
            @}                                                                  \
            mv_i = texelFetch($lvl, p, 0).xy;                                   \
            near_i = vis_i * ${const float: falloff};                           \
        }                                                                       \
        @if (i == top) {                                                        \
            fill_mv = mv_i;                                                     \
            fill_vis = near_i;                                                  \
        @} else {                                                               \
            if (vis_i < thresh && fill_vis > near_i) {                          \
                fill_mv = (near_i * mv_i + fill_vis * fill_mv)                  \
                        / (near_i + fill_vis);                                  \
            } else {                                                            \
                fill_mv = mv_i;                                                 \
                fill_vis = near_i;                                              \
            }                                                                   \
        @}
        // clang-format on
    }

    // clang-format off
#pragma GLSL /* motion_fill_pass */                                             \
    }                                                                           \
    for (int j = 0; inside && j < 4; j++) {                                     \
        ivec2 c = 2 * blk + ivec2(j & 1, j >> 1);                               \
        if (any(greaterThanEqual(c, ivec2(${const int: out_w},                  \
                                          ${const int: out_h}))))               \
            continue;                                                           \
        vec4 res = texelFetch($flow, c, 0);                                     \
        float vis = res.w;                                                      \
        if (vis < thresh && fill_vis > vis)                                     \
            res.xy = (vis * res.xy + fill_vis * fill_mv) / (vis + fill_vis);    \
        imageStore($out, c, res);                                               \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = grid_w,
        .height = grid_h,
    ));
}

// The field is owned by `obj`. Returns NULL on failure.
static pl_tex field_create(pl_gpu gpu, struct sh_motion_obj *obj, int w, int h,
                           enum pl_fmt_type type, int comps, int bits)
{
    pl_fmt fmt = field_fmt(gpu, type, comps, bits);
    if (!fmt)
        return NULL;

    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w          = w,
        .h          = h,
        .format     = fmt,
        .sampleable = true,
        .storable   = true,
    ));
    if (!tex) {
        PL_ERR(gpu, "pl_motion_estimate: failed creating %dx%d field!", w, h);
        return NULL;
    }

    PL_ARRAY_APPEND(obj, obj->fields, tex);
    return tex;
}

// Converts the final flow field `s->input` to pixels of the frames, into
// `s->output`.
static bool motion_scale_pass(pl_dispatch dispatch, struct sh_motion_obj *obj,
                              const struct stage *s)
{
    const int grid_w = s->input->params.w, grid_h = s->input->params.h;
    pl_shader sh = pass_begin(dispatch, 16, 16, 0,
                              "motion vector scaling (%dx%d)", grid_w, grid_h);
    if (!sh)
        return false;

    ident_t in  = bind_tex(sh, "flow", s->input);
    ident_t out = bind_img(sh, "flow_out", s->output);

    // clang-format off
#pragma GLSL /* motion_scale_pass */                                            \
    ivec2 blk = ivec2(gl_GlobalInvocationID.xy);                                \
    if (all(lessThan(blk, ivec2(${const int: grid_w}, ${const int: grid_h})))) {\
        vec2 scale = vec2(${float: obj->mv_scale[0]},                           \
                          ${float: obj->mv_scale[1]});                          \
        vec4 f = texelFetch($in, blk, 0);                                       \
        imageStore($out, blk, vec4(f.xy * scale, f.zw));                        \
    }
    // clang-format on

    return pl_dispatch_compute(dispatch, pl_dispatch_compute_params(
        .shader = &sh,
        .width  = grid_w,
        .height = grid_h,
    ));
}

// Like `field_create`, for a pyramid of `levels` fields, the first `w` x `h`.
static bool pyramid_create(pl_gpu gpu, struct sh_motion_obj *obj,
                           pl_tex_pyramid *pyramid, int levels, int w, int h,
                           enum pl_fmt_type type, int comps, int bits)
{
    pl_fmt fmt = field_fmt(gpu, type, comps, bits);
    if (!fmt)
        return false;

    PL_ARRAY_APPEND(obj, obj->pyramids, (pl_tex_pyramid) {0});
    pl_tex_pyramid *owned = &obj->pyramids.elem[obj->pyramids.num - 1];
    if (!pl_pyramid_recreate(gpu, obj, owned, levels, pl_tex_params(
            .w          = w,
            .h          = h,
            .format     = fmt,
            .sampleable = true,
            .storable   = true,
        )))
        return false;

    *pyramid = *owned;
    return true;
}

// Appends a stage running `pass` to `obj->stages`, that reads `*field` and
// leaves `output` for the next one there. Returns the new stage.
static struct stage *add_stage(struct sh_motion_obj *obj, enum dir d, int level,
                               pl_tex *field, stage_fn pass, pl_tex output)
{
    PL_ARRAY_APPEND(obj, obj->stages, (struct stage) {
        .pass   = pass,
        .dir    = d,
        .level  = level,
        .input  = *field,
        .output = output,
    });

    if (output)
        *field = output;
    return &obj->stages.elem[obj->stages.num - 1];
}

// Appends the round trip checks of the latest field of each direction in
// `field` against that of the other one, into `output[d]`. `parent[d]` is the
// checked field they were refined from, and `filled[d]` how much of each of its
// vectors was filled in. `bs` and `pbs` are the pixels of `level` per vector
// of the fields and of their parents. With `last`, nothing is refined from the
// output.
static bool add_checks(pl_gpu gpu, struct sh_motion_obj *obj, int level,
                       int bs, int pbs, pl_tex field[NUM_DIRS],
                       const pl_tex parent[NUM_DIRS], pl_tex filled[NUM_DIRS],
                       const pl_tex output[NUM_DIRS], bool last)
{
    const pl_tex unchecked[NUM_DIRS] = { field[FWD], field[BWD] };
    for (enum dir d = 0; d < NUM_DIRS; d++) {
        pl_tex filled_out = NULL;
        if (!last) {
            const int fw = output[d]->params.w, fh = output[d]->params.h;
            filled_out = field_create(gpu, obj, fw, fh, PL_FMT_UNORM, 1, 8);
            if (!filled_out)
                return false;
        }

        PL_ARRAY_APPEND(obj, obj->stages, (struct stage) {
            .pass       = motion_check_pass,
            .dir        = d,
            .level      = level,
            .input      = unchecked[d],
            .output     = output[d],
            .other      = unchecked[!d],
            .parent     = parent[d],
            .filled_in  = parent[d] ? filled[d] : NULL,
            .filled_out = filled_out,
            .block_size = bs,
            .parent_size = pbs,
        });

        field[d] = output[d];
        filled[d] = filled_out;
    }

    return true;
}

static bool motion_setup_search(pl_gpu gpu, struct sh_motion_obj *obj,
                                int w, int h, int levels,
                                pl_tex flow[NUM_DIRS], pl_tex filled[NUM_DIRS])
{
    const bool refined = obj->params.block_size_fine < obj->params.block_size_coarse;

    // The search covers the trailing partial blocks as well
    const int bs = obj->params.block_size_coarse;
    const int fw = PL_DIV_UP(w, bs), fh = PL_DIV_UP(h, bs);
    pl_tex_pyramid raw[NUM_DIRS], smoothed[NUM_DIRS], coarse[NUM_DIRS];
    for (enum dir d = 0; d < NUM_DIRS; d++) {
        if (!pyramid_create(gpu, obj, &raw[d], levels, fw, fh, PL_FMT_FLOAT, 2, 16) ||
            !pyramid_create(gpu, obj, &smoothed[d], levels, fw, fh, PL_FMT_FLOAT, 2, 16) ||
            !pyramid_create(gpu, obj, &coarse[d], levels, fw, fh, PL_FMT_FLOAT, 4, 16))
            return false;
    }

    // Both directions level by level, each seeded by the checked field above
    // it. The temporal prior of the forward search is the checked backward
    // field of the previous frame pair, and that of the backward search the
    // smoothed forward field of the same level, as the check needs both.
    for (int i = levels - 1; i >= 0; i--) {
        const pl_tex prior[NUM_DIRS] = { coarse[BWD].elem[i], smoothed[FWD].elem[i] };
        const pl_tex parent[NUM_DIRS] = { flow[FWD], flow[BWD] };
        const pl_tex checked[NUM_DIRS] = { coarse[FWD].elem[i], coarse[BWD].elem[i] };
        for (enum dir d = 0; d < NUM_DIRS; d++) {
            struct stage *search = add_stage(obj, d, i, &flow[d], motion_search_pass,
                                             raw[d].elem[i]);
            search->other = prior[d];
            add_stage(obj, d, i, &flow[d], motion_smooth_pass, smoothed[d].elem[i]);
        }

        if (!add_checks(gpu, obj, i, bs, 2 * bs, flow, parent, filled, checked,
                        i == 0 && !refined))
            return false;

        if (i == levels - 1) {
            for (enum dir d = 0; d < NUM_DIRS; d++)
                add_stage(obj, d, i, &flow[d], motion_gain_pass, NULL);
        }
    }

    return true;
}

static bool motion_setup_refine(pl_gpu gpu, struct sh_motion_obj *obj,
                                int w, int h, pl_tex flow[NUM_DIRS],
                                pl_tex filled[NUM_DIRS])
{
    int refine[MOTION_MAX_REFINE_PASSES];
    const int num = refine_plan(&obj->params, refine);

    // Interleave directions, starting with the coarsest, and check each level
    // before the next one is refined from it
    for (int i = num - 1; i >= 0; i--) {
        stage_fn pass = refine[i] == 4 ? motion_refine_4x4_pass : motion_refine_1x1_pass;
        const int fw = PL_DIV_UP(w, refine[i]), fh = PL_DIV_UP(h, refine[i]);
        pl_tex refined[NUM_DIRS], fine[NUM_DIRS];
        for (enum dir d = 0; d < NUM_DIRS; d++) {
            refined[d] = field_create(gpu, obj, fw, fh, PL_FMT_FLOAT, 2, 16);
            fine[d] = field_create(gpu, obj, fw, fh, PL_FMT_FLOAT, 4, 16);
            if (!refined[d] || !fine[d])
                return false;
        }

        const pl_tex parent[NUM_DIRS] = { flow[FWD], flow[BWD] };
        for (enum dir d = 0; d < NUM_DIRS; d++)
            add_stage(obj, d, 0, &flow[d], pass, refined[d]);
        const int pbs = i == num - 1 ? obj->params.block_size_coarse : refine[i + 1];
        if (!add_checks(gpu, obj, 0, refine[i], pbs, flow, parent, filled, fine, i == 0))
            return false;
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

    // The latest field of each direction, that the next stages start from,
    // and how much of the latest checked one was filled in
    pl_tex field[NUM_DIRS] = {0}, filled[NUM_DIRS] = {0};
    if (!motion_setup_search(gpu, obj, w, h, levels, field, filled))
        goto error;

    const pl_tex coarse[NUM_DIRS] = { field[FWD], field[BWD] };
    if (!motion_setup_refine(gpu, obj, w, h, field, filled))
        goto error;

    for (enum dir d = 0; params->fill_threshold > 0.0f && d < NUM_DIRS; d++) {
        const int fw = PL_DIV_UP(field[d]->params.w, 2);
        const int fh = PL_DIV_UP(field[d]->params.h, 2);
        const int fill_levels = PL_MIN(MOTION_FILL_LEVELS,
                                       pl_pyramid_max_levels(fw, fh));
        pl_tex_pyramid fill;
        if (!pyramid_create(gpu, obj, &fill, fill_levels, fw, fh,
                            PL_FMT_FLOAT, 4, 16))
            goto error;

        pl_tex reduced = field[d];
        for (int i = 0; i < fill_levels; i++)
            add_stage(obj, d, 0, &reduced, motion_fill_reduce_pass, fill.elem[i]);

        const int ow = field[d]->params.w, oh = field[d]->params.h;
        pl_tex out = field_create(gpu, obj, ow, oh, PL_FMT_FLOAT, 4, 16);
        if (!out)
            goto error;
        struct stage *fill_stage = add_stage(obj, d, 0, &field[d],
                                             motion_fill_pass, out);
        fill_stage->fill = fill;
    }

    // The output is in pixels of the frames, the fields of the estimation in
    // its own
    for (enum dir d = 0; params->scale != 1.0f && d < NUM_DIRS; d++) {
        const int fw = field[d]->params.w, fh = field[d]->params.h;
        pl_tex scaled = field_create(gpu, obj, fw, fh, PL_FMT_FLOAT, 4, 16);
        if (!scaled)
            goto error;
        add_stage(obj, d, 0, &field[d], motion_scale_pass, scaled);
    }

    for (enum dir d = 0; d < NUM_DIRS; d++)
        obj->dir[d].output = field[d];

    // Every level below the top one, and the passes after the search,
    // compensate the gain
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
        if (!global_buf_create(gpu, &obj->scratch.hist,
                               2 * MOTION_GLOBAL_BINS * sizeof(uint32_t),
                               false))
            goto error;

        for (enum dir d = 0; d < NUM_DIRS; d++) {
            if (!(direction & (1 << d)))
                continue;
            if (!global_buf_create(gpu, &obj->dir[d].global_flow,
                                   sizeof(struct global_buf_data), true))
                goto error;

            // From the blocks, even if the field is refined
            pl_tex flow = coarse[d];
            add_stage(obj, d, 0, &flow, motion_global_hist_pass, NULL);
            add_stage(obj, d, 0, &flow, motion_global_median_pass, NULL);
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

    const int frame_w = input->a.tex->params.w;
    const int frame_h = input->a.tex->params.h;
    const int w = scaled_size(frame_w, params);
    const int h = scaled_size(frame_h, params);
    if (!motion_setup(gpu, obj, w, h, params, input->direction,
                      input->features))
        return false;

    obj->mv_scale[0] = (float) frame_w / w;
    obj->mv_scale[1] = (float) frame_h / h;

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

// Mixes the two frames, each sampled at the position offset by the global
// motion, scaled by the frame's distance in time to the intermediate frame.
static bool frame_interp_global(pl_shader sh,
                                const struct pl_frame_interp_input *input,
                                const struct pl_color_space *out_color)
{
    pl_shader_obj state = *input->state;
    if (!pl_motion_get_global_buf(state, PL_MOTION_FORWARD)) {
        PL_ERR(sh, "pl_shader_frame_interp: no global motion estimate "
               "available!");
        return false;
    }

    const struct pl_tex_params *tpars = &input->a.tex->params;
    if (!sh_require(sh, PL_SHADER_SIG_NONE, tpars->w, tpars->h))
        return false;

    sh_describe(sh, "frame interpolation (global motion)");
    ident_t gm = sh_motion_global(sh, state, PL_MOTION_FORWARD);
    pl_assert(gm);

    const float t = PL_CLAMP(input->t, 0.0f, 1.0f);
    const struct pl_motion_estimate_frame *frames[NUM_DIRS] = {
        &input->a, &input->b
    };

    // clang-format off
#pragma GLSL /* pl_shader_frame_interp (global motion) */                       \
    vec4 color;                                                                 \
    {                                                                           \
    vec4 mix_color = vec4(0.0);                                                 \
    vec4 mix_clamped = vec4(0.0);  /* fallback for when global motion offset is \
                                      out of frame for both frames */           \
    float mix_inside = 0.0;  /* sum of weights of the pixels with valid global  \
                                motion offset */                                \
    vec2 gm_pos;  /* pixel position offset by global motion, scaled by t */     \
    float gm_inside;  /* 0 if gm_pos is out of bounds, 1 otherwise */
    // clang-format on

    for (int i = 0; i < NUM_DIRS; i++) {
        pl_tex frame_tex = frames[i]->tex;
        enum pl_tex_sample_mode sample_mode = PL_TEX_SAMPLE_NEAREST;
        if (frame_tex->params.format->caps & PL_FMT_CAP_LINEAR)
            sample_mode = PL_TEX_SAMPLE_LINEAR; // offsets are fractional

        ident_t pos, pt, frame = sh_bind(sh, frame_tex, PL_TEX_ADDRESS_CLAMP,
                                         sample_mode, "frame", NULL, &pos, &pt);
        if (!frame)
            return false;

        // A pixel in the intermediate frame finds its corresponding pixel in
        // frame `a` at (x,y) - t*gm, and in frame `b` at (x,y) + (1-t)*gm.
        const float offset = i == 0 ? -t : 1.0f - t;
        ident_t weight = SH_FLOAT_DYN(i == 0 ? 1.0f - t : t);

        // clang-format off
#pragma GLSL /* pl_shader_frame_interp (global motion) */                       \
        gm_pos = $pos + ${dynamic float: offset} * $gm.xy * $pt;                \
        gm_inside = all(greaterThanEqual(gm_pos, vec2(0.0))) &&                 \
                    all(lessThanEqual(gm_pos, vec2(1.0))) ? 1.0 : 0.0;          \
        color = textureLod($frame, gm_pos, 0.0);
        // clang-format on

        interp_convert(sh, frames[i], out_color);

        // clang-format off
#pragma GLSL /* pl_shader_frame_interp (global motion) */                       \
        mix_clamped += $weight * color;                                         \
        /* Discard pixels that are out of frame. */                             \
        mix_color += gm_inside * $weight * color;                               \
        mix_inside += gm_inside * $weight;
        // clang-format on
    }

    // clang-format off
#pragma GLSL /* pl_shader_frame_interp (global motion) */                       \
    /* Reweight contributions of pixels to only consider those that are in      \
     * frame. */                                                                \
    color = mix_inside > 0.0 ? mix_color / mix_inside : mix_clamped;            \
    }
    // clang-format on

    return true;
}

// Draws the forward flow with the Middlebury color wheel, desaturated towards
// gray where its quality is low
static bool frame_interp_visualize(pl_shader sh,
                                   const struct pl_frame_interp_input *input,
                                   const struct pl_color_space *out_color)
{
    const struct pl_tex_params *tpars = &input->a.tex->params;
    if (!sh_require(sh, PL_SHADER_SIG_NONE, tpars->w, tpars->h))
        return false;

    ident_t flow = sh_motion_flow(sh, *input->state, PL_MOTION_FORWARD);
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
    vec3 uvq = textureLod($flow, $pos, 0.0).xyz;                                \
    vec2 uv = uvq.xy;                                                           \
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
    float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));                        \
    col = mix(vec3(luma), col, uvq.z);                                          \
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
    float f = 1.0 - textureLod($fwd, $pos, 0.0)[${const int: comp}];            \
    float b = 1.0 - textureLod($bwd, $pos, 0.0)[${const int: comp}];            \
    vec4 color = vec4(f * vec3(1.0, 0.0, 0.5) + b * vec3(0.0, 1.0, 0.5), 1.0);
    // clang-format on

    struct pl_color_space csp = pl_color_space_srgb;
    pl_color_space_infer(&csp);
    pl_shader_color_map_ex(sh, NULL, pl_color_map_args(csp, *out_color));
    return true;
}

// Both frames of `input`, bound to a shader for sampling any number of times
struct interp_frames {
    ident_t tex[2];  // bound with linear sampling
    ident_t pos[2];  // position of the output pixel
    ident_t pt[2];   // size of a texel
    ident_t conv[2]; // convert from the texture to the output color space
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
        out->tex[i] = sh_bind(sh, frames[i]->tex, PL_TEX_ADDRESS_CLAMP,
                              PL_TEX_SAMPLE_LINEAR, "frame", NULL,
                              &out->pos[i], &out->pt[i]);
        if (!out->tex[i])
            return false;
    }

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
    ident_t fwd = sh_motion_flow(sh, state, PL_MOTION_FORWARD);
    ident_t bwd = sh_motion_flow(sh, state, PL_MOTION_BACKWARD);
    if (!fwd || !bwd) {
        PL_ERR(sh, "pl_shader_frame_interp: no flow fields available!");
        return false;
    }

    ident_t sharp_a = NULL_IDENT, sharp_b = NULL_IDENT;
    if (params->bicubic) {
        sharp_a = sh_bicubic(sh, fr.tex[0], fr.pt[0], 0.0f, 0.5f);
        sharp_b = sh_bicubic(sh, fr.tex[1], fr.pt[1], 0.0f, 0.5f);
    }

    sh_describe(sh, "frame interpolation (gather)");
    // Leaves the alpha of every sample unused, which the compiler can drop
    const bool opaque = input->a.repr.alpha == PL_ALPHA_NONE &&
                        input->b.repr.alpha == PL_ALPHA_NONE;
    const float t = PL_CLAMP(input->t, 0.0f, 1.0f);
    const int neighbour = MOTION_GATHER_MIX_NEIGHBOUR;
    const float blend = PL_CLAMP(params->gather_mix_blend, 0.0f, 1.0f);

    // clang-format off
#pragma GLSLH /* frame_interp_gather */                                         \
    /* The mix of both frames along `mv`, which leads from frame `a` to frame   \
     * `b` and is at `pos_a` (`pos_b`) at the time `t`. `consistency` is how    \
     * well the flow fields agree with `mv` at either end of it: whether this   \
     * is the content that passes through the pixel at all. The vectors around  \
     * a pixel are those of whatever is there in either frame, which need not   \
     * be what is there at `t`. Each frame is sampled as far as its end agrees, \
     * which also leaves out the frame the content is occluded in. */           \
    vec4 gather_sample(vec2 pos_a, vec2 pos_b, vec2 mv, float t,                \
                       out float quality, out float consistency)                \
    {                                                                           \
        vec2 pa = pos_a - t * mv * ${fr.pt[0]};                                 \
        vec2 pb = pos_b + (1.0 - t) * mv * ${fr.pt[1]};                         \
        vec4 ca = ${fr.conv[0]}(textureLod(${fr.tex[0]}, pa, 0.0));             \
        vec4 cb = ${fr.conv[1]}(textureLod(${fr.tex[1]}, pb, 0.0));             \
        /* Don't sample from outside the frame */                               \
        bool in_a = pa == clamp(pa, 0.0, 1.0);                                  \
        bool in_b = pb == clamp(pb, 0.0, 1.0);                                  \
        float tol = ${const float: MOTION_GATHER_TOLERANCE}                     \
                  + ${const float: MOTION_GATHER_TOLERANCE_REL} * length(mv);   \
        vec3 fa = textureLod($fwd, pa, 0.0).xyz;                                \
        vec3 fb = textureLod($bwd, pb, 0.0).xyz;                                \
        float sa = in_a ? exp(-length(fa.xy - mv) / tol) : 0.0;                 \
        float sb = in_b ? exp(-length(fb.xy + mv) / tol) : 0.0;                 \
        consistency = max(sa, sb);                                              \
        float wa = in_a ? (1.0 - t) * (sa + 1e-3) : 0.0;                        \
        float wb = in_b ? t * (sb + 1e-3) : 0.0;                                \
        quality = min(in_a ? fa.z : 1.0, in_b ? fb.z : 1.0);                    \
        if (!in_a && !in_b)                                                     \
            quality = 0.0;                                                      \
        return wa + wb > 0.0 ? (wa * ca + wb * cb) / (wa + wb)                  \
                             : mix(ca, cb, t);                                  \
    }                                                                           \
                                                                                \
    @if (params->bicubic) {                                                     \
    /* The same, with a sharper filter. */                                      \
    vec4 gather_sample_sharp(vec2 pos_a, vec2 pos_b, vec2 mv, float t)          \
    {                                                                           \
        vec2 pa = pos_a - t * mv * ${fr.pt[0]};                                 \
        vec2 pb = pos_b + (1.0 - t) * mv * ${fr.pt[1]};                         \
        vec4 ca = ${fr.conv[0]}(${sharp_a}(pa));                                \
        vec4 cb = ${fr.conv[1]}(${sharp_b}(pb));                                \
        float wa = pa == clamp(pa, 0.0, 1.0) ? 1.0 - t : 0.0;                   \
        float wb = pb == clamp(pb, 0.0, 1.0) ? t : 0.0;                         \
        return wa + wb > 0.0 ? (wa * ca + wb * cb) / (wa + wb)                  \
                             : mix(ca, cb, t);                                  \
    }                                                                           \
    @}

#pragma GLSL /* frame_interp_gather */                                          \
    vec4 color;                                                                 \
    {                                                                           \
    float t = ${dynamic float: t};                                              \
    vec2 pos_a = ${fr.pos[0]}, pos_b = ${fr.pos[1]};                            \
    /* The vectors, all from frame `a` to frame `b`: the forward and the        \
     * backward one at the pixel, then the forward one behind it and the        \
     * backward one ahead of it along their motion, then the forward and the    \
     * backward one that pass through the pixel at `t`, found by following the  \
     * field from where the pixel's own vectors lead. Thin moving content       \
     * passes through pixels whose own vectors are all those of what is behind  \
     * it. */                                                                   \
    vec2 mv[6];                                                                 \
    /* How many of the vectors each one stands for, 0 for a duplicate. Vectors  \
     * within 1/8 px of each other give nearly the same sample, so only the     \
     * first is sampled. That is not transitive, so a vector only counts        \
     * towards the first one it matches that is not a duplicate itself. It is   \
     * only compared with the pixel's own vectors and the other one of its      \
     * pair: missing a match only costs time. */                                \
    float count[6];                                                             \
    @for (k < 6) {                                                              \
    {                                                                           \
        @if @(k >= 4) {                                                         \
            vec2 v = mv[@k - 4];                                                \
            for (int i = 0; i < ${const int: MOTION_GATHER_TRACE_STEPS}; i++) { \
                @if @(k == 4) {                                                 \
                    v = textureLod($fwd, pos_a - t * v * ${fr.pt[0]}, 0.0).xy;  \
                @} else {                                                       \
                    v = -textureLod($bwd, pos_b + (1.0 - t) * v * ${fr.pt[1]},  \
                                    0.0).xy;                                    \
                @}                                                              \
            }                                                                   \
            mv[@k] = v;                                                         \
        @} else {                                                               \
            vec2 ofs = vec2(0.0);                                               \
            @if @(k >= 2) {                                                     \
                vec2 dir = mv[0] + mv[1];                                       \
                dir = dot(dir, dir) > 0.0 ? normalize(dir) : vec2(1.0, 0.0);    \
                @if @(k == 2)                                                   \
                    ofs = -${const float: neighbour} * dir * ${fr.pt[0]};       \
                @else                                                           \
                    ofs = ${const float: neighbour} * dir * ${fr.pt[0]};        \
            @}                                                                  \
            @if @((k & 1) == 0)                                                 \
                mv[@k] = textureLod($fwd, pos_a + ofs, 0.0).xy;                 \
            @else                                                               \
                mv[@k] = -textureLod($bwd, pos_a + ofs, 0.0).xy;                \
        @}                                                                      \
        count[@k] = 1.0;                                                        \
        @if @(k >= 1) {                                                         \
            if (all(lessThanEqual(abs(mv[@k] - mv[0]), vec2(0.125)))) {         \
                count[0] += 1.0;                                                \
                count[@k] = 0.0;                                                \
            }                                                                   \
        @}                                                                      \
        @if @(k >= 2) {                                                         \
            if (count[@k] > 0.0 && count[1] > 0.0 &&                            \
                all(lessThanEqual(abs(mv[@k] - mv[1]), vec2(0.125))))           \
            {                                                                   \
                count[1] += 1.0;                                                \
                count[@k] = 0.0;                                                \
            }                                                                   \
        @}                                                                      \
        @if @(k >= 3 && (k & 1)) {                                              \
            if (count[@k] > 0.0 && count[@k - 1] > 0.0 &&                       \
                all(lessThanEqual(abs(mv[@k] - mv[@k - 1]), vec2(0.125))))      \
            {                                                                   \
                count[@k - 1] += 1.0;                                           \
                count[@k] = 0.0;                                                \
            }                                                                   \
        @}                                                                      \
    }                                                                           \
    @}                                                                          \
                                                                                \
    /* The samples are weighted by their quality, which never is quite none,    \
     * to have a mean when all of them are bad. */                              \
    vec4 sum = vec4(0.0), plain = vec4(0.0);                                    \
    vec2 mean = vec2(0.0);                                                      \
    float total = 0.0, quality = 0.0, spread = 0.0, q, tc;                      \
    float total_q = 0.0, plain_w = 0.0, count_total = 0.0;                      \
    for (int k = 0; k < 6; k++) {                                               \
        if (count[k] == 0.0)                                                    \
            continue;                                                           \
        vec4 c = gather_sample(pos_a, pos_b, mv[k], t, q, tc);                  \
        /* A sample that does not belong to the pixel is no more trusted for    \
         * the quality of its vector. */                                        \
        float wq = count[k] * (q + 0.02);                                       \
        float wt = wq * tc;                                                     \
        total_q += wq;                                                          \
        sum += wt * c;                                                          \
        plain += count[k] * tc * c;                                             \
        plain_w += count[k] * tc;                                               \
        count_total += count[k];                                                \
        mean += wt * mv[k];                                                     \
        spread += wt * dot(mv[k], mv[k]);                                       \
        quality += wt * q;                                                      \
        total += wt;                                                            \
    }                                                                           \
                                                                                \
    vec4 blend = mix(${fr.conv[0]}(textureLod(${fr.tex[0]}, pos_a, 0.0)),       \
                     ${fr.conv[1]}(textureLod(${fr.tex[1]}, pos_b, 0.0)), t);   \
    /* Where the vectors are not trusted, the plain mean of the samples that    \
     * belong to the pixel, and the blend as far as none does. */               \
    vec4 fallback = plain_w > 1e-6 ? plain / plain_w : blend;                   \
    fallback = mix(blend, fallback,                                             \
                   (1.0 - ${float: blend}) * plain_w / count_total);            \
                                                                                \
    /* Every sample is blurred by its interpolation, and their mean by as far   \
     * as the vectors differ. As far as they do not, by their variance, one     \
     * sample along their mean vector with a sharper filter is better. Only     \
     * needed where the quality is not zero. */                                 \
    total = max(total, 1e-6);                                                   \
    quality /= total_q;                                                         \
    vec4 gathered = sum / total;                                                \
    @if (params->bicubic) {                                                     \
    if (quality > 0.0) {                                                        \
        mean /= total;                                                          \
        spread = max(spread / total - dot(mean, mean), 0.0);                    \
        vec4 sharp = gather_sample_sharp(pos_a, pos_b, mean, t);                \
        gathered = mix(gathered, sharp, exp(-spread));                          \
    }                                                                           \
    @}                                                                          \
    color = mix(fallback, gathered, quality);                                   \
    @if (opaque)                                                                \
        color.a = 1.0;                                                          \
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
    case PL_FRAME_INTERP_QUALITY:
    case PL_FRAME_INTERP_OCCLUSION:
        me_dir = PL_MOTION_BOTH;
        break;
    case PL_FRAME_INTERP_GATHER:
        me_dir = PL_MOTION_BOTH;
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
    case PL_FRAME_INTERP_GATHER:
        return frame_interp_gather(sh, input, &out_color, params);
    case PL_FRAME_INTERP_GLOBAL_MOTION:
        return frame_interp_global(sh, input, &out_color);
    case PL_FRAME_INTERP_VISUALIZE:
        return frame_interp_visualize(sh, input, &out_color);
    case PL_FRAME_INTERP_QUALITY:
        return frame_interp_map(sh, input, 2, "flow quality", &out_color);
    case PL_FRAME_INTERP_OCCLUSION:
        return frame_interp_map(sh, input, 3, "occlusion", &out_color);
    case PL_FRAME_INTERP_ALGO_COUNT:
        break;
    }

    pl_unreachable(); // rejected above
}
