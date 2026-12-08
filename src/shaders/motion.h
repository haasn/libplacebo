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

#include "shaders.h"

#include <libplacebo/shaders/motion.h>

// Defines a function `vec2 global(vec2 pos)`, returning the global motion at
// the texture coordinates `pos`, scaled to `w x h`. If `out_conf` is set, it
// receives a macro for the `float` confidence of the global motion.
ident_t sh_motion_global(pl_shader sh, pl_shader_obj state,
                         enum pl_motion_direction dir, int w, int h,
                         ident_t *out_conf);

// Defines a macro `vec4 flow(vec2 pos)`, scaled to `w x h`.
ident_t sh_motion_flow(pl_shader sh, pl_shader_obj state,
                       enum pl_motion_direction dir, int w, int h);
