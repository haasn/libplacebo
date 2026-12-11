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

#include "formats.h"
#include "gpu.h"

static bool format_support(pl_gpu gpu, const struct d3d_format *fmt,
                           UINT *sup, UINT *sup2)
{
    struct pl_gpu_d3d11 *p = PL_PRIV(gpu);

    // The Direct3D 11.0 debug layer will segfault if CheckFormatSupport is
    // called on a format it doesn't know about
    if (fmt->minor > p->minor)
        return false;

    HRESULT hr = ID3D11Device_CheckFormatSupport(p->dev, fmt->dxfmt, sup);
    if (FAILED(hr))
        return false;

    D3D11_FEATURE_DATA_FORMAT_SUPPORT2 data = { .InFormat = fmt->dxfmt };
    ID3D11Device_CheckFeatureSupport(p->dev, D3D11_FEATURE_FORMAT_SUPPORT2,
                                     &data, sizeof(data));
    *sup2 = data.OutFormatSupport2;
    return true;
}

void pl_d3d11_setup_formats(struct pl_gpu_t *gpu)
{
    struct pl_gpu_d3d11 *p = PL_PRIV(gpu);
    // On >=FL11_0, we use a compute pass for blits. On <FL11_0 we use a
    // raster pass
    pl_dxgi_setup_formats(gpu, format_support, p->fl >= D3D_FEATURE_LEVEL_11_0);
}
