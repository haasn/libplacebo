# Code shared by the Direct3D backends
if components.get('d3d11')
  conf_internal.set('PL_HAVE_DXGI_DEBUG',
    cc.has_header_symbol('dxgidebug.h', 'IID_IDXGIInfoQueue'))
  add_project_arguments(['-DCOBJMACROS'], language: ['c', 'cpp'])
  sources += [
    'dxgi/debug.c',
    'dxgi/formats.c',
    'dxgi/hlsl.c',
    'dxgi/swapchain.c',
    'dxgi/utils.c',
  ]
endif
