py3.install_sources(
  ['__init__.py', 'backends.py', '_device.py', '_operators.py'],
  subdir: 'liban',
)
py3.install_sources(
  ['tests/__init__.py', 'tests/_devices.py', 'tests/test_liban_shim.py',
   'tests/test_opencl_backend.py', 'tests/test_metal_backend.py', 'tests/test_operators.py',
   'tests/test_runner_hooks.py', 'tests/test_rate_operator_state.py',
   'tests/test_boundary_change.py', 'tests/test_timestep_safeguards.py',
   'tests/test_extrema_monitoring.py', 'tests/test_metal_emu_cache.py',
   'tests/test_light_rain.py'],
  subdir: 'liban/tests',
)
py3.install_sources(
  ['_opencl/__init__.py'],
  subdir: 'liban/_opencl',
)
install_data(
  '_opencl/kernels/anuga_de.cl',
  install_dir: py3.get_install_dir() / 'liban/_opencl/kernels',
)
py3.install_sources(
  ['_metal/__init__.py'],
  subdir: 'liban/_metal',
)
install_data(
  '_metal/kernels/anuga_de.metal',
  install_dir: py3.get_install_dir() / 'liban/_metal/kernels',
)
