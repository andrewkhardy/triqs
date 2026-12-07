#include <c2py/c2py.hpp>
#include <nda/c2py/converters.hpp>
#include <triqs/c2py_converters/gf.hpp>
#include <triqs/c2py_converters/mesh.hpp>

// include overloaded wrapper functions set_from_fourier
#include "gf_fnt_fourier.hpp"

namespace triqs::gfs {
  /// Keep the real time/frequency Fourier plans and phase factors between calls (on) or not (off, the default).
  void set_fourier_real_cache(bool on) { fourier_real_cache() = on; }
} // namespace triqs::gfs

#include "gf_fnt_fourier.wrap.cxx"
