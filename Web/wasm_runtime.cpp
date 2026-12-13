/*
 * The two C++ runtime functions behind 'throw', for the WebAssembly build
 * (Web/build.sh): its C++ library has no exceptions. The engines only throw
 * for programming errors (an invalid move, a broken model), never in normal
 * play, and nothing in the web build catches them: such an error is printed
 * (in the browser's console) and stops the module, which the page reports.
 */
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <typeinfo>

extern "C" void* __cxa_allocate_exception(std::size_t size) noexcept
{
  return std::malloc(size);
}

extern "C" [[noreturn]] void __cxa_throw(void* thrown, std::type_info* type,
                                         void (*)(void*))
{
  // Most errors are std::runtime_error (or another std::exception)
  const char* what = "";
  if (type != nullptr && *type != typeid(int))
    what = static_cast<std::exception*>(thrown)->what();
  std::fprintf(stderr, "Hex engine error: %s\n", what);
  std::abort();
}
