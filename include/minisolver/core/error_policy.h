#pragma once

#include <cstdlib>

#if !defined(MINISOLVER_NO_EXCEPTIONS)
#include <stdexcept>
#endif

namespace minisolver::detail {

[[noreturn]] inline void reject_invalid_argument(const char* message)
{
#if defined(MINISOLVER_NO_EXCEPTIONS)
    (void)message;
    std::abort();
#else
    throw std::invalid_argument(message);
#endif
}

} // namespace minisolver::detail
