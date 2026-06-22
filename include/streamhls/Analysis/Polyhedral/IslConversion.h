#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H

#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

// ISL integration is intentionally isolated so the dump pass can remain
// sidepath-only and keep compiling when STREAMHLS_ENABLE_POLYHEDRAL is off.
std::string getISLSmokeString();

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H
