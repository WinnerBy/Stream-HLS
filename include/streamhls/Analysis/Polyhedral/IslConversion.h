#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H

#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"

#include <optional>
#include <string>

namespace mlir {
namespace streamhls {
namespace polyhedral {

std::string getISLSmokeString();

std::optional<std::string>
convertSimpleDomainToIslString(llvm::StringRef domainText);

std::optional<std::string>
convertSimpleAccessRelationToIslString(llvm::StringRef relationText);

std::optional<std::string> tryConvertRelationToIsl(llvm::StringRef relationText);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H
