#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <optional>
#include <string>

namespace mlir {
namespace affine {
class FlatAffineRelation;
class FlatAffineValueConstraints;
} // namespace affine

namespace streamhls {
namespace polyhedral {

struct IslConversionResult {
  std::string text;
  bool parsed = false;
  std::string parseError;
};

std::string getISLSmokeString();

IslConversionResult
convertConstraintsToIslSet(const mlir::affine::FlatAffineValueConstraints &cst,
                           llvm::StringRef tupleName);

IslConversionResult
convertRelationToIslMap(const mlir::affine::FlatAffineRelation &relation,
                          llvm::StringRef inTupleName,
                          llvm::StringRef outTupleName);

IslConversionResult buildScheduleIslMap(llvm::StringRef stmtTupleName,
                                        llvm::ArrayRef<std::string> dimNames,
                                        unsigned lexicalOrder);

IslConversionResult validateIslString(llvm::StringRef islText);

IslConversionResult unionIslSets(llvm::ArrayRef<std::string> setTexts);
IslConversionResult unionIslMaps(llvm::ArrayRef<std::string> mapTexts);

std::string unavailableIslText(llvm::StringRef reason);

std::optional<std::string>
convertSimpleDomainToIslString(llvm::StringRef domainText);

std::optional<std::string>
convertSimpleAccessRelationToIslString(llvm::StringRef relationText);

std::optional<std::string> tryConvertRelationToIsl(llvm::StringRef relationText);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H
