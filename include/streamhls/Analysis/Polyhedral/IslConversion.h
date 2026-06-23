#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "streamhls/Analysis/Polyhedral/IslCtxOwner.h"
#include "streamhls/Analysis/Polyhedral/IslObjectOwner.h"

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
  llvm::SmallVector<std::string, 4> symbolNames;
};

struct UnionBuildResult {
  IslConversionResult result;
  OwnedIslUnionMap liveUnionMap;
  unsigned entries = 0;
  unsigned skipped = 0;
  llvm::SmallVector<std::string, 4> skippedReasons;
};

std::string getISLSmokeString();

IslConversionResult
convertConstraintsToIslSet(const mlir::affine::FlatAffineValueConstraints &cst,
                           llvm::StringRef tupleName, IslCtxOwner &ctxOwner);

IslConversionResult
convertRelationToIslMap(const mlir::affine::FlatAffineRelation &relation,
                        llvm::StringRef inTupleName,
                        llvm::StringRef outTupleName, IslCtxOwner &ctxOwner,
                        llvm::StringRef unsupportedReason = {});

IslConversionResult buildScheduleIslMap(llvm::StringRef stmtTupleName,
                                        llvm::ArrayRef<std::string> dimNames,
                                        unsigned lexicalOrder,
                                        IslCtxOwner &ctxOwner);

IslConversionResult validateIslString(llvm::StringRef islText);
IslConversionResult validateIslUnionSetString(llvm::StringRef islText);
IslConversionResult validateIslUnionMapString(llvm::StringRef islText);

UnionBuildResult unionIslSets(llvm::ArrayRef<std::string> setTexts,
                              IslCtxOwner &ctxOwner);
UnionBuildResult unionIslMaps(llvm::ArrayRef<std::string> mapTexts,
                              IslCtxOwner &ctxOwner);

std::string computeFlowSmoke(llvm::StringRef readUnionText,
                             llvm::StringRef writeUnionText,
                             IslCtxOwner &ctxOwner);

std::string unavailableIslText(llvm::StringRef reason);

std::optional<std::string>
convertSimpleDomainToIslString(llvm::StringRef domainText);

std::optional<std::string>
convertSimpleAccessRelationToIslString(llvm::StringRef relationText);

std::optional<std::string> tryConvertRelationToIsl(llvm::StringRef relationText);

/// Returns true when parsed ISL map output dimension count matches memref rank.
bool validateAccessRelationIslMap(llvm::StringRef islText,
                                  unsigned expectedMemrefRank);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CONVERSION_H
