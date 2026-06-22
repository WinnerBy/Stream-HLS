#include "streamhls/Analysis/Polyhedral/IslConversion.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/ctx.h"
#include "isl/set.h"
#endif

#include <cstdlib>

using namespace mlir;
using namespace streamhls;
using namespace polyhedral;

std::string polyhedral::getISLSmokeString() {
#if STREAMHLS_ENABLE_POLYHEDRAL
  isl_ctx *ctx = isl_ctx_alloc();
  isl_set *set = isl_set_read_from_str(ctx, "{ [i] : 0 <= i < 4 }");
  char *setStr = isl_set_to_str(set);
  std::string result = setStr ? setStr : "<failed>";
  free(setStr);
  isl_set_free(set);
  isl_ctx_free(ctx);
  return result;
#else
  return "disabled (configure with STREAMHLS_ENABLE_POLYHEDRAL=ON)";
#endif
}

std::optional<std::string>
polyhedral::convertSimpleDomainToIslString(llvm::StringRef domainText) {
  if (domainText.empty() || domainText == "<unavailable>")
    return std::nullopt;
#if STREAMHLS_ENABLE_POLYHEDRAL
  // Full Presburger -> ISL conversion is not implemented yet.
  (void)domainText;
  return std::nullopt;
#else
  (void)domainText;
  return std::nullopt;
#endif
}

std::optional<std::string> polyhedral::convertSimpleAccessRelationToIslString(
    llvm::StringRef relationText) {
  return tryConvertRelationToIsl(relationText);
}

std::optional<std::string>
polyhedral::tryConvertRelationToIsl(llvm::StringRef relationText) {
  if (relationText.empty() || relationText == "<unavailable>")
    return std::nullopt;
#if STREAMHLS_ENABLE_POLYHEDRAL
  // Full MLIR relation -> ISL map conversion is not implemented yet.
  (void)relationText;
  return std::nullopt;
#else
  (void)relationText;
  return std::nullopt;
#endif
}
