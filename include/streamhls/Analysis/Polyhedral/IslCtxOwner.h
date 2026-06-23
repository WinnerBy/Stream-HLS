#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CTX_OWNER_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CTX_OWNER_H

#if STREAMHLS_ENABLE_POLYHEDRAL
struct isl_ctx;
#endif

namespace mlir {
namespace streamhls {
namespace polyhedral {

/// Owns one ISL context for a single PolyhedralScop conversion.
/// All isl_set/map/union objects created during that conversion must use this
/// context. Validation-only parses may use a separate short-lived context.
class IslCtxOwner {
public:
  IslCtxOwner();
  ~IslCtxOwner();
  IslCtxOwner(const IslCtxOwner &) = delete;
  IslCtxOwner &operator=(const IslCtxOwner &) = delete;
  IslCtxOwner(IslCtxOwner &&) noexcept;
  IslCtxOwner &operator=(IslCtxOwner &&) noexcept;

#if STREAMHLS_ENABLE_POLYHEDRAL
  isl_ctx *get() const { return ctx; }
#else
  void *get() const { return nullptr; }
#endif

private:
#if STREAMHLS_ENABLE_POLYHEDRAL
  isl_ctx *ctx = nullptr;
#endif
};

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ISL_CTX_OWNER_H
