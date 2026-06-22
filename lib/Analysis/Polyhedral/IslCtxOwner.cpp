#include "streamhls/Analysis/Polyhedral/IslCtxOwner.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/ctx.h"
#endif

using namespace mlir::streamhls::polyhedral;

IslCtxOwner::IslCtxOwner() {
#if STREAMHLS_ENABLE_POLYHEDRAL
  ctx = isl_ctx_alloc();
#endif
}

IslCtxOwner::~IslCtxOwner() {
#if STREAMHLS_ENABLE_POLYHEDRAL
  if (ctx)
    isl_ctx_free(ctx);
#endif
}
