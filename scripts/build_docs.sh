#!/usr/bin/env bash
# Build the LaTeX corpus and report which documents compile.
#
# Usage:  bash scripts/build_docs.sh [--keep]
#   --keep   leave the build directory in place for inspecting .log files
#
# Exits non-zero if any document fails to build. Requires latexmk (TeX Live /
# MacTeX). If latexmk is absent the script says so and exits 0, so it stays
# safe to call from CI that has no TeX installed.

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/.build-docs"
KEEP=0
[ "${1:-}" = "--keep" ] && KEEP=1

if ! command -v latexmk >/dev/null 2>&1; then
    echo "latexmk not found - skipping documentation build."
    echo "Install TeX Live, or on macOS: brew install --cask mactex-no-gui"
    exit 0
fi

DOCS=(
    "docs/foundations/CMFO_Fractal_Variational_Calculus.tex"
    "docs/foundations/CMFO_Calculo_Variacional_Fractal_Covariante_v1.3.tex"
    "docs/foundations/CMFO_Calculo_Variacional_Fractal_Covariante_v2.tex"
    "docs/foundations/CMFO_Geometria_Espectral_No_Conmutativa.tex"
    "docs/foundations/addenda/CMFO_Auditoria_Formal_Addendum.tex"
    "docs/theory/latex_source/cmfo-master.tex"
    "docs/theory/CMFO_MASTER.tex"
    "docs/CMFO_Whitepaper.tex"
)

mkdir -p "${BUILD_DIR}"
failed=0
declare -a RESULTS=()

for doc in "${DOCS[@]}"; do
    src="${REPO_ROOT}/${doc}"
    if [ ! -f "${src}" ]; then
        RESULTS+=("MISSING  ${doc}")
        failed=1
        continue
    fi
    # Build from the document's own directory so \input paths resolve.
    if (cd "$(dirname "${src}")" && \
        latexmk -pdf -interaction=nonstopmode -halt-on-error \
                -output-directory="${BUILD_DIR}" "$(basename "${src}")" \
                >"${BUILD_DIR}/$(basename "${src}").out" 2>&1); then
        RESULTS+=("OK       ${doc}")
    else
        RESULTS+=("FAIL     ${doc}")
        failed=1
    fi
done

echo
echo "LaTeX build results"
echo "-------------------"
printf '%s\n' "${RESULTS[@]}"
echo

if [ "${failed}" -ne 0 ]; then
    echo "Some documents did not build. Logs: ${BUILD_DIR}/*.out and *.log"
fi

if [ "${KEEP}" -eq 0 ] && [ "${failed}" -eq 0 ]; then
    rm -rf "${BUILD_DIR}"
fi

exit "${failed}"
