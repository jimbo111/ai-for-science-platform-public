#!/usr/bin/env bash
# Build a publishable copy of this repository in a new directory:
#
#     tools/build_public_tree.sh OUT_DIR [--with-collections]
#
# OUT_DIR receives the files tracked at HEAD (git archive, so nothing untracked or ignored, such
# as a local .env, is copied), with papers/ replaced by the public export of the corpus: every
# abstract blanked, reading lists without excerpts, PUBLIC_EXPORT.json written, and the author
# collections left out unless --with-collections is given. See tools/export_public_corpus.py and
# papers/DATA-NOTICE.md. The repository itself is only read. OUT_DIR has no .git; initialise it
# as a new repository yourself.
set -euo pipefail

out=${1:?usage: tools/build_public_tree.sh OUT_DIR [--with-collections]}
coll=--no-collections
[ "${2:-}" = "--with-collections" ] && coll=

root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
if [ -e "$out" ]; then
    echo "$out already exists; choose a new directory" >&2
    exit 1
fi
if [ -n "$(git -C "$root" status --porcelain --untracked-files=no)" ]; then
    echo "note: uncommitted changes are not included (the copy is taken from HEAD)" >&2
fi

mkdir -p "$out"
out=$(cd "$out" && pwd)
git -C "$root" archive --format=tar HEAD | tar -x -C "$out"
rm -rf "$out/papers"
python3 "$root/tools/export_public_corpus.py" --src "$root/papers" --out "$out/papers" $coll

echo "public tree written to $out ($(du -sh "$out" | cut -f1))"
