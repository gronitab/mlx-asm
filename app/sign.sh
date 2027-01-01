#!/bin/bash
# Signs QwenSplit.app with the Developer ID, has Apple notarise it, and makes a zip for other Macs.
# It runs in a pod: app/sign.sh <QwenSplit.zip of make mac-app-zip> <signed zip>. See docs/app.md.
# The signed app is not for publication: the release gate in docs/app.md.
set -euo pipefail
umask 077
IN=$(realpath "${1:?give the zip of make mac-app-zip}") OUT=$(realpath -m "${2:?give the signed zip to write}")
ROOT=$(cd "$(dirname "$0")/.." && pwd)
die() { echo "sign.sh: $*" >&2; exit 1; }

WORK=$(mktemp -d "${SIGN_TMP:-/build}/sign.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
python3 -I -m zipfile -e "$IN" "$WORK"
APP=$WORK/QwenSplit.app
R=Contents/Resources
PROGRAMS=(Contents/MacOS/QwenSplit $R/qwensplit $R/mlx-asm/build/mlx-asm $R/dist/qwensplit $R/dist/mlx-asm)
for p in "${PROGRAMS[@]}"; do
  [ -f "$APP/$p" ] || die "the app has no $p"
  chmod 755 "$APP/$p" # zipfile drops the modes
done

commit=$(python3 -I -c 'import plistlib,sys; print(plistlib.load(open(sys.argv[1],"rb")).get("QwenSplitCommit"))' "$APP/Contents/Info.plist")
[ "$commit" = "$(git -C "$ROOT" rev-parse HEAD)" ] || die "the app is of $commit and not of HEAD"

rail() { grit-tools rail get desktop "$1"; }
rail DEVELOPER_ID_CERT_P12_B64 | base64 -d > "$WORK/id.p12"
rail DEVELOPER_ID_CERT_P12_PASSWORD > "$WORK/id.pw"
rail ASC_API_KEY_P8 > "$WORK/asc.p8"
rcodesign encode-app-store-connect-api-key --output-path "$WORK/asc.json" \
  "$(rail ASC_ISSUER_ID)" "$(rail ASC_API_KEY_ID)" "$WORK/asc.p8" >/dev/null

rcodesign sign --for-notarization --p12-file "$WORK/id.p12" --p12-password-file "$WORK/id.pw" "$APP"
for p in "${PROGRAMS[@]}"; do
  info=$(rcodesign print-signature-info "$APP/$p")
  grep -q 'flags:.*RUNTIME' <<<"$info" || die "$p has no hardened runtime"
  grep -q 'Developer ID Application' <<<"$info" || die "$p has no Developer ID signature"
done
echo "signed: ${#PROGRAMS[@]} programs, hardened runtime, Developer ID"

rcodesign notary-submit --api-key-file "$WORK/asc.json" --staple "$APP"
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
(cd "$WORK" && zip -qry "$OUT" QwenSplit.app)
ls -l "$OUT"
