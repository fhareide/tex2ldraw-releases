#!/bin/bash
# Sign the macOS app with tex2ldraw's own certificate:  packaging/sign_macos.sh dist/tex2ldraw.app
#
# The certificate is self-signed and the same for every version (secrets MACOS_SIGN_P12, the .p12
# in base64, and MACOS_SIGN_PASSWORD). The Keychain trusts an app by its signature: with
# PyInstaller's ad-hoc signature every build was a stranger, so after an update macOS asked for the
# login password before tex2ldraw could read its Rebrickable key again. Signed with one certificate,
# "Always Allow" holds for later versions too. Gatekeeper still sees an unidentified developer.
# Without the secrets (a fork) the app keeps its ad-hoc signature.
set -euo pipefail
app="$1"
if [ -z "${MACOS_SIGN_P12:-}" ]; then
  echo "::warning::No MACOS_SIGN_P12 secret: the app keeps its ad-hoc signature"
  exit 0
fi
name="tex2ldraw code signing"
tmp="${RUNNER_TEMP:-$(mktemp -d)}"
kc="$tmp/sign.keychain-db"
kcpass=$(openssl rand -hex 16)
printf '%s' "$MACOS_SIGN_P12" | base64 --decode > "$tmp/sign.p12"
echo "certificate file: $(wc -c < "$tmp/sign.p12") bytes, sha256 $(shasum -a 256 "$tmp/sign.p12" | cut -c1-12)…; password: ${#MACOS_SIGN_PASSWORD} characters"
if openssl pkcs12 -in "$tmp/sign.p12" -passin env:MACOS_SIGN_PASSWORD -nokeys -noout > /dev/null 2>&1; then
  echo "openssl opens it with the password"
else
  echo "::warning::openssl does not open the certificate file with MACOS_SIGN_PASSWORD"
fi
security create-keychain -p "$kcpass" "$kc"
security set-keychain-settings -lut 3600 "$kc"
security unlock-keychain -p "$kcpass" "$kc"
security import "$tmp/sign.p12" -k "$kc" -P "$MACOS_SIGN_PASSWORD" -T /usr/bin/codesign
rm -f "$tmp/sign.p12"
security set-key-partition-list -S apple-tool:,apple: -s -k "$kcpass" "$kc" > /dev/null
security list-keychains -d user -s "$kc" $(security list-keychains -d user | tr -d '"')
id=$(security find-certificate -c "$name" -Z "$kc" | awk '/SHA-1 hash:/ {print $3; exit}')
[ -n "$id" ] || { echo "::error::The certificate is not in the signing keychain"; exit 1; }

sign() { codesign --force --deep --timestamp=none --keychain "$kc" --sign "$id" "$app"; }
if ! sign; then  # a self-signed certificate codesign will not use until it is trusted for signing
  security find-certificate -c "$name" -p "$kc" > "$tmp/sign.cer"
  sudo security add-trusted-cert -d -r trustRoot -p codeSign -k /Library/Keychains/System.keychain "$tmp/sign.cer"
  sign
fi
codesign --verify --deep --strict --verbose=2 "$app"
codesign --display --requirements - "$app"  # the requirement the Keychain remembers: the same every version
