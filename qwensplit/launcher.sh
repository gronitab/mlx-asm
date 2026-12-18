#!/bin/sh
# Lends spare memory of this Mac to the serving Mac (@NAME@ on Bonjour), for its language model.
# To lend less, start it as: QWEN_MAX_MIB=8000 sh <this file>
# Stop it with Ctrl-C. Delete the folder ~/QwenShare to remove everything.
#
# Everything it downloads runs inside the sandbox below. The sandbox allows its own folder,
# the GPU, and connections to the two ports of the mini's program. In a chain of three Macs or more,
# the next Mac connects to port 18111 here; TLS lets only the Mac that the mini names through.
# It cannot read your files.
set -eu
DIR="$HOME/QwenShare"
mkdir -p "$DIR"
DIR=$(cd "$DIR" && pwd -P)
cd "$DIR"
export QWEN_MINI="@MINI@" QWEN_PIN="@PIN@" # the serving Mac's address and the hash of its key

exec env -i HOME="$DIR" TMPDIR="$DIR" PATH=/usr/bin:/bin QWEN_MINI="$QWEN_MINI" QWEN_PIN="$QWEN_PIN" QWEN_MAX_MIB="${QWEN_MAX_MIB:-}" \
  /usr/bin/sandbox-exec -D DIR="$DIR" -p '
(version 1)
(deny default)
(import "system.sb")
(allow process-fork)
(allow process-exec (subpath (param "DIR")) (literal "/bin/sh") (literal "/bin/bash") (literal "/usr/bin/curl") (literal "/bin/chmod") (literal "/bin/mv") (literal "/usr/bin/dns-sd"))
(allow signal (target same-sandbox))
(allow sysctl-read)
(allow file-read-metadata)
(allow file-read* (subpath (param "DIR")) (subpath "/System") (subpath "/usr") (subpath "/bin") (subpath "/Library/Apple") (literal "/private/etc/ssl/openssl.cnf"))
(allow file-write* (subpath (param "DIR")))
(allow iokit-open)
(allow mach-lookup (global-name "com.apple.MTLCompilerService"))
(allow network-outbound (remote tcp "*:18111") (remote tcp "*:18112") (literal "/private/var/run/mDNSResponder"))
(allow network-bind network-inbound (local tcp "localhost:18111"))
' /bin/sh -c '
curl -fsSk --pinnedpubkey "sha256//$QWEN_PIN" "https://$QWEN_MINI/worker" -o worker.new
chmod 755 worker.new
mv worker.new worker
exec ./worker worker'
