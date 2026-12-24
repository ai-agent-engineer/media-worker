#!/usr/bin/env bash
# See action.yml. DEBS = where the packages are kept; prints one line that says which way ffmpeg came.
set -u
DEBS="${DEBS:-$HOME/ffmpeg-debs}"
works() { ffmpeg -hide_banner -version >/dev/null 2>&1 && ffprobe -hide_banner -version >/dev/null 2>&1; }

if works; then echo "ffmpeg preinstalled"; exit 0; fi
if ls "$DEBS"/*.deb >/dev/null 2>&1; then
  sudo timeout 90 dpkg -i "$DEBS"/*.deb >/dev/null 2>&1
  if works; then echo "ffmpeg from the cache"; exit 0; fi
  echo "the cached packages did not install: apt"
fi

# apt can hang on a slow mirror (2026-11-19): every call has its own limit, one whole try is at most 3.5 min
o="-o Acquire::Retries=3 -o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20"
get() { sudo DEBIAN_FRONTEND=noninteractive timeout "$1" apt-get $o "${@:2}" </dev/null >/dev/null 2>&1; }
install() { get "$1" install -y -qq --no-install-recommends -o APT::Keep-Downloaded-Packages=true ffmpeg; }
sudo rm -f /var/cache/apt/archives/*.deb
for k in 1 2; do
  install 60 || { get 60 update -qq; install 90; }
  works && break
  echo "apt try $k failed"; sleep "${PAUSE:-5}"
done
works || { echo "::error::ffmpeg could not be installed"; exit 1; }
rm -rf "$DEBS"; mkdir -p "$DEBS"
cp "${ARCHIVES:-/var/cache/apt/archives}"/*.deb "$DEBS"/ 2>/dev/null && echo "fresh=yes" >>"${GITHUB_OUTPUT:-/dev/null}"
echo "ffmpeg installed by apt"
