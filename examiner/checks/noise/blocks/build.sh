#!/bin/sh
# Makes third_party/hevc-blocks/blocks beside the examiner, which tells checks/noise/check.py what the codec did to every block: FFmpeg's own HEVC
# decoder (LGPL 2.1+, github.com/FFmpeg/FFmpeg, tag n8.0.1) with hevc.patch, which hands out what it keeps or drops anyway: the quantisers, and luma before the loop filters.
# Without it checks/noise/check.py takes films as they are decoded. Needs git, make and a C compiler.
set -e
here=$(cd "$(dirname "$0")" && pwd)
home=${1:-$here/../../../../third_party/hevc-blocks}
mkdir -p "$home/build"
home=$(cd "$home" && pwd)
[ -d "$home/ffmpeg" ] || git clone -q --depth 1 --branch n8.0.1 https://github.com/FFmpeg/FFmpeg "$home/ffmpeg"
git -C "$home/ffmpeg" checkout -q .
git -C "$home/ffmpeg" apply "$here/hevc.patch"
cd "$home/build"
../ffmpeg/configure --disable-everything --disable-programs --disable-doc --disable-network --disable-autodetect --disable-avdevice --disable-avfilter \
    --disable-swscale --disable-swresample --enable-decoder=hevc --enable-parser=hevc --enable-demuxer=mov --enable-protocol=file --disable-debug > configure.log
make -j2 > make.log 2>&1
cc -O2 -I. -I../ffmpeg "$here/blocks.c" libavformat/libavformat.a libavcodec/libavcodec.a libavutil/libavutil.a -lm -lpthread -o ../blocks
echo "$home/blocks"
