/* What the codec did to an HEVC film, for checks/noise/check.py. To stdout: int32 blocks across, blocks down, pixels a block, width,
   height, and 1 where luma takes the full range; then for each picture, in the order shown and as stored (not turned),
   one byte a block, its quantiser, and one signed byte a pixel, what the loop filters took away from its luma.
   Eight bits a sample only. Needs the FFmpeg that build.sh patches. */
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/video_enc_params.h>
#include <stdio.h>
#include <string.h>

static int tell(const AVFrame *f, int stride)
{
    static int32_t first[6];
    static int8_t row[16384];
    const AVFrameSideData *d = av_frame_get_side_data(f, AV_FRAME_DATA_VIDEO_ENC_PARAMS);
    AVVideoEncParams *p = d ? (AVVideoEncParams *)d->data : NULL;
    int32_t h[6] = {0, 0, 0, f->width, f->height, f->color_range == AVCOL_RANGE_JPEG || f->format == AV_PIX_FMT_YUVJ420P};
    if (!p || !p->nb_blocks || !(h[2] = av_video_enc_params_block(p, 0)->w) || f->crop_left || f->crop_top)
        return 1;
    if (f->format != AV_PIX_FMT_YUV420P && f->format != AV_PIX_FMT_YUVJ420P)
        return 1;
    if (!f->opaque_ref || f->opaque_ref->size < (size_t)stride * f->height || f->width > (int)sizeof row)
        return 1;
    h[0] = (f->width + h[2] - 1) / h[2];
    h[1] = (f->height + h[2] - 1) / h[2];
    if (!first[2]) {
        memcpy(first, h, sizeof h);
        fwrite(h, sizeof *h, 6, stdout);
    }
    if (memcmp(first, h, sizeof h))
        return 1;
    for (unsigned i = 0; i < p->nb_blocks; i++) {
        AVVideoBlockParams *b = av_video_enc_params_block(p, i);
        if (b->src_x < f->width && b->src_y < f->height)
            putchar(p->qp + b->delta_qp);
    }
    for (int y = 0; y < f->height; y++) {
        const uint8_t *before = f->opaque_ref->data + (size_t)y * stride, *after = f->data[0] + y * f->linesize[0];
        for (int x = 0; x < f->width; x++)
            row[x] = av_clip_int8(before[x] - after[x]);
        fwrite(row, 1, f->width, stdout);
    }
    return ferror(stdout);
}

int main(int argc, char **argv)
{
    AVFormatContext *in = NULL;
    AVPacket *p = av_packet_alloc();
    AVFrame *f = av_frame_alloc();
    AVDictionary *want = NULL;
    const AVCodec *codec = NULL;
    AVCodecContext *c;
    int film, end = 0, r;
    av_log_set_level(AV_LOG_ERROR);
    if (argc != 2 || avformat_open_input(&in, argv[1], NULL, NULL) < 0 || (film = av_find_best_stream(in, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0)) < 0)
        return 2;
    c = avcodec_alloc_context3(codec);
    av_dict_set(&want, "export_side_data", "venc_params", 0);
    av_dict_set(&want, "threads", "2", 0);
    av_dict_set(&want, "thread_type", "slice", 0);  // or a picture could be told before its blocks are
    if (avcodec_parameters_to_context(c, in->streams[film]->codecpar) < 0 || avcodec_open2(c, codec, &want) < 0)
        return 3;
    while (!end) {
        end = av_read_frame(in, p) < 0;
        if (!end && p->stream_index != film) {
            av_packet_unref(p);
            continue;
        }
        if (avcodec_send_packet(c, end ? NULL : p) < 0)
            return 4;
        av_packet_unref(p);
        while ((r = avcodec_receive_frame(c, f)) >= 0)
            if (tell(f, c->coded_width))
                return 5;
        if (r != AVERROR(EAGAIN) && r != AVERROR_EOF)
            return 6;
    }
    return fflush(stdout) != 0;
}
