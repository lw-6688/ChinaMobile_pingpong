// Record V4L2 and UVC timing without reading or saving any image pixels.
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <linux/uvcvideo.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

struct stream {
    int fd;
    enum v4l2_buf_type type;
    void *ptr[32];
    size_t lengths[32];
    unsigned count;
};

static void check(int status, const char *name) {
    if (status < 0) { perror(name); exit(1); }
}

static void call(int fd, unsigned long op, void *arg) {
    int res;
    do res = ioctl(fd, op, arg); while (res < 0 && errno == EINTR);
    check(res, "ioctl");
}

static void start(struct stream *s, const char *path, int meta, unsigned depth, int height) {
    s->fd = open(path, O_RDWR | O_NONBLOCK);
    check(s->fd, path);
    s->type = meta ? V4L2_BUF_TYPE_META_CAPTURE : V4L2_BUF_TYPE_VIDEO_CAPTURE;
    struct v4l2_format fmt = {.type = s->type};
    if (meta) fmt.fmt.meta.dataformat = V4L2_META_FMT_D4XX;
    else {
        fmt.fmt.pix.width = height == 720 ? 1280 : 1920;
        fmt.fmt.pix.height = height;
        fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    }
    call(s->fd, VIDIOC_S_FMT, &fmt);
    if (!meta) {
        if (fmt.fmt.pix.height != (unsigned)height || fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV)
            exit(2);
        struct v4l2_streamparm params = {.type = s->type};
        params.parm.capture.timeperframe = (struct v4l2_fract){1, 30};
        call(s->fd, VIDIOC_S_PARM, &params);
        if (params.parm.capture.timeperframe.denominator != 30 * params.parm.capture.timeperframe.numerator)
            exit(2);
    }
    struct v4l2_requestbuffers req = {.count = depth, .type = s->type, .memory = V4L2_MEMORY_MMAP};
    call(s->fd, VIDIOC_REQBUFS, &req);
    if (!req.count || req.count > 32) exit(2);
    s->count = req.count;
    for (unsigned i = 0; i < req.count; i++) {
        struct v4l2_buffer b = {.index = i, .type = s->type, .memory = V4L2_MEMORY_MMAP};
        call(s->fd, VIDIOC_QUERYBUF, &b);
        s->lengths[i] = b.length;
        s->ptr[i] = mmap(NULL, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, s->fd, b.m.offset);
        if (s->ptr[i] == MAP_FAILED) { perror("mmap"); exit(1); }
        call(s->fd, VIDIOC_QBUF, &b);
    }
    call(s->fd, VIDIOC_STREAMON, &s->type);
}

static void stop(struct stream *s) {
    call(s->fd, VIDIOC_STREAMOFF, &s->type);
    for (unsigned i = 0; i < s->count; i++) munmap(s->ptr[i], s->lengths[i]);
    close(s->fd);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: camera_probe frames buffers height\n"); return 2; }
    int frames = atoi(argv[1]), n = atoi(argv[2]), height = atoi(argv[3]);
    if (frames <= 0 || n < 2 || n > 32 || (height != 720 && height != 1080)) return 2;
    struct stream s[2] = {0};
    start(&s[1], "/dev/video5", 1, n, height);
    start(&s[0], "/dev/video4", 0, n, height);
    struct pollfd p[2] = {{s[0].fd, POLLIN, 0}, {s[1].fd, POLLIN, 0}};
    puts("kind,sequence,v4l2_us,host_us,error,bytes,device_pts,meta_ns,header");
    for (int count = 0; count < frames;) {
        int ready = poll(p, 2, 3000);
        check(ready, "poll");
        if (!ready) { fprintf(stderr, "capture timeout\n"); return 1; }
        for (int i = 1; i >= 0; i--) {
            if (p[i].revents & (POLLERR | POLLHUP | POLLNVAL)) return 1;
            if (!(p[i].revents & POLLIN)) continue;
            struct v4l2_buffer b = {.type = s[i].type, .memory = V4L2_MEMORY_MMAP};
            call(s[i].fd, VIDIOC_DQBUF, &b);
            struct timespec t;
            clock_gettime(CLOCK_MONOTONIC, &t);
            printf("%s,%u,%lld,%lld,%d,%u,", i ? "meta" : "video", b.sequence,
                   b.timestamp.tv_sec * 1000000LL + b.timestamp.tv_usec,
                   t.tv_sec * 1000000LL + t.tv_nsec / 1000, !!(b.flags & V4L2_BUF_FLAG_ERROR), b.bytesused);
            if (!i) count++;
            if (i && b.bytesused >= sizeof(struct uvc_meta_buf) + 4) {
                struct uvc_meta_buf *m = s[i].ptr[b.index];
                uint32_t pts = 0;
                if (m->length >= 6 && (m->flags & 4)) memcpy(&pts, m->buf, sizeof(pts));
                printf("%u,%llu,", pts, (unsigned long long)m->ns);
                if (10u + m->length <= b.bytesused)
                    for (int j = 0; j < m->length; j++) printf("%02x", ((uint8_t *)m)[10+j]);
            } else printf(",,");
            putchar('\n');
            call(s[i].fd, VIDIOC_QBUF, &b);
        }
    }
    stop(&s[0]);
    stop(&s[1]);
    return 0;
}
