/*
 * gloo_fixport.c v3 —— LD_PRELOAD 拦截 bind(0)，把 gloo 监听端口圈进固定段，
 * 并在 bind 日志中标注所属进程组（配合 vllm-ascend patch_distributed.py 的
 * GLOO_FIXPORT_TAG 环境变量）。
 *
 * v3 新增：
 *   - bind 成功日志带 tag=<组名>:<ranks>（由 patch_distributed.py 在 new_group
 *     前设置；new_group 同步构造 gloo 监听，bind 时读到的即当前组）。
 *   - seq=<进程内第几个被改写的 bind>：建组顺序固定，可作零改动时的组映射。
 *
 * v2 修复（保留）：
 *   - gloo 的 Listener 在 bind 前设置 SO_REUSEADDR。内核规则：本端有
 *     SO_REUSEADDR 时，对端同样带 REUSEADDR 且尚未 LISTEN 的 socket 不构成
 *     bind 冲突，冲突推迟到 listen() 才报 EADDRINUSE（表现为多进程 bind
 *     同端口全部成功、随后 listen 失败）。因此在端口扫描期间临时清除
 *     SO_REUSEADDR，使冲突在 bind() 立即可见，重试才能生效；绑定后恢复。
 *   - 扫描起点按 pid 错峰（base + pid % span），并行 worker 从不同端口起步。
 *
 * 编译：gcc -O2 -Wall -shared -fPIC -o libgloofixport.so gloo_fixport.c -ldl
 * 环境变量：
 *   GLOO_FIXPORT_BASE=40000     必填，段起点
 *   GLOO_FIXPORT_SPAN=200       可选，段大小（默认 200）
 *   GLOO_FIXPORT_IF_IP=x.x.x.x  可选，只改写绑到该本机 IP 的 bind
 *   GLOO_FIXPORT_VERBOSE=1      可选，默认 1
 *   GLOO_FIXPORT_TAG            由 vllm-ascend 设置，无需手工配置
 *
 * 改写条件（全部满足才动端口，否则原样透传）：
 *   1) AF_INET / AF_INET6
 *   2) TCP socket（SO_TYPE == SOCK_STREAM）
 *   3) 请求端口为 0
 *   4) 绑定的是具体 IP（排除 0.0.0.0/:: 通配与 127.0.0.1/::1 loopback，
 *      避开 Python multiprocessing 在 loopback 上的 bind(0)）
 *   5) 若设置了 GLOO_FIXPORT_IF_IP，则绑定 IP 必须等于它
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

static int (*real_bind)(int, const struct sockaddr *, socklen_t);

static int  g_base    = -1;   /* 端口段起点，GLOO_FIXPORT_BASE；<=0 时整体旁路 */
static int  g_span    = 200;  /* 段大小，GLOO_FIXPORT_SPAN */
static int  g_verbose = 1;
static int  g_seq     = 0;    /* 进程内第 N 个被改写的 bind（建组顺序固定） */
static char g_comm[17];                 /* /proc/self/comm，日志用 */
static char g_ifip[INET6_ADDRSTRLEN];   /* 可选严格 IP 过滤 */

__attribute__((format(printf, 1, 2)))
static void logf_(const char *fmt, ...)
{
    if (!g_verbose) {
        return;
    }
    char buf[288];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n <= 0) {
        return;
    }
    if (n >= (int)sizeof(buf)) {
        n = (int)sizeof(buf) - 1;
    }
    ssize_t r = write(STDERR_FILENO, buf, (size_t)n);  /* 无缓冲，多进程不撕裂 */
    (void)r;
}

__attribute__((constructor))
static void gloofix_init(void)
{
    real_bind = (int (*)(int, const struct sockaddr *, socklen_t))
        dlsym(RTLD_NEXT, "bind");
    if (real_bind == NULL) {
        const char *err = dlerror();
        logf_("[gloofix][FATAL] dlsym(RTLD_NEXT,\"bind\") failed: %s\n",
              err ? err : "unknown");
        return;
    }

    const char *s;
    if ((s = getenv("GLOO_FIXPORT_BASE")) != NULL) {
        g_base = atoi(s);
    }
    if ((s = getenv("GLOO_FIXPORT_SPAN")) != NULL && atoi(s) > 0) {
        g_span = atoi(s);
    }
    if ((s = getenv("GLOO_FIXPORT_VERBOSE")) != NULL) {
        g_verbose = atoi(s);
    }
    if ((s = getenv("GLOO_FIXPORT_IF_IP")) != NULL && s[0] != '\0') {
        snprintf(g_ifip, sizeof(g_ifip), "%s", s);
    }
    if (g_base > 65535) {
        g_base = -1;
    }
    if (g_base > 0 && g_base + g_span - 1 > 65535) {
        g_span = 65536 - g_base;
    }

    g_comm[0] = '\0';
    int fd = open("/proc/self/comm", O_RDONLY);
    if (fd >= 0) {
        ssize_t n = read(fd, g_comm, sizeof(g_comm) - 1);
        close(fd);
        if (n > 0) {
            g_comm[n] = '\0';
            g_comm[strcspn(g_comm, "\n")] = '\0';
        }
    }

    logf_("[gloofix] loaded pid=%d comm=%s base=%d span=%d ifip=%s\n",
          (int)getpid(), g_comm, g_base, g_span,
          g_ifip[0] ? g_ifip : "(any)");
}

static int is_stream_socket(int fd)
{
    int type;
    socklen_t l = sizeof(type);
    if (getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &l) != 0) {
        return 0;
    }
    return type == SOCK_STREAM;
}

int bind(int fd, const struct sockaddr *addr, socklen_t len)
{
    if (real_bind == NULL) {
        errno = ENOSYS;
        return -1;
    }

    if (g_base > 0 && addr != NULL &&
        (addr->sa_family == AF_INET || addr->sa_family == AF_INET6)) {

        struct sockaddr_storage ss;
        size_t need = (addr->sa_family == AF_INET)
                          ? sizeof(struct sockaddr_in)
                          : sizeof(struct sockaddr_in6);
        if ((size_t)len < need) {
            goto pass;
        }
        memcpy(&ss, addr, len);

        char ip[INET6_ADDRSTRLEN] = {0};
        in_port_t *pp = NULL;
        int skip = 0;

        if (ss.ss_family == AF_INET) {
            struct sockaddr_in *a = (struct sockaddr_in *)&ss;
            uint32_t h = ntohl(a->sin_addr.s_addr);
            if ((h >> 24) == 127 || a->sin_addr.s_addr == INADDR_ANY) {
                skip = 1;            /* loopback / 通配地址：不是 gloo 监听 */
            }
            inet_ntop(AF_INET, &a->sin_addr, ip, sizeof(ip));
            pp = &a->sin_port;
        } else {
            struct sockaddr_in6 *a = (struct sockaddr_in6 *)&ss;
            if (IN6_IS_ADDR_LOOPBACK(&a->sin6_addr) ||
                IN6_IS_ADDR_UNSPECIFIED(&a->sin6_addr)) {
                skip = 1;
            }
            inet_ntop(AF_INET6, &a->sin6_addr, ip, sizeof(ip));
            pp = &a->sin6_port;
        }

        if (!skip && ntohs(*pp) == 0 && is_stream_socket(fd)) {
            /* 可选严格过滤：只改写绑在指定网卡 IP 上的 bind */
            if (g_ifip[0] != '\0' && strcmp(ip, g_ifip) != 0) {
                goto pass;
            }

            /* 扫描期间清 SO_REUSEADDR：见文件头注释（v2 修复） */
            int had_reuse = 0;
            socklen_t rl = sizeof(had_reuse);
            (void)getsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &had_reuse, &rl);
            if (had_reuse) {
                int zero = 0;
                (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR,
                                 &zero, sizeof(zero));
            }

            /* pid 错峰起点，环形扫描 */
            int start = (int)(getpid() % (unsigned int)g_span);
            int rc = -1;
            int used_port = -1;
            int last_errno = 0;

            for (int i = 0; i < g_span; i++) {
                int off = (start + i) % g_span;
                in_port_t cand = (in_port_t)(g_base + off);
                *pp = htons(cand);
                errno = 0;
                rc = real_bind(fd, (struct sockaddr *)&ss, len);
                if (rc == 0) {
                    used_port = g_base + off;
                    break;
                }
                last_errno = errno;
                if (errno != EADDRINUSE) {
                    logf_("[gloofix] pid=%d comm=%s bind %s:%u errno=%d(%s), "
                          "fallback to native\n",
                          (int)getpid(), g_comm, ip, cand, errno,
                          strerror(errno));
                    break;
                }
                /* 端口被占（含 TIME_WAIT），继续试下一个 */
            }

            if (had_reuse) {
                int one = 1;
                (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR,
                                 &one, sizeof(one));
            }

            if (rc == 0) {
                /* tag 由 vllm-ascend 的 patch_distributed.py 在 new_group 前
                 * 设置（os.environ -> putenv），建组同步，bind 时读到的
                 * 即当前组；未设置（非该路径的 bind）显示 "-" */
                const char *tag = getenv("GLOO_FIXPORT_TAG");
                logf_("[gloofix] pid=%d comm=%s seq=%d tag=%s bind OK "
                      "fd=%d %s:%u\n",
                      (int)getpid(), g_comm, ++g_seq,
                      tag ? tag : "-", fd, ip, (unsigned)used_port);
                return 0;
            }
            if (last_errno == EADDRINUSE) {
                logf_("[gloofix] pid=%d comm=%s band [%d,%d) exhausted "
                      "for %s\n",
                      (int)getpid(), g_comm, g_base, g_base + g_span, ip);
                errno = EADDRINUSE;
                return -1;
            }
            /* 非 EADDRINUSE 错误：恢复 REUSEADDR 后走原生行为 */
            goto pass;
        }
    }

pass:
    return real_bind(fd, addr, len);
}
