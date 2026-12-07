/*
 * gloo_fixport.c v5 —— LD_PRELOAD 拦截 bind(0)，仅把 world 组的 gloo 监听
 * 端口圈进固定段；其余组回到内核原生临时端口分配。
 *
 * 定位（边云防火墙最小化）：跨边云防火墙的 gloo 连接只存在于 world 组
 * （边↔云 full-mesh）。TP/MC2 只在云内同机互联，DCP/PCP/PP/DP 及边侧
 * TP/MC2 为单成员组（无连接）——它们的监听端口无论落在哪都不穿防火墙，
 * 因此保持 gloo 原生 bind(0)（内核 ip_local_port_range 临时分配）。
 *
 * v6 变化（检视修复，逐项落地中）：
 *   - sockaddr 长度防御上限：len 超过 sockaddr_storage 一律告警透传，
 *     修复 memcpy 无上限的栈溢出隐患（检视高风险 1）。
 *
 * v5 相对 v4 的变化：
 *   - GLOO_FIXPORT_BASE/SPAN 改为 bind() 时惰性读取（refresh_env）：这两个
 *     值由 vllm 核心的 init_distributed_environment（_lwd_world_args 全局
 *     rank 重映射之后、world 建组之前）从边云 topology yaml 的 dp 级
 *     gloo_fixport_base/span 字段解析并 export——shim 在进程构造期
 *     （LD_PRELOAD 加载时）被加载，彼时尚未设置，构造期读取会错过。
 *     手工在启动脚本 export 的值会被该解析值覆盖。
 *
 * v4 相对 v3 的变化：
 *   - 改写仅当 GLOO_FIXPORT_TAG 以 "world:" 开头（由 vllm-ascend 的
 *     patch_distributed.py 在 new_group 前设置，格式 "world:[0, 1, ...]"）。
 *     其余 tag / 无 tag 的 bind(0) 一律透传。
 *   - world 组的 bind 若因过滤条件不满足而未被改写（异常形态），打一条
 *     [gloofix][WORLD NOT PINNED] 告警再透传：透传=临时端口=会被防火墙挡，
 *     该日志是"shim 在跑但 patch 未生效"这一失配的排障线索。
 *
 * v2 修复（保留，作用于 world 改写路径）：
 *   - gloo 的 Listener 在 bind 前设置 SO_REUSEADDR。内核规则：本端有
 *     SO_REUSEADDR 时，对端同样带 REUSEADDR 且尚未 LISTEN 的 socket 不构成
 *     bind 冲突，冲突推迟到 listen() 才报 EADDRINUSE。因此在扫描期间临时
 *     清除 SO_REUSEADDR，使冲突在 bind() 立即可见；绑定后恢复。
 *   - 扫描起点按 pid 错峰（base + pid % span），并行 worker 起步端口不同。
 *
 * span 最小值（world 监听每进程恰 1 个）：
 *   边（1 worker）：稳态 1，含重启 TIME_WAIT 余量建议 SPAN=4
 *   云（4 worker）：稳态 4，含余量建议 SPAN=8
 *   防火墙：边↔云 双向 [BASE, BASE+SPAN)
 *
 * 编译：gcc -O2 -Wall -shared -fPIC -o libgloofixport.so gloo_fixport.c -ldl
 * 环境变量（BASE/SPAN 由 vllm-ascend 从边云 yaml 解析设置，bind 时惰性读）：
 *   GLOO_FIXPORT_BASE=40000     段起点（topology 默认 40000，同 IP 的 DP
 *                                按 id 排序依次 +span 错开）
 *   GLOO_FIXPORT_SPAN=8         段大小（topology 默认 = 该 DP 的 ranks 数）
 *   GLOO_FIXPORT_IF_IP=x.x.x.x  可选，只改写绑到该本机 IP 的 bind
 *   GLOO_FIXPORT_VERBOSE=1      可选，默认 1
 *   GLOO_FIXPORT_TAG            由 vllm-ascend 设置，无需手工配置
 *
 * 部署强约束：本文件必须与 vllm-ascend 的
 * vllm_ascend/patch/worker/patch_distributed.py（GLOO_FIXPORT_TAG 打标）
 * 同时生效。若 shim 在跑而 patch 未同步，world 会退回临时端口，症状是
 * 启动卡在 gloo connect 超时（无明确报错）。上线核对标准：每个 worker
 * 日志中恰 1 行 "tag=world ... bind OK"（云 4 行、边 1 行），缺行即失配。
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

static int  g_base    = -1;   /* 段起点，GLOO_FIXPORT_BASE；<=0 时整体旁路（bind 时惰性刷新） */
static int  g_span    = 8;    /* 段大小，GLOO_FIXPORT_SPAN；env 缺省 8（bind 时惰性刷新） */
static int  g_verbose = 1;    /* 日志开关（bind 时惰性刷新） */
static int  g_seq     = 0;    /* 进程内第 N 个被改写的 bind（world 应恰为 1） */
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

    /* v5：BASE/SPAN 由 vllm-ascend worker 在建组前 export（见 refresh_env），
     * 构造期不读取、只报加载。 */
    logf_("[gloofix] loaded pid=%d comm=%s mode=world-only env=lazy\n",
          (int)getpid(), g_comm);
}

static void refresh_env(void)
{
    /* v5：每次 bind 时读取。GLOO_FIXPORT_BASE/SPAN 由 vllm-ascend worker 从
     * 边云 topology yaml 解析后 export（进程构造期尚未设置）；bind 调用稀少，
     * 逐次读取的代价可忽略。 */
    const char *s;
    g_base = ((s = getenv("GLOO_FIXPORT_BASE")) != NULL) ? atoi(s) : -1;
    g_span = (((s = getenv("GLOO_FIXPORT_SPAN")) != NULL) && atoi(s) > 0)
                 ? atoi(s)
                 : 8;
    if ((s = getenv("GLOO_FIXPORT_VERBOSE")) != NULL) {
        g_verbose = atoi(s);
    }
    if (((s = getenv("GLOO_FIXPORT_IF_IP")) != NULL) && s[0] != '\0') {
        snprintf(g_ifip, sizeof(g_ifip), "%s", s);
    }
    if (g_base > 65535) {
        g_base = -1;
    }
    if (g_base > 0 && g_base + g_span - 1 > 65535) {
        g_span = 65536 - g_base;
    }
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

    refresh_env();
    if (g_base <= 0) {
        goto pass;
    }

    /* ---- v4 门卫：只收口 world 组 ----
     * tag 由 vllm-ascend 的 patch_distributed.py 在 new_group 前设置
     *（os.environ -> putenv，C 层 getenv 实时可见；建组同步，bind 发生在
     * new_group 内部，读到的即当前组）。 */
    const char *tag = getenv("GLOO_FIXPORT_TAG");
    if (tag == NULL || strncmp(tag, "world:", 6) != 0) {
        goto pass;   /* 其余组 / 非该路径的 bind：内核原生临时分配 */
    }

    /* ---- 以下均为 world 组的 bind；过滤不满足 = 异常形态，告警后透传 ---- */
    if (addr == NULL ||
        (addr->sa_family != AF_INET && addr->sa_family != AF_INET6)) {
        logf_("[gloofix][WORLD NOT PINNED] pid=%d unexpected family=%d, "
              "native bind\n",
              (int)getpid(), addr ? (int)addr->sa_family : -1);
        goto pass;
    }

    struct sockaddr_storage ss;
    size_t need = (addr->sa_family == AF_INET)
                      ? sizeof(struct sockaddr_in)
                      : sizeof(struct sockaddr_in6);
    if ((size_t)len < need) {
        logf_("[gloofix][WORLD NOT PINNED] pid=%d short sockaddr len=%u, "
              "native bind\n",
              (int)getpid(), (unsigned)len);
        goto pass;
    }
    /* 防御上限：len 超过 sockaddr_storage（128B）一律不碰——本 shim 拦的是
     * 全进程 bind，不能假设调用方守规矩；改写/截断都可能破坏未知语义 */
    if ((size_t)len > sizeof(ss)) {
        logf_("[gloofix][WORLD NOT PINNED] pid=%d oversized sockaddr len=%u "
              "(max %u), native bind\n",
              (int)getpid(), (unsigned)len, (unsigned)sizeof(ss));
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
            skip = 1;            /* loopback / 通配地址：不是 world 的监听 */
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

    if (skip) {
        logf_("[gloofix][WORLD NOT PINNED] pid=%d %s binds loopback/wildcard "
              "addr, native bind\n",
              (int)getpid(), tag);
        goto pass;
    }
    if (ntohs(*pp) != 0) {
        /* 显式端口：尊重调用方，不改写 */
        goto pass;
    }
    if (!is_stream_socket(fd)) {
        logf_("[gloofix][WORLD NOT PINNED] pid=%d non-TCP socket, native "
              "bind\n",
              (int)getpid());
        goto pass;
    }
    if (g_ifip[0] != '\0' && strcmp(ip, g_ifip) != 0) {
        logf_("[gloofix][WORLD NOT PINNED] pid=%d %s not on ifip %s, "
              "native bind\n",
              (int)getpid(), ip, g_ifip);
        goto pass;
    }

    /* ---- world 组监听：固定段改写（v2 机制） ---- */

    /* 扫描期间清 SO_REUSEADDR：冲突在 bind() 立即可见（见文件头） */
    int had_reuse = 0;
    socklen_t rl = sizeof(had_reuse);
    (void)getsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &had_reuse, &rl);
    if (had_reuse) {
        int zero = 0;
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &zero, sizeof(zero));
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
                  (int)getpid(), g_comm, ip, cand, errno, strerror(errno));
            break;
        }
        /* 端口被占（含 TIME_WAIT / 内核临时端口撞段），继续试下一个 */
    }

    if (had_reuse) {
        int one = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    }

    if (rc == 0) {
        logf_("[gloofix] pid=%d comm=%s seq=%d tag=%s bind OK fd=%d %s:%u\n",
              (int)getpid(), g_comm, ++g_seq, tag, fd, ip,
              (unsigned)used_port);
        return 0;
    }
    if (last_errno == EADDRINUSE) {
        logf_("[gloofix] pid=%d comm=%s band [%d,%d) exhausted for %s "
              "(tag=%s)\n",
              (int)getpid(), g_comm, g_base, g_base + g_span, ip, tag);
        errno = EADDRINUSE;
        return -1;
    }
    /* 非 EADDRINUSE 错误：恢复 REUSEADDR 后走原生行为 */
    goto pass;

pass:
    return real_bind(fd, addr, len);
}
