// CPU 側。署名なしの実行を頼んでから、自作のプログラムを開いて呼ぶ
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "q4npu.h"
static HMODULE drv;
template <class F> static F sym(const char * n, F) { return (F) (void *) GetProcAddress(drv, n); }
extern "C" {
int remote_handle64_open(const char * n, remote_handle64 * h) { return sym("remote_handle64_open", remote_handle64_open)(n, h); }
int remote_handle64_invoke(remote_handle64 h, uint32_t s, remote_arg * a) { return sym("remote_handle64_invoke", remote_handle64_invoke)(h, s, a); }
int remote_handle64_close(remote_handle64 h) { return sym("remote_handle64_close", remote_handle64_close)(h); }
int remote_session_control(uint32_t r, void * d, uint32_t n) { return sym("remote_session_control", remote_session_control)(r, d, n); }
}
int main(int argc, char ** argv) {
    setvbuf(stdout, 0, _IONBF, 0);
    SetEnvironmentVariableA("ADSP_LIBRARY_PATH", argv[2]);
    _putenv_s("ADSP_LIBRARY_PATH", argv[2]);
    drv = LoadLibraryA(argv[1]);
    if (!drv) return printf("no driver\n"), 1;
    if (atoi(argv[3])) {
        remote_rpc_control_unsigned_module u{ 3, 1 };
        printf("unsigned request: 0x%x\n", remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof u));
    }
    remote_handle64 h = 0;
    int r = remote_handle64_open(argv[4], &h);
    printf("open: 0x%x\n", r);
    if (r) return 2;
    if (argc > 5) {
        remote_handle64_close(h);
        return 0;
    }
    static int8_t a[4096], b[4096];
    int want = 0;
    srand(1);
    for (int i = 0; i < 4096; i++) a[i] = rand(), b[i] = rand(), want += a[i] * b[i];
    int32 sum = 0, arch = 0;
    uint64 cyc = 0;
    r = q4npu_dot(h, (unsigned char *) a, 4096, (unsigned char *) b, 4096, &sum, &arch, &cyc);
    printf("call: 0x%x, arch v%d, want %d, got %d, %llu cycles, %s\n", r, (int) arch, want, (int) sum, cyc, r == 0 && sum == want ? "ok" : "FAIL");
    q4npu_close(h);
}
