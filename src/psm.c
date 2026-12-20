// psm.c — driver for the SMT port-contention timing channel.
// The sender and receiver are two separate processes (fork, no exec, no shared
// writable mapping). They share only a TSC start value T0 decided before fork.
// Sender: reads its own bit file (private buffer), one 64-bit load per 64 slots,
//         then calls a register-only hot loop from hot.S for each slot.
// Receiver: calls recv_slot() (register-only) and stores one 64-bit result per
//           slot into its own private buffer; written to disk after the run.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <mach/thread_policy.h>

extern void send_p5(uint64_t end);
extern void send_p1(uint64_t end);
extern void send_idle(uint64_t end);
extern uint64_t recv_slot(uint64_t start, uint64_t end);
extern unsigned __int128 recv_slot_diff(uint64_t start, uint64_t end);
extern uint32_t apic_id(void);

static inline uint64_t tsc(void) {
  uint32_t lo, hi;
  __asm__ volatile("lfence\n\trdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | lo;
}

static void set_tag(int tag) {
  if (tag <= 0) return;
  thread_affinity_policy_data_t p = {tag};
  kern_return_t kr = thread_policy_set(mach_thread_self(), THREAD_AFFINITY_POLICY,
                                       (thread_policy_t)&p, THREAD_AFFINITY_POLICY_COUNT);
  if (kr != KERN_SUCCESS) fprintf(stderr, "affinity tag failed: %d\n", kr);
}

static void usage(void) {
  fprintf(stderr,
          "psm bits.bin outprefix nslot slot guard fslots mode tag [stop_at] [delay_ms]\n"
          " mode: port (1=p5,0=p1) | p1only (1=p1,0=p1) | idle (no sender work) |\n"
          "       busyidle (1=p5,0=pause)\n");
  exit(2);
}

int main(int argc, char **argv) {
  if (argc < 9) usage();
  const char *bits_path = argv[1], *outp = argv[2];
  uint64_t N = strtoull(argv[3], 0, 10), S = strtoull(argv[4], 0, 10),
           G = strtoull(argv[5], 0, 10), F = strtoull(argv[6], 0, 10);
  const char *mode = argv[7];
  int tag = atoi(argv[8]);
  uint64_t stop_at = argc > 9 ? strtoull(argv[9], 0, 10) : N;
  uint64_t delay_ms = argc > 10 ? strtoull(argv[10], 0, 10) : 300;
  int nice_v = getenv("PSM_NICE") ? atoi(getenv("PSM_NICE")) : 10;

  uint64_t hz = 0; size_t sz = sizeof hz;
  if (sysctlbyname("machdep.tsc.frequency", &hz, &sz, 0, 0) != 0 || !hz) hz = 2300000000ULL;
  set_tag(tag);  // create the affinity namespace before fork so both children share it
  uint64_t T0 = tsc() + hz / 1000 * delay_ms;
  char path[1024];

  pid_t ps = fork();
  if (ps == 0) {  // ---------------- sender process ----------------
    setpriority(PRIO_PROCESS, 0, nice_v);
    FILE *f = fopen(bits_path, "rb");
    if (!f) { perror("bits"); _exit(1); }
    uint64_t nw = (N + 63) / 64;
    uint64_t *bits = malloc(nw * 8);
    if (fread(bits, 8, nw, f) != nw) { fprintf(stderr, "short bits\n"); _exit(1); }
    fclose(f);
    uint8_t *slog = malloc(N);   // per-slot apic id of sender (slot start)
    uint8_t *slog2 = malloc(N);  // per-slot apic id of sender (slot end)
    uint64_t skipped = 0;
    void (*f1)(uint64_t) = send_p5, (*f0)(uint64_t) = send_p1;
    if (!strcmp(mode, "p1only")) f1 = send_p1;
    else if (!strcmp(mode, "idle")) f1 = f0 = send_idle;
    else if (!strcmp(mode, "busyidle")) f0 = send_idle;
    set_tag(tag);
    uint64_t w = 0;
    for (uint64_t k = 0; k < N; k++) {
      if ((k & 63) == 0) w = bits[k >> 6];
      uint64_t end = T0 + (k + 1) * S;
      slog[k] = (uint8_t)apic_id();
      if (k >= stop_at) send_idle(end);
      else if (tsc() >= end) skipped++;
      else if (w & 1) f1(end);
      else f0(end);
      slog2[k] = (uint8_t)apic_id();  // end-of-slot apic (outside timed region)
      w >>= 1;
    }
    snprintf(path, sizeof path, "%s.sap", outp);
    f = fopen(path, "wb"); fwrite(slog, 1, N, f); fclose(f);
    snprintf(path, sizeof path, "%s.sap2", outp);
    f = fopen(path, "wb"); fwrite(slog2, 1, N, f); fclose(f);
    fprintf(stderr, "sender done, skipped %llu\n", (unsigned long long)skipped);
    _exit(0);
  }
  pid_t pr = fork();
  if (pr == 0) {  // ---------------- receiver process ----------------
    setpriority(PRIO_PROCESS, 0, nice_v);
    // compact storage: per-slot mean delay x4 as uint16 (0 = no sample) for probe and ref
    // PSM_RECV=single -> proven single-channel recv_slot (.rx, sg.py/ana.py format);
    // default -> differential recv_slot_diff (.p16/.r16).
    int single = getenv("PSM_RECV") && !strcmp(getenv("PSM_RECV"), "single");
    uint16_t *out = calloc(N, 2);     // probe channel (Port 5)
    uint16_t *ref = calloc(N, 2);     // reference channel (Port 0/6)
    uint8_t *rlog = malloc(N);        // per-slot apic id of receiver (slot start)
    uint8_t *rlog2 = malloc(N);       // per-slot apic id of receiver (slot end)
    uint64_t late = 0;
    set_tag(tag);
    for (uint64_t k = 0; k < N; k++) {
      uint64_t st = T0 + k * S + G, en = T0 + (k + 1) * S - G;
      rlog[k] = (uint8_t)apic_id();
      if (tsc() >= st + (en - st) / 2) { late++; rlog2[k] = (uint8_t)apic_id(); continue; }
      if (single) {
        uint64_t v = recv_slot(st, en);
        uint64_t n2 = (v >> 16) & 0xffff;
        if (n2) { uint64_t q = ((v >> 32) * 4) / n2; out[k] = q > 65535 ? 65535 : (q ? q : 1); }
      } else {
        unsigned __int128 v = recv_slot_diff(st, en);
        uint64_t p = (uint64_t)v, r = (uint64_t)(v >> 64);
        uint64_t np = (p >> 16) & 0xffff, nr = (r >> 16) & 0xffff;
        if (np) { uint64_t q = ((p >> 32) * 4) / np; out[k] = q > 65535 ? 65535 : (q ? q : 1); }
        if (nr) { uint64_t q = ((r >> 32) * 4) / nr; ref[k] = q > 65535 ? 65535 : (q ? q : 1); }
      }
      rlog2[k] = (uint8_t)apic_id();  // end-of-slot apic (outside timed region)
    }
    // single mode: compact probe channel only (.p16); diff mode: probe + ref.
    FILE *f;
    snprintf(path, sizeof path, "%s.p16", outp);
    f = fopen(path, "wb"); fwrite(out, 2, N, f); fclose(f);
    if (!single) {
      snprintf(path, sizeof path, "%s.r16", outp);
      f = fopen(path, "wb"); fwrite(ref, 2, N, f); fclose(f);
    }
    snprintf(path, sizeof path, "%s.rap", outp);
    f = fopen(path, "wb"); fwrite(rlog, 1, N, f); fclose(f);
    snprintf(path, sizeof path, "%s.rap2", outp);
    f = fopen(path, "wb"); fwrite(rlog2, 1, N, f); fclose(f);
    fprintf(stderr, "receiver done, late %llu\n", (unsigned long long)late);
    _exit(0);
  }
  int st1, st2;
  waitpid(ps, &st1, 0);
  waitpid(pr, &st2, 0);
  printf("tsc_hz %llu T0 %llu N %llu S %llu G %llu F %llu mode %s tag %d\n",
         (unsigned long long)hz, (unsigned long long)T0, (unsigned long long)N,
         (unsigned long long)S, (unsigned long long)G, (unsigned long long)F, mode, tag);
  return (WEXITSTATUS(st1) | WEXITSTATUS(st2));
}
