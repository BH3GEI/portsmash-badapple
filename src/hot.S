/* hot.S — register-only hot loops for the port-contention channel.
 * x86-64 SysV ABI, Mach-O (leading underscore). No instruction in this file
 * has a memory operand; there is no push/pop/call inside any loop.
 *
 *   send_p5(end)   : issue VPERMD ymm (port 5 only on Ice Lake) until TSC >= end
 *   send_p1(end)   : issue IMUL r64,r64 (port 1 only) until TSC >= end
 *   send_idle(end) : PAUSE until TSC >= end
 *   recv_slot(start,end) -> rax = (sum<<32)|(n<<16)|min
 *       waits until TSC >= start, then times back-to-back blocks of
 *       RK VPERMD ymm (port 5) with LFENCE;RDTSC until TSC >= end.
 *   apic_id() -> x2APIC id of the executing logical CPU (CPUID leaf 0xB)
 */
        .intel_syntax noprefix
        .text

#define RDTSC64  rdtsc ; shl rdx, 32 ; or rax, rdx

/* ---------------- sender: port 5 ---------------- */
        .globl _send_p5
        .p2align 6
_send_p5:
        vpcmpeqd ymm8, ymm8, ymm8          /* permutation index (all ones) */
        vpxor    ymm0, ymm0, ymm0
        vpxor    ymm1, ymm1, ymm1
        vpxor    ymm2, ymm2, ymm2
        vpxor    ymm3, ymm3, ymm3
        vpxor    ymm4, ymm4, ymm4
        vpxor    ymm5, ymm5, ymm5
        vpxor    ymm6, ymm6, ymm6
        vpxor    ymm7, ymm7, ymm7
        .p2align 5
1:
        .rept 16
        vpermd   ymm0, ymm8, ymm0
        vpermd   ymm1, ymm8, ymm1
        vpermd   ymm2, ymm8, ymm2
        vpermd   ymm3, ymm8, ymm3
        vpermd   ymm4, ymm8, ymm4
        vpermd   ymm5, ymm8, ymm5
        vpermd   ymm6, ymm8, ymm6
        vpermd   ymm7, ymm8, ymm7
        .endr
        RDTSC64
        cmp      rax, rdi
        jb       1b
        vzeroupper
        ret

/* ---------------- sender: port 1 (non-target port, same issue rate) ---------------- */
        .globl _send_p1
        .p2align 6
_send_p1:
        mov      rcx, 3
        mov      rsi, 5
        mov      r8, 7
        mov      r9, 9
        mov      r10, 11
        mov      r11, 13
        .p2align 5
1:
        .rept 21
        imul     rcx, rcx
        imul     rsi, rsi
        imul     r8, r8
        imul     r9, r9
        imul     r10, r10
        imul     r11, r11
        .endr
        imul     rcx, rcx
        imul     rsi, rsi
        RDTSC64
        cmp      rax, rdi
        jb       1b
        ret

/* ---------------- sender: idle ---------------- */
        .globl _send_idle
        .p2align 6
_send_idle:
        .p2align 5
1:
        pause
        RDTSC64
        cmp      rax, rdi
        jb       1b
        ret

/* ---------------- receiver ---------------- */
#ifndef RK
#define RK 8          /* blocks of 8 VPERMD; RK repetitions per timed block */
#endif
        .globl _recv_slot
        .p2align 6
_recv_slot:
        vpcmpeqd ymm8, ymm8, ymm8
        vpxor    ymm0, ymm0, ymm0
        vpxor    ymm1, ymm1, ymm1
        vpxor    ymm2, ymm2, ymm2
        vpxor    ymm3, ymm3, ymm3
        vpxor    ymm4, ymm4, ymm4
        vpxor    ymm5, ymm5, ymm5
        vpxor    ymm6, ymm6, ymm6
        vpxor    ymm7, ymm7, ymm7
        .p2align 5
2:                                       /* wait for slot start */
        lfence
        RDTSC64
        cmp      rax, rdi
        jb       2b
        mov      r8, rax                 /* t_prev */
        xor      r9, r9                  /* sum */
        xor      r10, r10                /* n */
        mov      r11, 0xffff             /* min */
        .p2align 5
3:
        .rept RK
        vpermd   ymm0, ymm8, ymm0
        vpermd   ymm1, ymm8, ymm1
        vpermd   ymm2, ymm8, ymm2
        vpermd   ymm3, ymm8, ymm3
        vpermd   ymm4, ymm8, ymm4
        vpermd   ymm5, ymm8, ymm5
        vpermd   ymm6, ymm8, ymm6
        vpermd   ymm7, ymm8, ymm7
        .endr
        lfence
        RDTSC64
        mov      rcx, rax
        sub      rcx, r8
        mov      r8, rax
        add      r9, rcx
        inc      r10
        cmp      rcx, r11
        cmovb    r11, rcx
        cmp      rax, rsi
        jb       3b
        /* pack result */
        mov      rcx, 0xffffffff
        cmp      r9, rcx
        cmova    r9, rcx
        mov      rcx, 0xffff
        cmp      r10, rcx
        cmova    r10, rcx
        mov      rax, r9
        shl      rax, 32
        shl      r10, 16
        or       rax, r10
        or       rax, r11
        vzeroupper
        ret

/* ---------------- differential receiver ----------------
 * Each timed unit measures two back-to-back blocks:
 *   probe : RK*8 VPERMD ymm  (Port 5 only; sensitive to sender contention)
 *   ref   : RK*8 SHLX r64    (Port 0/6; NOT touched by sender's Port 5/Port 1)
 * Returns rax = probe pack, rdx = ref pack; both (sum<<32)|(n<<16)|min.
 * The ref block absorbs common-mode jitter (frequency, front-end, background
 * load such as an unrelated 100%-CPU process); the decoder uses probe - ref.
 * The timed region contains no load/store; one push/pop rbx frames the call,
 * outside any measured interval. */
        .globl _recv_slot_diff
        .p2align 6
_recv_slot_diff:
        push     rbx
        vpcmpeqd ymm8, ymm8, ymm8
        vpxor    ymm0, ymm0, ymm0
        vpxor    ymm1, ymm1, ymm1
        vpxor    ymm2, ymm2, ymm2
        vpxor    ymm3, ymm3, ymm3
        vpxor    ymm4, ymm4, ymm4
        vpxor    ymm5, ymm5, ymm5
        vpxor    ymm6, ymm6, ymm6
        vpxor    ymm7, ymm7, ymm7
        mov      r14, 1                  /* shlx count */
        mov      r15, 0x9e3779b97f4a7c15 /* ref chain A */
        mov      rbx, 0x0123456789abcdef /* ref chain B */
        xor      r9, r9                  /* sum_probe */
        xor      r10, r10                /* n */
        mov      r11, 0xffff             /* min_probe */
        xor      r12, r12                /* sum_ref */
        .p2align 5
4:                                       /* wait for slot start */
        lfence
        RDTSC64
        cmp      rax, rdi
        jb       4b
        mov      r8, rax                 /* t_prev */
        .p2align 5
5:
        .rept RK
        vpermd   ymm0, ymm8, ymm0
        vpermd   ymm1, ymm8, ymm1
        vpermd   ymm2, ymm8, ymm2
        vpermd   ymm3, ymm8, ymm3
        vpermd   ymm4, ymm8, ymm4
        vpermd   ymm5, ymm8, ymm5
        vpermd   ymm6, ymm8, ymm6
        vpermd   ymm7, ymm8, ymm7
        .endr
        lfence
        RDTSC64
        mov      r13, rax                /* t1 */
        mov      rcx, r13
        sub      rcx, r8                 /* dp */
        add      r9, rcx
        cmp      rcx, r11
        cmovb    r11, rcx
        .rept RK
        shlx     r15, r15, r14
        shlx     rbx, rbx, r14
        shlx     r15, r15, r14
        shlx     rbx, rbx, r14
        shlx     r15, r15, r14
        shlx     rbx, rbx, r14
        shlx     r15, r15, r14
        shlx     rbx, rbx, r14
        .endr
        lfence
        RDTSC64
        mov      rcx, rax
        sub      rcx, r13               /* dr */
        add      r12, rcx
        mov      r8, rax                /* t_prev = t2 */
        inc      r10
        cmp      rax, rsi
        jb       5b
        /* clamp */
        mov      rcx, 0xffffffff
        cmp      r9, rcx
        cmova    r9, rcx
        cmp      r12, rcx
        cmova    r12, rcx
        mov      rcx, 0xffff
        cmp      r10, rcx
        cmova    r10, rcx
        /* probe pack -> rax */
        mov      rax, r9
        shl      rax, 32
        mov      r13, r10
        shl      r13, 16
        or       rax, r13
        or       rax, r11
        /* ref pack -> rdx */
        mov      rdx, r12
        shl      rdx, 32
        mov      r13, r10
        shl      r13, 16
        or       rdx, r13               /* ref min field left 0 */
        pop      rbx
        vzeroupper
        ret

/* ---------------- CPUID leaf 0xB: x2APIC id ---------------- */
        .globl _apic_id
        .p2align 4
_apic_id:
        push     rbx
        mov      eax, 0xb
        xor      ecx, ecx
        cpuid
        mov      eax, edx
        pop      rbx
        ret
