# chan.py — load one acquisition (compact format) -> per-slot signal and SMT-sibling flag.
# Files: <pre>.p16 = probe delay x4 (uint16, 0 = no sample). <pre>.r16 (optional) = reference
#   channel for the (abandoned) differential receiver. <pre>.sap/.rap = slot-start apic ids;
#   <pre>.sap2/.rap2 (optional) = slot-end apic ids for double-boundary co-residency gating.
# Single-channel (recv_slot, no .r16): signal = probe. Diff: signal = probe - ref.
import numpy as np, os
def load(pre, nb=None):
    p = np.fromfile(pre + '.p16', np.uint16).astype(np.float64)
    has_ref = os.path.exists(pre + '.r16')
    r = np.fromfile(pre + '.r16', np.uint16).astype(np.float64) if has_ref else np.zeros_like(p)
    sap = np.fromfile(pre + '.sap', np.uint8); rap = np.fromfile(pre + '.rap', np.uint8)
    sap2 = np.fromfile(pre + '.sap2', np.uint8) if os.path.exists(pre + '.sap2') else None
    rap2 = np.fromfile(pre + '.rap2', np.uint8) if os.path.exists(pre + '.rap2') else None
    if nb is not None:
        p, r, sap, rap = p[:nb], r[:nb], sap[:nb], rap[:nb]
        if sap2 is not None: sap2, rap2 = sap2[:nb], rap2[:nb]
    ok = (p > 0) & (r > 0) if has_ref else (p > 0)
    probe = np.where(ok, p / 4, np.nan)
    ref = np.where(ok, r / 4, np.nan) if has_ref else np.zeros_like(probe)
    sib = ((sap ^ rap) == 1) & ok
    if sap2 is not None:  # require co-residency at both slot boundaries (sustained)
        sib &= ((sap2 ^ rap2) == 1)
    signal = probe - ref if has_ref else probe
    return signal, probe, ref, sib
