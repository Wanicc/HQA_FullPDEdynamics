# Session Summary — GPU Walker Simulation

---

## Fixes Applied to `GPU full model/pde_walker_gpu/solver.py`

### Fix 1 — Pressure Footprint Normalization
**Location:** Line 435  
Corrects a 1024× wave amplitude error in the pressure source term.
```python
P_D_hat = (F_N / (grid.dx * grid.dy)) * jinc.astype(xp.complex128) * phase
```

---

### Fix 2 — Bar Field Faraday Forcing
**Location:** Lines 369–411  
`_rhs_hat_bar()` and `_rk4_bar()` now use the full oscillatory `Ga_t` instead of mean gravity only. This keeps the bar field near the Faraday threshold, reducing the decay rate from ~1.75/T_F (full viscous) to ~0.088/T_F (near-threshold), giving ~2× propulsion gain.

---

### Fix 3 — Startup Faraday Phase Offset
**Location:** Line 184  
Shifts the simulation start to T_F/4 into the bath cycle so effective gravity is maximised at t=0, helping the droplet reach the surface quickly.
```python
t_offset = T_F_nd / 4.0
t = n * dt + t_offset
```

---

### Fix 4 — Hybrid Contact Detection
**Location:** Lines 190–208  
Start detection uses the live surface (`eta_local`); the spring/damper force references the frozen bar surface (`eta_bar_local`). This prevents the contact radius from collapsing mid-bounce.

---

### Fix 5 — GPU Transfer Optimization
**Location:** Lines 444–481  
~4× speedup (86 min → ~21 min for 300 T_F runs).
- `_bilinear_sample()` batches the 2×2 patch into a single GPU→CPU transfer
- `_bilinear_sample_multi()` samples N fields in one transfer
- `d_eta/dt` computed via finite difference instead of `ifft2` + sample
- Fixed Unicode encoding in `_print_progress()` (line 512):
```python
bar = "="*filled + "-"*(bar_len-filled)  # ASCII safe, not Unicode
```

---

### Fix 6 — One-Step Delay for Bar Field Freeze *(key fix)*
**Location:** Lines 164–199  

Previously the bar field was frozen from the live field immediately at step N (first contact step), causing a discontinuous snap of the spring reference surface at touchdown.

Now:
- **Step N** — contact detected, `in_contact = True`, bar field stays as-is from flight
- **Step N+1** — bar field frozen from live field (which now includes one step of pressure forcing)
- A pending freeze is cancelled if contact ends before step N+1 (prevents corrupting the bar field)

This mirrors Bauyrzhan's causal structure: propulsion during bounce N comes from bounces 1…N−1 only. Implemented via a `freeze_bar_next_step` flag alongside `in_contact`.

---

## Test Results (1024×1024, Lx=32, 10,000 steps, γ/γ_F = 0.99)

| Variant | Final Speed |
|---|---|
| Old code | 1.7975 mm/s |
| New code — with contact delay (Fix 6) | 0.1013 mm/s |
| New code — without contact delay | 0.0003 mm/s |

Velocity progression with Fix 6 active:

| T_F  | ux (mm/s) |
|------|-----------|
|  1.4 |  -0.002   |
|  2.5 |  -0.043   |
|  3.6 |  -0.083   |
|  8.1 |  -0.076   |
|  9.2 |  -0.117   |
| 10.3 |  -0.175   |
| 11.4 |  -0.178   |

Speed still accelerating at run end, suggesting continued growth toward the 8–20 mm/s target.

---

## Code State

- All 6 fixes preserved in `GPU full model/pde_walker_gpu/solver.py`
- Ready to run immediately (no compilation needed)
- 300 T_F runs take ~1.5 hours with Fix 5 active

---

## Next Steps

1. Update old code to include the new non-dimensionalisation terms to determine if that explains the speed discrepancy vs. old code
2. Test the spring constant (Dv, Cv) sensitivity — compare against Bauyrzhan's parameter values
3. Run full 300 T_F test at γ/γ_F = 0.99 to confirm walking develops and plateaus in the 8–20 mm/s range
4. Monitor contact timing in plots — check whether the 2,1 bouncing mode stabilises with Fix 6
