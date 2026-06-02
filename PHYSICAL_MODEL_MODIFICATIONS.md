# Physical Model Modifications In The Coupled OS Droplet Simulations

This note summarizes the physical and modeling changes made to the coupled droplet-wave simulations. It intentionally excludes numerical performance changes such as CUDA graphs, persistent buffers, cache reuse, LU reuse, storage options, or GPU synthesis.

## Current Production Physics

### 1. Droplet Pressure Replaces Prescribed Pressure

The wavefield is now forced by the droplet's normal force rather than by a prescribed moving sinusoidal pressure source. The pressure is applied as a spatial delta source:

```math
\widehat P_D(\mathbf k,t)
=
m_d f_N(t)e^{-i\mathbf k\cdot\mathbf X(t)} .
```

Here \(m_d\) is the droplet mass, \(f_N(t)\) is the dimensional normal acceleration/force-per-mass convention used in the coupled code, and \(\mathbf X(t)=(X(t),Y(t))\) is the horizontal droplet position.

### 2. Two-Dimensional Droplet Dynamics

The droplet state is

```math
(Z,V,X,Y,U,V_y),
```

with horizontal velocity

```math
\mathbf U=(U,V_y).
```

The horizontal equation currently used is

```math
\dot{\mathbf U}
=
-(b_1 f_N+b_2)\mathbf U
-
f_N \nabla\eta(\mathbf X(t),t),
```

with no external harmonic trap:

```math
\alpha=0.
```

### 3. Material Wave Derivative In The Vertical Gap Rate

The vertical contact dynamics use the total derivative of the sampled waveheight along the droplet path:

```math
\frac{d}{dt}\eta(\mathbf X(t),t)
=
\partial_t\eta(\mathbf X(t),t)
+
\dot{\mathbf X}(t)\cdot\nabla\eta(\mathbf X(t),t).
```

Thus the gap and gap rate are treated as

```math
g(t)=Z(t)-Z_b(t)-\eta(\mathbf X(t),t),
```

```math
\dot g(t)
=
V(t)-\dot Z_b(t)
-
\left[
\partial_t\eta(\mathbf X(t),t)
+
\dot{\mathbf X}(t)\cdot\nabla\eta(\mathbf X(t),t)
\right].
```

This matters because the droplet samples a moving point on the wavefield.

### 4. Actual-Only Self-Wave Control

The baseline Milewski-style split used two wave states:

```math
\eta^a = \text{actual wave receiving current pressure},
```

```math
\bar\eta = \text{hypothetical wave sampled by the droplet during contact}.
```

In the current `self_wave_control` mode, the droplet samples only the actual wave:

```math
\eta_{\rm sampled}=\eta^a,
\qquad
\nabla\eta_{\rm sampled}=\nabla\eta^a,
\qquad
D_t\eta_{\rm sampled}=D_t\eta^a.
```

The actual wave still receives the current droplet pressure:

```math
\widehat P_D(\mathbf k,t)
=
m_d f_N(t)e^{-i\mathbf k\cdot\mathbf X(t)} .
```

The hypothetical state is retained only as an output-interface compatibility placeholder and is not physically active in this mode.

### 5. Primkulov-Heaviside Contact Force

The earlier coupled diagnostic used a nonnegative clamp:

```math
f_N
=
\max\left[
-D_v\omega_D\dot g
-
C_v\omega_D^2g,
0
\right].
```

The current Primkulov-style contact diagnostic uses the raw spring-dashpot force during contact:

```math
f_N
=
-D_v\omega_D\dot g
-
C_v\omega_D^2g,
```

with

```math
f_N=0
\qquad
\text{outside contact}.
```

This allows negative \(f_N\) during contact. That is intentional for this diagnostic because it tests whether the previous nonnegative clamp was artificially modifying walking speed, contact timing, or wave production.

### 6. Rooted Touchdown And Liftoff Events

The contact event variable is the sampled gap:

```math
g(t)=Z(t)-Z_b(t)-\eta(\mathbf X(t),t).
```

The older approach snapped touchdown and liftoff to the base time grid. The current rooted-contact reports localize events inside a time step. Touchdown is detected when the droplet crosses into overlap, and liftoff is detected using the active sampled wave state and gap-rate release condition.

This changes the physical contact timing and therefore the impact phase, the pressure onset/offset, and the wave impulse delivered during each bounce.

### 7. Droplet-Radius Override Updates Dimensional Coefficients

For radius sweeps, changing \(R_0\) updates the dimensional droplet quantities:

```math
m_d=\frac{4\pi\rho R_0^3}{3},
```

```math
\omega_D=\sqrt{\frac{\sigma}{\rho R_0^3}},
```

```math
b_2=\frac{9\mu_a}{2\rho R_0^2}.
```

Thus changing radius affects impact dynamics, vertical contact stiffness/damping scale, wave forcing strength, and horizontal drag.

### 8. Lab-Frame Fourier Evolution With Droplet-Frame Sampling

The wave modes are evolved in lab-frame Fourier variables:

```math
\mathbf k=(k_x,k_y).
```

The field is evaluated and rendered in the droplet frame when needed:

```math
\eta(\mathbf X(t)+\mathbf r,t)
=
\sum_{\mathbf k}
w_{\mathbf k}\widehat\eta_{\mathbf k}(t)
e^{i\mathbf k\cdot(\mathbf X(t)+\mathbf r)}.
```

This avoids imposing a fixed Doppler shift when the droplet velocity changes.

## Diagnostic Physical Variants Tested

The following variants were used to isolate possible physical failure modes:

- `zero_eta_t`: set the vertical wave time-derivative contribution to zero.
- `vertical_wave_off`: remove waveheight from the vertical contact dynamics.
- `partial_only_eta_t`: keep \(\partial_t\eta\) but omit \(\dot{\mathbf X}\cdot\nabla\eta\).
- pressure scale variants: multiply the droplet pressure by factors such as \(0.1\), \(0.3\), or \(3.0\).
- pressure sign flip: test whether the sign convention in \(\widehat P_D\) is wrong.
- gradient off: remove the horizontal wave force.
- gradient sign flip: reverse the horizontal wave-force direction.
- drag half / drag double: test sensitivity to horizontal drag calibration.
- clamped versus Primkulov-Heaviside contact force.
- fixed-grid versus microstep versus adaptive/fractional/rooted contact timing.

## Current Main Physical Model

The current main production-style model is:

- full OS wavefield;
- 2D droplet dynamics;
- delta pressure source proportional to \(m_d f_N\);
- actual-only wave sampling;
- Primkulov-Heaviside contact force;
- material derivative in the vertical gap rate;
- rooted touchdown/liftoff events;
- no external horizontal trap, \(\alpha=0\);
- physical lengths reported in \(\lambda_F\);
- time reported in \(T_F\).

