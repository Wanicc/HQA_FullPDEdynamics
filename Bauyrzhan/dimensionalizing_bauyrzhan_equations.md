# Dimensionalizing the Primkulov--Evans--Been--Bush droplet equations

This version uses the notation of Primkulov, Evans, Been, and Bush, *Nonresonant effects in pilot-wave hydrodynamics*, Phys. Rev. Fluids **10**, 013601 (2025). Dots denote differentiation with respect to the dimensionless time $\tau$, and subscripts $t$ denote differentiation with respect to dimensional time $t$.

The dimensionless variables in the paper are

$$
\mathbf x_p=\frac{\mathbf X_p}{R},
\qquad
z_p=\frac{Z_p}{R},
\qquad
z_b=\frac{Z_b}{R},
\qquad
h=\frac{\eta}{R},
\qquad
\tau=\omega_D t,
$$

where $\mathbf X_p,Z_p,Z_b,\eta$ are dimensional, $R$ is the drop radius, and

$$
\omega_D=\sqrt{\frac{\sigma}{\rho R^3}},
\qquad
\Omega=\frac{\omega}{\omega_D}.
$$

Here $\rho$ is the drop/bath density, $\sigma$ is the surface tension, $\omega=2\pi f$ is the bath driving angular frequency, and $\Omega$ is the vibration number. The Bond number and air Ohnesorge number are

$$
\mathrm{Bo}=\frac{\rho g R^2}{\sigma},
\qquad
\mathrm{Oh}_a=\frac{\mu_a}{\sqrt{\sigma\rho R}}.
$$

The dimensionless coefficients used in the paper are

$$
D_h=0.17,
\qquad
D_v=0.48,
\qquad
C_v=0.59.
$$

## 1. Vertical dynamics

The dimensionless vertical equation in the paper is

$$
\ddot z_p(\tau)=F_N(\tau)-\mathrm{Bo},
$$

with dimensionless normal force

$$
F_N(\tau)
= -H(-z_p+z_b+h)
\left[
D_v\left(\dot z_p-\dot z_b-\dot h\right)
+ C_v\left(z_p-z_b-h\right)
\right],
$$

and bath motion

$$
z_b(\tau)=-\frac{\Gamma\mathrm{Bo}}{\Omega^2}\sin(\Omega\tau).
$$

The dimensional vertical coordinate is $Z_p(t)=Rz_p(\tau)$, so

$$
\ddot z_p
=\frac{1}{R\omega_D^2}Z_{p,tt}.
$$

Therefore

$$
Z_{p,tt}
=R\omega_D^2F_N(\tau)-R\omega_D^2\mathrm{Bo}.
$$

Using

$$
R\omega_D^2\mathrm{Bo}
=R\left(\frac{\sigma}{\rho R^3}\right)\left(\frac{\rho gR^2}{\sigma}\right)
=g,
$$

we obtain

$$
Z_{p,tt}=f_N(t)-g,
$$

where the dimensional normal acceleration is defined by

$$
f_N(t):=R\omega_D^2F_N(\tau)
=R\left(\frac{\omega}{\Omega}\right)^2F_N(\tau).
$$

Equivalently,

$$
f_N(t)=\frac{\sigma}{\rho R^2}F_N(\tau).
$$

### Dimensional bath motion

Since $Z_b(t)=Rz_b(\tau)$,

$$
Z_b(t)
=-R\frac{\Gamma\mathrm{Bo}}{\Omega^2}\sin(\Omega\tau).
$$

Using $\Omega\tau=\omega t$ and

$$
\frac{R\mathrm{Bo}}{\Omega^2}\frac{R(\rho gR^2/\sigma)}{\omega^2/\omega_D^2}
=\frac{R(\rho gR^2/\sigma)}{\omega^2\rho R^3/\sigma}
=\frac{g}{\omega^2},
$$

we get

$$
Z_b(t)=-\Gamma\frac{g}{\omega^2}\sin(\omega t).
$$

A cosine convention is equivalent to shifting the origin of time, but the sine form above matches the paper.

### Dimensionalizing the normal-force law

The dimensionless gap variable is

$$
z_p-z_b-h
=\frac{Z_p-Z_b-\eta}{R}.
$$

The corresponding dimensionless velocity gap is

$$
\dot z_p-\dot z_b-\dot h
=\frac{1}{R\omega_D}\left(Z_{p,t}-Z_{b,t}-\eta_t\right).
$$

Substituting these expressions into the force law and multiplying by $R\omega_D^2$ gives

$$
f_N(t)
= -H\!\left(-(Z_p-Z_b-\eta)\right)
\left[
D_v\omega_D\left(Z_{p,t}-Z_{b,t}-\eta_t\right)
+ C_v\omega_D^2\left(Z_p-Z_b-\eta\right)
\right].
$$

Since $\omega_D=\omega/\Omega$, this may also be written as

$$
f_N(t)
= -H\!\left(-(Z_p-Z_b-\eta)\right)
\left[
\frac{D_v\omega}{\Omega}\left(Z_{p,t}-Z_{b,t}-\eta_t\right)
+ \frac{C_v\omega^2}{\Omega^2}\left(Z_p-Z_b-\eta\right)
\right].
$$

If we define

$$
c_1:=\frac{D_v}{\Omega},
\qquad
c_2:=\frac{C_v}{\Omega^2},
$$

then

$$
f_N(t)
= -H\!\left(-(Z_p-Z_b-\eta)\right)
\left[
 c_1\omega\left(Z_{p,t}-Z_{b,t}-\eta_t\right)
+ c_2\omega^2\left(Z_p-Z_b-\eta\right)
\right].
$$

The dimensional expressions for these coefficients are

$$
c_1
=\frac{D_v\omega_D}{\omega}
=\frac{D_v}{\omega}\sqrt{\frac{\sigma}{\rho R^3}}
=\frac{0.48}{\omega}\sqrt{\frac{\sigma}{\rho R^3}},
$$

and

$$
c_2
=\frac{C_v\omega_D^2}{\omega^2}
=\frac{C_v\sigma}{\rho R^3\omega^2}
=\frac{0.59\,\sigma}{\rho R^3\omega^2}.
$$

Thus the dimensional vertical equation can be written as

$$
Z_{p,tt}
+H\!\left(-(Z_p-Z_b-\eta)\right)
\left[
 c_1\omega\left(Z_{p,t}-Z_{b,t}-\eta_t\right)
+ c_2\omega^2\left(Z_p-Z_b-\eta\right)
\right]
=-g.
$$

## 2. Horizontal dynamics

The dimensionless horizontal equation in the paper is

$$
\ddot{\mathbf x}_p
+\left(D_hF_N(\tau)+\frac{9}{2}\mathrm{Oh}_a\right)\dot{\mathbf x}_p
=-F_N(\tau)\nabla_{\mathbf x} h.
$$

With $\mathbf X_p=R\mathbf x_p$,

$$
\dot{\mathbf x}_p
=\frac{1}{R\omega_D}\mathbf X_{p,t},
\qquad
\ddot{\mathbf x}_p
=\frac{1}{R\omega_D^2}\mathbf X_{p,tt}.
$$

Substituting into the dimensionless equation and multiplying by $R\omega_D^2$ gives

$$
\mathbf X_{p,tt}
+D_hF_N(\tau)\omega_D\mathbf X_{p,t}
+\frac{9}{2}\mathrm{Oh}_a\omega_D\mathbf X_{p,t}
=-R\omega_D^2F_N(\tau)\nabla_{\mathbf x}h.
$$

From the vertical calculation,

$$
R\omega_D^2F_N(\tau)=f_N(t).
$$

Also, since $h=\eta/R$ and $\mathbf X=R\mathbf x$,

$$
\nabla_{\mathbf x}h
=\nabla_{\mathbf X}\eta.
$$

Therefore

$$
\mathbf X_{p,tt}
+D_h\frac{f_N(t)}{R\omega_D}\mathbf X_{p,t}
+\frac{9}{2}\mathrm{Oh}_a\omega_D\mathbf X_{p,t}
=-f_N(t)\nabla_{\mathbf X}\eta.
$$

The impact-drag coefficient simplifies as

$$
\frac{1}{R\omega_D}
=\frac{1}{R}\sqrt{\frac{\rho R^3}{\sigma}}
=\sqrt{\frac{\rho R}{\sigma}}.
$$

The air-drag coefficient simplifies as

$$
\mathrm{Oh}_a\omega_D
=\frac{\mu_a}{\sqrt{\sigma\rho R}}\sqrt{\frac{\sigma}{\rho R^3}}
=\frac{\mu_a}{\rho R^2}.
$$

Thus the dimensional horizontal equation is

$$
\mathbf X_{p,tt}
+\left(
D_h\sqrt{\frac{\rho R}{\sigma}}\,f_N(t)
+\frac{9\mu_a}{2\rho R^2}
\right)\mathbf X_{p,t}
=-f_N(t)\nabla_{\mathbf X}\eta.
$$

Using the paper value $D_h=0.17$, this is

$$
\mathbf X_{p,tt}
+\left(
0.17\sqrt{\frac{\rho R}{\sigma}}\,f_N(t)
+\frac{9\mu_a}{2\rho R^2}
\right)\mathbf X_{p,t}
=-f_N(t)\nabla_{\mathbf X}\eta.
$$

If we define

$$
b_1:=D_h\sqrt{\frac{\rho R}{\sigma}},
\qquad
b_2:=\frac{9\mu_a}{2\rho R^2},
$$

then

$$
\mathbf X_{p,tt}+igl(b_1f_N(t)+b_2\bigr)\mathbf X_{p,t}
=-f_N(t)\nabla_{\mathbf X}\eta,
$$

with

$$
b_1=0.17\sqrt{\frac{\rho R}{\sigma}},
\qquad
b_2=\frac{9\mu_a}{2\rho R^2}.
$$

## 3. Force form after multiplying by the droplet mass

Let

$$
m=\frac{4}{3}\pi\rho R^3,
\qquad
\widetilde F_N(t):=m f_N(t).
$$

Then the horizontal equation becomes

$$
m\mathbf X_{p,tt}
+D_h\sqrt{\frac{\rho R}{\sigma}}\,\widetilde F_N(t)\mathbf X_{p,t}
+m\frac{9\mu_a}{2\rho R^2}\mathbf X_{p,t}
=-\widetilde F_N(t)\nabla_{\mathbf X}\eta.
$$

Since

$$
m\frac{9\mu_a}{2\rho R^2}
=\frac{4}{3}\pi\rho R^3\frac{9\mu_a}{2\rho R^2}
=6\pi R\mu_a,
$$

the mass-multiplied form is

$$
m\mathbf X_{p,tt}
+D_h\sqrt{\frac{\rho R}{\sigma}}\,\widetilde F_N(t)\mathbf X_{p,t}
+6\pi R\mu_a\mathbf X_{p,t}
=-\widetilde F_N(t)\nabla_{\mathbf X}\eta.
$$

Using $D_h=0.17$,

$$
m\mathbf X_{p,tt}
+0.17\sqrt{\frac{\rho R}{\sigma}}\,\widetilde F_N(t)\mathbf X_{p,t}
+6\pi R\mu_a\mathbf X_{p,t}
=-\widetilde F_N(t)\nabla_{\mathbf X}\eta.
$$

## 4. Compact summary

The dimensional vertical equation is

$$
Z_{p,tt}=f_N(t)-g,
$$

where

$$
f_N(t)
= -H\!\left(-(Z_p-Z_b-\eta)\right)
\left[
D_v\omega_D\left(Z_{p,t}-Z_{b,t}-\eta_t\right)
+ C_v\omega_D^2\left(Z_p-Z_b-\eta\right)
\right],
$$

with

$$
Z_b(t)=-\Gamma\frac{g}{\omega^2}\sin(\omega t),
\qquad
\omega_D=\sqrt{\frac{\sigma}{\rho R^3}},
\qquad
D_v=0.48,
\qquad
C_v=0.59.
$$

Equivalently,

$$
f_N(t)
= -H\!\left(-(Z_p-Z_b-\eta)\right)
\left[
 c_1\omega\left(Z_{p,t}-Z_{b,t}-\eta_t\right)
+ c_2\omega^2\left(Z_p-Z_b-\eta\right)
\right],
$$

where

$$
c_1=\frac{0.48}{\omega}\sqrt{\frac{\sigma}{\rho R^3}},
\qquad
c_2=\frac{0.59\,\sigma}{\rho R^3\omega^2}.
$$

The dimensional horizontal equation is

$$
\mathbf X_{p,tt}
+\left(b_1f_N(t)+b_2\right)\mathbf X_{p,t}
=-f_N(t)\nabla_{\mathbf X}\eta,
$$

with

$$
b_1=0.17\sqrt{\frac{\rho R}{\sigma}},
\qquad
b_2=\frac{9\mu_a}{2\rho R^2}.
$$

Equivalently, after multiplying by the drop mass and defining $\widetilde F_N(t)=mf_N(t)$,

$$
m\mathbf X_{p,tt}
+0.17\sqrt{\frac{\rho R}{\sigma}}\,\widetilde F_N(t)\mathbf X_{p,t}
+6\pi R\mu_a\mathbf X_{p,t}
=-\widetilde F_N(t)\nabla_{\mathbf X}\eta.
$$

## 5. Dimensional consistency check

- $f_N$ has units of acceleration, since $f_N=R\omega_D^2F_N$.
- $D_v\omega_D(Z_{p,t}-Z_{b,t}-\eta_t)$ has units of acceleration.
- $C_v\omega_D^2(Z_p-Z_b-\eta)$ has units of acceleration.
- $b_1f_N$ has units of inverse time, since $b_1=0.17\sqrt{\rho R/\sigma}$ has units $\mathrm{s^2/m}$, while $f_N$ has units $\mathrm{m/s^2}$.
- $b_2=9\mu_a/(2\rho R^2)$ has units of inverse time.
- In the mass-multiplied equation, $0.17\sqrt{\rho R/\sigma}\,\widetilde F_N\mathbf X_{p,t}$, $6\pi R\mu_a\mathbf X_{p,t}$, and $\widetilde F_N\nabla\eta$ all have units of force.
