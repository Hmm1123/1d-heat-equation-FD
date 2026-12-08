
# 1D heat equation with Finite Differences

## Problem
We want to solve the 1D heat equation with Dirichlet boundary conditions:

$$
\begin{aligned}
&\partial_t u(x,t)-\nu\partial_{xx} u(x,t)=0, \quad\quad (x,t)\in(0,L)\times\mathbb{R}_+^*, \\
&u(0,t)=0, \quad u(L,t) = 0, \\
&u(x,0)=u_0(x)
\end{aligned}
$$

In order to do this, we implement different initial functions $u_0$ and three finite differences (FD) schemes.

## Initial conditions
We consider three different initial functions:
* **Gaussian**:

$$
u_0(x)=\exp\left(-5\left(x-\frac{L}{2}\right)^2\right)
$$

* **Sin-Function**: 

$$
u_0(x)=\sin\left(\pi\frac{x}{L}\right)
$$

* **Step-Function**: 

$$
u_0(x)=
\begin{cases}
1,&\text{if }\frac{L}{2}-1\leq x\leq\frac{L}{2}+1, \\
0,&\text{otherwise.}
\end{cases}
$$

We enforce the homogeneous boundary conditions also in the initial state ($u(0,0)=u(L,0)=0$, even though $u_0$ might not satisfy them)

## Finite Differences Schemes and convergence order
We use the following three FD schemes (with their convergence orders):
- **Explicit:** $\mathcal{O}(\Delta t + \Delta x^2)$
- **Implicit:** $\mathcal{O}(\Delta t + \Delta x^2)$
- **Crank-Nicolson:** $\mathcal{O}(\Delta t^2 + \Delta x^2)$

For the Courant-Friedrichs-Lewy (CFL) condition, we define 

$$
\mathrm{CFL} = \frac{\nu\Delta t}{\Delta x^2}.
$$

The **implicit** and **Crank-Nicolson** schemes are unconditionally stable, while the **explicit** scheme is stable if and only if $\mathrm{CFL} \leq 0.5$.