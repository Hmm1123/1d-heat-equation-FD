We want to solve the 1D heat equation with dirichlet boundary conditions:
$$
\begin{aligned}
&\partial_t u(x,t)-\nu\partial_{xx} u(x,t)=0, \quad\quad (x,t)\in(0,L)\times\mathbb{R}_+^*, \\
&u(0,t)=0, \quad u(L,t) = 0, \\
&u(x,0)=u_0(x)
\end{aligned}
$$

In order to do this, we implement different initial functions $u_0$ and three finite differences (FD) schemes.

We enforce the homogenous boundary conditions also in the initial state ( $u(0,0)=u(L,0)=0$, even though $u_0$ might not satisfy them)