There are many methods allowing to sample from distributions of any complexity, but in a lot of ways their quality depends of the specific method and actual problem at hand.

One of the common problems is estimating mean, that is often an estimation of an integral. Other times the problem is sampling itself, but from a harder to evaluate distribution, that we usually cant sample directly with standard methods.
# Random number generation
The basis of any stochastic method is the source of randomness. This is usually implemented with Random Number Generator (RNG) that emit uniformly distributed values on the unit interval - $X \sim U(0,1)$. In large sequences of samples, this is often called white noise.

low discrepancy sequences https://blog.demofox.org/2017/05/29/when-random-numbers-are-too-random-low-discrepancy-sequences/
https://blog.demofox.org/2017/10/25/transmuting-white-noise-to-blue-red-green-purple/
https://blog.demofox.org/2019/06/25/generating-blue-noise-textures-with-void-and-cluster/
https://web.archive.org/web/20260627202419/http://extremelearning.com.au/unreasonable-effectiveness-of-quasirandom-sequences/
https://blog.demofox.org/2021/12/29/why-cant-you-design-noise-in-frequency-space/
stratification
white noise
blue noise and other "colored" noises

xor prng and the gang
ema variance https://chatgpt.com/c/6b127710-7078-83ed-934c-29dd3b02ed1f
selection methods https://chatgpt.com/c/6b11a628-dc78-83eb-8a73-d5a2615498de
importance sampling exactness https://chatgpt.com/c/6b11a6cc-4d7c-83eb-8b5e-c596793b740f
sampling dynamics https://chatgpt.com/c/6b0fce87-132c-83ed-9cfe-d610869b83b6
white noise clumpiness https://chatgpt.com/c/6b0ecfca-e454-83ed-9a28-a0c21fa27a37
skewed distributions https://chatgpt.com/c/6b0e0cb3-9554-83ed-8bd1-048d0aa16185

[Next Event Estimation](https://chatgpt.com/c/6b12ce2a-cc40-83ed-9b61-bb1d29b1b900)
## Non-uniform distributions
With RNGs, sampling other distributions is generally a problem of mapping uniform distribution to the desired one. The most direct way to do this is inverse CDF sampling. For any PDF $p(x)$, we have $$ F(x)= \int_{-\infty}^{x}p(x)\,dx $$as CDF for that function. For $-\infty$ it is equal to 0 and for $\infty$ it is 1, with monotonically increasing values in between.

With this we can invert the CDF and generate samples using the uniform distribution:
$$F^{-1}(u)=x\qquad u\sim U(0,1)$$
### Transport map
We can go further and use samples from arbitrary distributions to sample the target distribution:
$$F^{-1}_Q(F_P(x))=y\sim Q(y)\qquad x\sim P(x)$$
This is called **quantile transport**. We can eliminate the CDF representation entirely by considering the densities. Let
$$ T_{P\to Q}(x)=F_Q^{-1}(F_P(x)). $$
Then
$$ F_Q(T(x))=F_P(x) $$
Differentiating gives
$$ q(T(x))T'(x)=p(x), $$
and therefore
$$ \boxed{T'(x)=\frac{p(x)}{q(T(x))}.} $$
This is a differential equation describing the transport map between two distributions. For multidimensional distributions, the density transformation generalizes to
$$ \boxed{ q(T(x))|\det J_T(x)|=p(x). } $$
Unlike the one-dimensional case, there are generally infinitely many transformations satisfying this equation.

Intuitively, the transformation stretches regions where the source density is greater than the corresponding target density and compresses regions where it is smaller. We could construct the transformation by solving this ODE instead of computing and inverting CDFs. In one dimension it solves the optimal transport problem
$$ \min_{T:\,T_\#P=Q} \mathbb E_{X\sim P}\left[|T(X)-X|^2\right] $$
In other words, quantile transport transforms one distribution into another while minimizing the expected squared displacement.

### Transport operator
We can generalize this even further to a conditional probability kernel $K_y(y\mid x)$. Consider a joint distribution $\pi(x,y)$ between two variables from $p$ and $q$. It must satisfy
$$\begin{aligned} p(x)&=\int \pi(x,y)\,dy,\\ q(y)&=\int \pi(x,y)\,dx. \end{aligned} $$
By Bayes' rule,
$$\pi(x,y)=p(x)K_y(y\mid x)=q(y)K_x(x\mid y) $$
Rearranging,
$$\boxed{ \frac{p(x)}{q(y)} = \frac{K_x(x\mid y)}{K_y(y\mid x)} } $$
The two distributions $K_y(y\mid x)$ and $K_x(x\mid y)$ are the conditional probability kernels corresponding to forward and backward transport operators.
Notice that the left-hand side is exactly the ratio appearing in our previous differential equation when $y=T(x)$. So the transport's derivative is exactly the ratio between conditional probabilities of one given the other.

Looking at the joint distribution gives a more general framework than quantile transport, because we no longer need to assume that the transformation is deterministic or invertible. It even works for discrete source distributions, where deterministic transport might be impossible. Sampling then becomes
$$X\sim p,\qquad Y\sim K(\cdot\mid X)$$
For deterministic transport, the conditional distribution is a Dirac delta:
$$p(y\mid x)=\delta(y-T(x))$$
The joint distribution becomes
$$ \pi(x,y)=p(x)\delta(y-T(x)). $$
Marginalizing over $x$,
$$q(y)=\int p(x)\delta(y-T(x))\,dx. $$
For a differentiable, strictly increasing, invertible transformation with positive derivative, the Dirac delta transformation identity gives
$$\delta(y-T(x)) = \frac{\delta(x-T^{-1}(y))} {T'(T^{-1}(y))}. $$
Consequently,
$$q(y)=\frac{p(T^{-1}(y))} {T'(T^{-1}(y))}. $$
Substituting \(y=T(x)\), we recover
$$ \boxed{T'(x)=\frac{p(x)}{q(T(x))}.} $$
So the transport differential equation is a consequence of the joint distribution having all its probability mass concentrated on the graph of a deterministic function. 
### **4. Bayes' rule defines the reverse transport**

What is particularly interesting is that any forward stochastic transport automatically defines a reverse transport:

\[ \boxed{ K_{\mathrm{reverse}}(x\mid y) = \frac{p(x)K_{\mathrm{forward}}(y\mid x)} {q(y)}. } \]

We can therefore construct a process

\[ X_0\longrightarrow Y_0\longrightarrow X_1 \longrightarrow Y_1\longrightarrow\cdots \]

by alternating between the two conditional distributions.

If initialized with the correct marginal, then at every iteration

\[ X_i\sim p,\qquad Y_i\sim q. \]

Unlike deterministic invertible transport, going forward and backward does not necessarily return us to the same point.

This is essentially a two-block Gibbs sampler.

### **5. Optimizing the joint distribution**

Since there are infinitely many joint distributions with the same marginals, we can introduce additional optimality criteria.

For example, we could minimize expected displacement:

\[ \min_{\pi\in\Pi(p,q)} \iint \|x-y\|^2\pi(x,y)\,dx\,dy. \]

This is Kantorovich optimal transport.

Alternatively, we could introduce mutual information:

\[ I(X;Y)= \iint\pi(x,y) \log\frac{\pi(x,y)}{p(x)q(y)} \,dx\,dy. \]

This measures how much information about the original sample is preserved in the transformed sample.

We can combine these objectives:

\[ \boxed{ \min_{\pi\in\Pi(p,q)} \mathbb E_\pi[c(X,Y)] +\varepsilon I(X;Y). } \]

This is **entropic optimal transport**.

- As \(\varepsilon\to0\), we approach ordinary optimal transport.
    
- As \(\varepsilon\to\infty\), we approach independent sampling, under suitable regularity conditions.
    
- Between these extremes, we obtain stochastic transport with controlled dependence.
    

The optimal joint distribution has the form

\[ \pi_\varepsilon(x,y) = a(x)b(y)p(x)q(y) e^{-c(x,y)/\varepsilon}, \]

where \(a\) and \(b\) enforce the marginal constraints. These can be computed using Sinkhorn iterations.

This is also the principle behind transport-map MCMC and normalizing-flow-assisted MCMC: instead of designing increasingly sophisticated acceptance mechanisms, we improve the underlying transport so that the acceptance probability approaches one.
### **3. Implications for Monte Carlo integration**

Because the hilbert curve transformation preserves measure, we have the exact identity

\[ \boxed{ \int_{[0,1]^d}f(x)\,dx = \int_0^1 f(H_d(t))\,dt. } \]

This means we can transform **any multidimensional integration problem over a unit cube into a one-dimensional integration problem**.

For ordinary independent Monte Carlo sampling, this does not change the variance:

\[ \operatorname{Var}[f(H_d(U))] = \operatorname{Var}[f(X)]. \]

But it becomes interesting when we introduce correlations between samples.

For example, we could apply one-dimensional stratified sampling:

\[ t_i=\frac{i+U_i}{N}, \qquad X_i=H_d(t_i). \]

When \(N=2^{kd}\), this produces exactly one sample per cell of a regular \(d\)-dimensional subdivision.

For Lipschitz-continuous integrands, the resulting estimator satisfies

\[ \operatorname{Var}[\hat I_N] =O(N^{-1-2/d}), \]

compared with ordinary Monte Carlo's \(O(N^{-1})\).

This is a particularly simple way of constructing multidimensional stratified sampling from a one-dimensional sequence.
### **3. We can avoid constructing the full CDF**

Instead of discretizing the entire domain, define the unnormalized cumulative integral

\[ G(x)=\int_a^x e^{-\beta f(t)}\,dt. \]

For \(u\sim U(0,1)\), solve

\[ \boxed{G(x)=uG(b).} \]

We can use bisection, Newton's method, or Brent's method.

For Newton's method:

\[ x_{k+1} = x_k- \frac{G(x_k)-uG(b)} {e^{-\beta f(x_k)}}. \]

Notice that the derivative of the cumulative integral is just the unnormalized Gibbs density.

This gives a particularly convenient root-finding problem because \(G\) is monotonically increasing.

But each evaluation of \(G(x)\) requires numerical integration unless we cache or approximate the integral.

Consequently, an adaptive quadrature algorithm followed by interpolation or root finding is often more efficient than repeatedly integrating from scratch.
### **1. Sampling by recursively dividing probability mass**

Suppose we want to sample

\[ p_\beta(x)=\frac{e^{-\beta f(x)}}{Z_\beta} \]

on \([a,b]\).

Instead of constructing the CDF, recursively partition the interval.

For a region \(A\), define its unnormalized Gibbs mass:

\[ M_\beta(A)=\int_A e^{-\beta f(x)}\,dx. \]

Split \(A\) into \(A_L,A_R\). Then

\[ P(A_L\mid A) =\frac{M_\beta(A_L)} {M_\beta(A_L)+M_\beta(A_R)}. \]

We can sample which child to enter and repeat until the interval is sufficiently small.

Recursive mass-based sampling

Partition depth

3

Uniform random variable

0.370

Selected interval

[-2.000, -1.000]

Draw another sampleEach blue interval is the selected child of the previous interval. Masses are approximated by numerical integration.

This is effectively an inverse CDF implemented as a binary tree.

Its advantage is that we can use adaptive partitions rather than uniform grids.

However, calculating child masses can still require evaluating the density over their entire regions. The tree only becomes efficient if we can reuse or bound those integrals.
### **3. Alternative: map the infinite domain to a finite interval**

We can transform \(x\in\mathbb R\) into \(t\in(0,1)\).

For example,

\[ x(t)=\tan\left(\pi(t-\tfrac12)\right). \]

Then

\[ \frac{dx}{dt} = \pi\sec^2\left(\pi(t-\tfrac12)\right). \]

The partition function becomes

\[ Z_\beta= \int_0^1 e^{-\beta f(x(t))} \pi\sec^2\left(\pi(t-\tfrac12)\right)\,dt. \]

Now we can use ordinary finite-interval quadrature and inverse CDF sampling in \(t\).

The transformed density is

\[ \boxed{ p_T(t)\propto e^{-\beta f(x(t))} \left|\frac{dx}{dt}\right|. } \]

This is exact mathematically, but it doesn't automatically make integration easy.

The Jacobian can create strong endpoint behavior, and a poor transformation can concentrate nearly all the probability in a tiny part of \((0,1)\).

A better transformation should approximately match the tails of the target Gibbs distribution.

For example, a Gaussian reference distribution is often preferable when \(f(x)\) grows quadratically.
### **4. A more useful approach: choose a reference distribution**

Let \(q(x)\) be a distribution with a known inverse CDF \(Q^{-1}\).

Set

\[ x=Q^{-1}(u),\qquad u\in(0,1). \]

Since

\[ \frac{dx}{du}=\frac1{q(x)}, \]

the transformed Gibbs density is

\[ \boxed{ p_U(u)\propto \frac{e^{-\beta f(Q^{-1}(u))}} {q(Q^{-1}(u))}. } \]

If \(q\) is close to the Gibbs distribution, this transformed density is approximately uniform.

In the ideal case \(q=p_\beta\), it is exactly uniform, and sampling requires no further correction.

This gives us a useful interpretation:

**Inverse CDF sampling is easiest when we can find a reference distribution that already captures most of the target's structure.**

For instance, if

\[ f(x)=\frac{x^2}{2}+\epsilon\sin x, \]

we can choose

\[ q(x)=\mathcal N(0,1/\beta). \]

Then

\[ p_U(u)\propto \exp\left[-\beta\epsilon \sin\left(Q^{-1}(u)\right)\right]. \]

The quadratic component disappears completely from the transformed integration problem.

We only need to integrate the residual correction.

This is closely related to importance sampling and transport methods.
### **1. Compactification of the domain**

Consider a bijective, monotonically increasing transformation

\[ u=\phi(x):\mathbb R\to(0,1). \]

For example,

\[ \phi(x)=\frac12+\frac1\pi\arctan(x), \]

or

\[ \phi(x)=\frac12\left(1+\frac{x}{\sqrt{1+x^2}}\right). \]

We can then represent any continuous CDF as

\[ F(x)=G(\phi(x)), \]

where

\[ G(0)=0,\qquad G(1)=1,\qquad G'(u)\geq0. \]

Now an expansion around either endpoint of \(G\) corresponds to an expansion at infinity of \(F\).
### **2. Monotonicity-preserving polynomial expansion**

One particularly useful basis is the Bernstein polynomial basis:

\[ B_{k,n}(u)=\binom nk u^k(1-u)^{n-k}. \]

We construct

\[ G_n(u)=\sum_{k=0}^{n}a_kB_{k,n}(u). \]

The boundary conditions are satisfied exactly if

\[ a_0=0,\qquad a_n=1. \]

Furthermore,

\[ G_n'(u)=n\sum_{k=0}^{n-1} (a_{k+1}-a_k)B_{k,n-1}(u). \]

Since every Bernstein basis function is nonnegative, monotonicity is guaranteed by

\[ \boxed{0=a_0\leq a_1\leq\cdots\leq a_n=1.} \]

Consequently, every such approximation is a valid CDF, regardless of its order.
There is also a straightforward convergence guarantee. If we choose

\[ a_k=G\left(\frac{k}{n}\right), \]

then the Bernstein approximation theorem guarantees

\[ \|G_n-G\|_\infty\longrightarrow0. \]

Because \(\phi\) is bijective, this also implies

\[ \boxed{\|F_n-F\|_\infty\longrightarrow0.} \]

Thus we get uniform convergence over the entire real line.
### **3. Explicit asymptotic expansion**

We can go closer to your original idea and explicitly incorporate the asymptotic behavior.

Suppose the CDF has power-law tails:

\[ F(x)\sim\sum_{k=1}^{\infty}\frac{a_k}{(-x)^k}, \qquad x\to-\infty, \]

\[ F(x)\sim1-\sum_{k=1}^{\infty}\frac{b_k}{x^k}, \qquad x\to+\infty. \]

Using the arctangent transformation,

\[ \phi(x)\sim-\frac{1}{\pi x}, \qquad x\to-\infty, \]

\[ 1-\phi(x)\sim\frac{1}{\pi x}, \qquad x\to+\infty. \]

Therefore, the two asymptotic expansions become ordinary endpoint expansions:

\[ G(u)\sim\sum_{k=1}^{\infty}c_ku^k, \]

\[ G(u)\sim1-\sum_{k=1}^{\infty}d_k(1-u)^k. \]

We can simultaneously match derivatives at both endpoints using **two-point Hermite interpolation**, with additional monotonicity constraints.

For example, in the Bernstein representation,

\[ G_n'(0)=na_1, \]

\[ G_n'(1)=n(1-a_{n-1}), \]

\[ G_n''(0)=n(n-1)(a_2-2a_1). \]

This means that the asymptotic coefficients directly constrain the basis coefficients near the endpoints, while the remaining coefficients can approximate the interior.

The transformation should ideally be chosen to match the tail behavior of the target distribution.

|Transformation|Natural tail behavior|
|---|---|
|Arctangent|Polynomial, \(1/\|x\|\)|
|Algebraic sigmoid|Polynomial, \(1/x^2\)|
|Logistic|Exponential|
|Gaussian CDF|Gaussian|
|Student's t CDF|Adjustable power law|

A well-chosen transformation can make the compactified function much smoother and significantly improve approximation efficiency.

### **4. An alternative: expand the log-odds**

There is another representation that automatically satisfies both asymptotic boundary conditions:

\[ F(x)=\sigma(g(x)) =\frac{1}{1+e^{-g(x)}}. \]

Its derivative is

\[ F'(x)=F(x)(1-F(x))g'(x). \]

Therefore, we only need to ensure

\[ g'(x)\geq0,\qquad g(\pm\infty)=\pm\infty. \]

For example, we could construct

\[ g_n(x)=c+\varepsilon x+ \int_0^x\left(\sum_{k=0}^na_k\phi_k(s)\right)^2ds, \]

where \(\varepsilon>0\).

This guarantees a valid, strictly increasing CDF for arbitrary coefficients.

It also transforms the asymptotic behavior into potentially simpler expressions. For instance, Gaussian tails correspond to approximately quadratic log-odds, whereas exponential tails correspond to approximately linear log-odds.

### **5. Application to inverse CDF sampling**

Perhaps the most useful extension is to approximate the inverse CDF directly.

Let

\[ H(u)=\phi(F^{-1}(u)). \]

Then \(H\) is itself a monotone function on \([0,1]\), with

\[ H(0)=0,\qquad H(1)=1. \]

We can use exactly the same constrained polynomial representation:

\[ H_n(u)=\sum_{k=0}^na_kB_{k,n}(u). \]

Sampling then becomes

\[ \boxed{ X_n=\phi^{-1}\left( \sum_{k=0}^na_kB_{k,n}(U) \right),\qquad U\sim\mathcal U(0,1). } \]

No numerical integration, root finding or rejection sampling is required at sampling time.

This is particularly attractive because it separates the computationally expensive approximation construction from cheap repeated sampling. Accuracy in the extreme tails still requires care, since \(\phi^{-1}\) amplifies errors near the endpoints.
### **1. Error amplification near the boundaries**

Suppose we approximate the compactified quantile function by

\[ H_n(u)=H(u)+\delta(u). \]

The resulting quantile error is approximately

\[ \begin{aligned} Q_n(u)-Q(u) &=\phi^{-1}(H(u)+\delta(u))-\phi^{-1}(H(u))\\ &\approx\frac{\delta(u)}{\phi'(Q(u))}. \end{aligned} \]

Since \(\phi'(x)\to0\) as \(x\to\pm\infty\), the error amplification becomes unbounded.

For example, with the arctangent transformation,

\[ \phi^{-1}(v)=\tan\left(\pi(v-\tfrac12)\right), \]

we have

\[ \frac{d\phi^{-1}}{dv} =\frac{\pi}{\sin^2(\pi v)} \sim\frac{1}{\pi v^2},\qquad v\to0. \]

Even a very accurate approximation of \(H\) can therefore produce a poor approximation of \(Q\).
Different transformations have substantially different conditioning.

| Transformation    | Inverse derivative as \(v\to0\) |
| ----------------- | ------------------------------- |
| Arctangent        | \(O(v^{-2})\)                   |
| Algebraic sigmoid | \(O(v^{-3/2})\)                 |
| Logistic          | \(O(v^{-1})\)                   |
| Gaussian CDF      | \(O(v^{-1}/\sqrt{\log(1/v)})\)  |
### **2. Floating-point instability**

Consider the upper tail. Even if we compute

\[ H_n(u)=1-10^{-18}, \]

in double precision this rounds to exactly \(1\). Consequently,

\[ \phi^{-1}(H_n(u))=+\infty. \]

We can avoid much of this problem by evaluating the complementary function directly.

For Bernstein polynomials, since the basis forms a partition of unity,

\[ 1-H_n(u)= \sum_{k=0}^{n}(1-a_k)B_{k,n}(u). \]

This is numerically preferable to subtracting \(H_n(u)\) from \(1\).

For the arctangent transformation, we can then evaluate

\[ Q_n(u)= \begin{cases} -\cot(\pi H_n(u)),&u\leq 1/2,\\ \cot(\pi(1-H_n(u))),&u>1/2. \end{cases} \]

Here the complementary quantity is computed directly from its own expansion.

This avoids catastrophic cancellation, although it does not eliminate the underlying approximation error amplification.

### **3. Factor out the asymptotic behavior**

I think this is the most promising modification of the original construction.

Instead of approximating \(H(u)\) directly, represent it near zero as

\[ H(u)=u^\alpha R(u), \]

where \(R(u)\) is bounded, positive, and sufficiently smooth.

Similarly, near one,

\[ 1-H(u)=(1-u)^\beta S(u). \]

We approximate \(R\) and \(S\), rather than \(H\) itself.

For example, suppose

\[ R_n(u)=R(u)(1+\varepsilon(u)). \]

Then

\[ H_n(u)=H(u)(1+\varepsilon(u)). \]

For the arctangent transformation,

\[ Q(u)\sim-\frac{1}{\pi H(u)}. \]

Consequently,

\[ \frac{Q_n(u)}{Q(u)} \sim\frac{1}{1+\varepsilon(u)}, \]

and therefore

\[ \boxed{ \frac{Q_n(u)-Q(u)}{Q(u)} \approx-\varepsilon(u). } \]

The relative error no longer diverges as \(u\to0\).

We have effectively separated the singular part of the quantile function from the regular part that we approximate.

### **4. A globally monotone representation with factored tails**

We can incorporate this idea directly into a single representation:

\[ \boxed{ H_n(u)= \frac{u^\alpha A_n(u)} {u^\alpha A_n(u)+(1-u)^\beta B_n(u)} } \]

where \(A_n,B_n\) are strictly positive functions and \(\alpha,\beta>0\).

This automatically gives

\[ H_n(0)=0,\qquad H_n(1)=1, \]

and the desired asymptotic behavior:

\[ H_n(u)\sim\frac{A_n(0)}{B_n(0)}u^\alpha, \]

\[ 1-H_n(u)\sim \frac{B_n(1)}{A_n(1)}(1-u)^\beta. \]

Monotonicity can be enforced through the log-odds:

\[ \log\frac{H_n(u)}{1-H_n(u)} = \alpha\log u-\beta\log(1-u)+g_n(u), \]

where

\[ g_n(u)=\log\frac{A_n(u)}{B_n(u)}. \]

The exact monotonicity condition is

\[ \boxed{ g_n'(u)+\frac{\alpha}{u} +\frac{\beta}{1-u}\geq0. } \]

This is a relatively convenient constraint. In particular, the asymptotic terms themselves provide a positive contribution to the derivative, allowing \(g_n\) to be nonmonotone.

### **5. We could eliminate compactification entirely**

An even more direct approach is to expand the quantile function around a known reference quantile:

\[ Q_n(u)=Q_0(u)+\sum_{k=0}^{n}a_k\psi_k(u). \]

For example, using a logistic reference,

\[ Q_n(u)= a\log u-b\log(1-u)+P_n(u). \]

This automatically has infinite support for positive \(a,b\), and monotonicity requires only

\[ \frac{a}{u}+\frac{b}{1-u}+P_n'(u)\geq0. \]

No inverse transformation is necessary.

For power-law tails, we could instead use

\[ Q_n(u)= -\frac{a}{u^\alpha} +\frac{b}{(1-u)^\beta} +P_n(u). \]

These representations can be particularly efficient when the leading asymptotic behavior is known and the remaining residual is smooth and bounded.
### **1. Spherical coordinates and conditional CDFs**

Consider a probability density on the unit sphere,

\[ p(\mathbf x),\qquad \mathbf x\in S^2. \]

Instead of conventional spherical coordinates \((\theta,\varphi)\), use

\[ z=\cos\theta,\qquad \varphi\in[0,2\pi). \]

Then

\[ \mathbf x(z,\varphi)= \begin{pmatrix} \sqrt{1-z^2}\cos\varphi\\ \sqrt{1-z^2}\sin\varphi\\ z \end{pmatrix}. \]

The advantage is that the surface measure becomes simply

\[ dS=dz\,d\varphi. \]

Equal-area spherical coordinates transform integration over the sphere into integration over a rectangle.

We can now define a marginal CDF:

\[ F_z(z)=\int_{-1}^{z}\int_0^{2\pi} p(s,\varphi)\,d\varphi\,ds, \]

and a conditional CDF:

\[ F_{\varphi|z}(\varphi|z)= \frac{\int_0^\varphi p(z,t)\,dt} {\int_0^{2\pi}p(z,t)\,dt}. \]

Sampling becomes

\[ \begin{aligned} z&=F_z^{-1}(U_1),\\ \varphi&=F_{\varphi|z}^{-1}(U_2|z). \end{aligned} \]

This is known as the **inverse Rosenblatt transformation**.

Both inverse CDFs can be approximated using the monotone Bernstein representation we discussed earlier.

Unlike on the real line, their outputs are bounded, so there is no unbounded amplification from an inverse compactification.

### **2. Multidimensional monotone polynomial expansion**

We can represent both inverse CDFs directly:

\[ z_n(u)=2\sum_{i=0}^{n}a_iB_{i,n}(u)-1, \]

\[ \varphi_n(z,v)=2\pi \sum_{i=0}^{m}\sum_{j=0}^{n} b_{ij}B_{i,m}\left(\frac{z+1}{2}\right) B_{j,n}(v). \]

The constraints are simply

\[ 0=a_0\leq\cdots\leq a_n=1, \]

\[ 0=b_{i,0}\leq\cdots\leq b_{i,n}=1. \]

Since Bernstein basis functions are nonnegative, the conditional quantile is monotone in \(v\) for every \(z\).

This gives a globally valid sampling representation with a finite number of coefficients.

However, there are still coordinate singularities at the poles and an artificial seam at \(\varphi=0\). These do not invalidate sampling, but they can reduce approximation efficiency.

### **3. Spherical harmonics as a natural basis**

Instead of approximating the CDF, we could approximate the density using a basis native to the sphere:

\[ p_L(\mathbf x)= \sum_{\ell=0}^{L}\sum_{m=-\ell}^{\ell} a_{\ell m}Y_{\ell m}(\mathbf x). \]

Degree 0

Degree 1

Degree 2

The problem is that truncation does not preserve positivity. We can fix this by representing the square root of the density:

\[ \boxed{ p_L(\mathbf x)= \frac{ \left|\sum_{\ell,m}a_{\ell m}Y_{\ell m}(\mathbf x)\right|^2 }{ \sum_{\ell,m}|a_{\ell m}|^2 }. } \]

Due to orthonormality, the normalization constant is available exactly.

This representation provides:

- Guaranteed nonnegativity.
    
- Exact normalization at every truncation.
    
- No artificial coordinate seams in the density.
    
- Increasing approximation capacity with expansion order.
    
- Analytically computable marginal and conditional integrals in suitable coordinates.
    

In particular, integrating over the azimuth eliminates all nonzero azimuthal Fourier modes. After expanding the squared representation, the marginal density in \(z\) becomes a polynomial, and its CDF can be integrated exactly.

Sampling still requires inversion, but no numerical quadrature is necessary.

### **4. A coordinate-free generalization of inverse CDF**

There is an even more fundamental generalization: **optimal transport on manifolds**.

In one dimension, the inverse CDF is precisely the monotone transport map from a uniform distribution to a target distribution.

On a sphere, we can seek a map

\[ T:S^2\to S^2 \]

such that

\[ T_\#\mu_{\mathrm{uniform}}=\mu_p. \]

The analogue of monotonicity is cyclic monotonicity with respect to an appropriate transport cost, such as squared geodesic distance.

For an appropriate optimal transport potential \(\psi\), the map can be expressed as

\[ T(\mathbf x)= \operatorname{Exp}_{\mathbf x} \left(\nabla_{S^2}\psi(\mathbf x)\right). \]

We could then approximate the potential itself using spherical harmonics:

\[ \psi_L(\mathbf x)= \sum_{\ell,m}a_{\ell m}Y_{\ell m}(\mathbf x). \]

This is arguably the closest intrinsic analogue of the inverse CDF expansion. However, arbitrary truncation does not guarantee invertibility or optimal-transport monotonicity. Additional constraints would be necessary.

### **5. Generalization to arbitrary domains**

|Domain|Natural representation|
|---|---|
|Real line \(\mathbb R\)|Asymptotic quantile expansion|
|Bounded interval|Monotone polynomials|
|Circle \(S^1\)|Periodic monotone transport|
|Sphere \(S^2\)|Spherical harmonics and spherical transport|
|Torus \(\mathbb T^d\)|Fourier expansion and periodic transport|
|Euclidean space \(\mathbb R^d\)|Triangular or optimal transport maps|
|General compact manifold|Laplace–Beltrami eigenfunctions|

In fact, the squared-density representation generalizes to any domain equipped with an orthonormal basis:

\[ p_N(x)= \frac{\left|\sum_{k=0}^{N}a_k\phi_k(x)\right|^2} {\sum_{k=0}^{N}|a_k|^2}. \]

This provides a universal way to approximate probability distributions while preserving their defining properties at every truncation.
## General sampling domains
The examples we considered so far were working on the real line and sampling real distributions. But some distributions are defined over domains with significantly different geometry, like spheres or torus, etc.

In one dimension, the inverse CDF is precisely the monotone transport map from a uniform distribution to a target distribution. Then for other spaces we can similarly define their sampling as transport from a uniform distribution, or their easy to sample equivalent.


https://www.pbr-book.org/4ed/Sampling_Algorithms/The_Alias_Method
https://www.pbr-book.org/4ed/Sampling_and_Reconstruction/Sampling_Theory

sampling corresponding gibbs distribution with temp approaching 0.
[score (log derivative) based sampling](https://chatgpt.com/c/6b0d5f8d-4080-83ed-a006-3df1ed3874cc)
[distribution decomposition](https://chatgpt.com/c/6afb19a7-a554-83ed-bef5-1b9504204e49?no_universal_links=1)
[moment generating function (MFG)](https://chatgpt.com/c/6afb5a92-e0bc-83eb-8fc5-c6074520fc83?no_universal_links=1)

asymmetric proposals metropolis sampling
hamiltonian monte carlo
langevin sampling
sampling
https://blog.demofox.org/2022/03/02/sampling-importance-resampling/
https://eheitzresearch.wordpress.com/792-2/
https://eheitzresearch.wordpress.com/749-2/
https://graphics.cs.utah.edu/research/projects/gris/
https://graphics.cs.utah.edu/research/projects/virtual-blue-noise-lighting/
https://graphics.cs.utah.edu/research/projects/ray-tracing-hw-adaptive-lod/
https://graphics.cs.utah.edu/research/projects/area-restir/
https://www.cemyuksel.com/research/
https://lovaeye.com/blogs/reservoir-sampling
Horvitz–Thompson estimation
# Integral Estimation
https://blog.demofox.org/2018/06/12/monte-carlo-integration-explanation-in-1d/

Lets consider the problem of computing integrals over some domain:
$$I=\int_\Omega f(x)\,dx$$
This can be viewed as expectation of integrand value:
$$\mathbb E[f(X)]=\int_\Omega f(x)\,dx$$
We can approximate it with a sample average:
$$\mathbb E[\hat I_N]=\frac{1}{N}\sum_{i=1}^{N}f(X_i)$$
where each $X_i \sim U(\Omega)$. This is the basis of Monte-Carlo estimation.

For such an estimate, its error is defined as:
$$ \operatorname{MSE}(\hat I_N) =\underbrace{\operatorname{Var}(\hat I_N)}_{\text{variance}} +\underbrace{(\mathbb E[\hat I_N]-I)^2}_{\text{bias}^2} $$
This is a form of standard bias-variance tradeoff - while bias quantifies the _average_ difference to be expected between an estimator and an underlying parameter, an estimator based on a finite sample can additionally be expected to differ from the parameter due to the randomness in the sample. That means an estimator that minimizes the bias will not necessarily minimize the mean square error, we only observe one specific estimate that may be arbitrarily noisy. Its actual error captures both error due to noise of the individual estimates and due to the estimator itself being inaccurate on average.

We call an estimator unbiased if $\mathbb E[\hat I_N]=I$. Meaning on average it gives exact result. Then problem of improving individual estimate's accuracy is reduced to lowering variance of each estimate. 

Generally as $N\to \infty$, variance reduces proportionally: 
$$\operatorname{Var}(\hat I_N)=\frac {\sigma}{N}$$

The MSE might not be the actual metric we want to optimize. If we are uniformly sensitive to errors in the estimate, we might want to improve MAE instead. For these cases median-unbiased estimators would give the optimal result. There is one that interpolates between the two as well. For distributions maximum likelihood is used instead, which is essentially minimizing KL-divergence. Generally, for any specific error metric, we might derive an optimal unbiased estimator through Statistical decision theory. 

## Statistical error reduction
We can also reduce error by reusing the samples/estimating mean more cleverly.
https://chatgpt.com/c/6b0b0a43-2fa8-83ed-80a4-948630ab9c4a
https://chatgpt.com/c/6b0d0e37-d690-83eb-a7ff-a4a79b5fb343
## Biased estimators
https://chatgpt.com/c/6b085b61-ca94-83eb-868c-2c6ef32e936e
Biased estimators are generally not guaranteed to converge in expectation, as follows from definition. To recover unbiasedness, we would need to estimate the bias and adjust for it. 

Instead we might weaken our requirements and simply require so called consistency:
$$ \hat I_N \xrightarrow[N\to\infty]{P}I $$
Meaning for any fixed $\varepsilon>0$, once $N>\varepsilon$:
$$ P(|\hat I_N-I|>\varepsilon)\to0$$
Often a biased estimator can have much smaller variance while still being consistent, which makes them quite appealing.

More concretely, biased estimators basically introduce an approximation at some point, but dont account for the error it introduces. That error then becomes non-zero bias, even if the rest is unbiased.

Standard rasterization based rendering can be considered a form of biased estimation. Then hybrid rendering is the accounting for the bias, which eventually gives us much better results.

## Russian roulette with a control variate
Multi fidelity mc

It is also sometimes called randomize debiasing. In statistics, the underlying weighting mechanism is known as the Horvitz–Thompson estimator.

Suppose we have an expensive integrand $f(x)$ and a cheap approximation $g(x)$.
Define
$$\widehat f(x)=g(x)+\frac{B}{q(x)}(f(x)-g(x)), $$
where $$B\sim\operatorname{Bernoulli}(q(x)). $$
Conditioned on $x$
 $$\mathbb E_B[\widehat f(x)]=f(x), $$
 $$\operatorname{Var}_B[\widehat f(x)] =\frac{1-q(x)}{q(x)}(f(x)-g(x))^2. $$
Ordinary Russian roulette is simply the special case $g(x)=0$.

Suppose we want to minimize variance under a fixed computational budget.

Let:
- $c(x)$ be the additional cost of evaluating $f(x)$.
- $r(x)=f(x)-g(x)$ be the approximation residual.
- $C$ be the expected additional computational budget.

We obtain the constrained optimization problem
$$ \min_q\int \frac{r(x)^2}{q(x)}\,dx $$
subject to
$$\int q(x)c(x)\,dx=C. $$
Introducing a Lagrange multiplier:
$$\mathcal L(q)= \int \left[ \frac{r(x)^2}{q(x)} +\lambda q(x)c(x) \right]dx. $$
Differentiating with respect to $q(x)$:
$$-\frac{r(x)^2}{q(x)^2} +\lambda c(x)=0. $$
Therefore,
$$\boxed{ q^*(x)=\min\left( 1,\frac{|f(x)-g(x)|}{\sqrt{\lambda c(x)}} \right) } $$
The optimal acceptance probability is proportional to the **absolute approximation error divided by the square root of evaluation cost**.

Of course, evaluating the residual defeats the purpose of the method. Instead, given some cheaply available information $z$, we estimate its conditional second moment:
$$m_2(z)=\mathbb E[(f-g)^2\mid z]. $$
The optimal rule becomes
$$\boxed{ q^*(z)=\min\left( 1,\sqrt{\frac{m_2(z)}{\lambda c(z)}} \right). } $$
In other words, acceptance should be proportional to the predicted RMSE of the approximation, not its mean error.

This quantity can itself be learned progressively from accepted evaluations.
## Importance Sampling


[adaptive importance sampling](https://www.semanticscholar.org/paper/Consensus-based-rare-event-estimation-Althaus-Papaioannou/7ebc5bc2da5d0f9c4f52e1f27ee68753ce516100)
https://www.semanticscholar.org/paper/Importance-Sampling-Optimization-with-Laplace-Dragomir-Portier/c80d58d2d46b239a23d58f252e35831a5e795242
https://www.semanticscholar.org/paper/Stein-Boltzmann-Sampling%3A-A-Variational-Approach-Serr%C3%A9-Kalogeratos/70c211d3a150a2ee3e7b8f759381f99ff4247a23

[generalized cdf sampling, transport maps, importance sampling](https://chatgpt.com/c/6b0c507d-3a14-83eb-a7f3-54ea7f6dea37)
Importance Sampling: https://ameye.dev/notes/sampling-the-hemisphere/
https://www.reddit.com/r/GraphicsProgramming/s/lw9OdJUSkF
https://arxiv.org/pdf/1707.08358
https://advances.realtimerendering.com/s2018/s2018_real_time_correct_soft_shadows.pdf

importance sampling advances
https://arxiv.org/pdf/2102.05407
https://math.arizona.edu/~tgk/mc/book_chap6.pdf
https://developer.nvidia.com/gpugems/gpugems3/part-iii-rendering/chapter-20-gpu-based-importance-sampling
https://jcgt.org/published/0014/01/08/paper.pdf
https://dl.acm.org/doi/abs/10.1145/1015706.1015750
https://arxiv.org/html/2504.05562v1
https://www.researchgate.net/publication/252576633_Fast_Filtering_and_Tone_Mapping_using_Importance_sampling
https://github.com/electronicarts/importance-sampled-FAST-noise

## Control variates
https://www.semanticscholar.org/paper/Combining-analytic-direct-illumination-and-shadows-Heitz-Hill/94d843c99a9ab01cc45d1de42f51518ef5659703
![[Pasted image 20261206192152.png]]
![[Pasted image 20261206193550.png]]
ratio estimator.
total variation to estimate noise?

It becomes much more interesting if the proposal is a mixture:

\[ p(x)=\sum_{j=1}^K w_jp_j(x). \]

Instead of using the entire proposal as a single control variate, we can use its individual components:

\[ g(x)=\sum_{j=1}^K\alpha_jp_j(x). \]

Since every component is normalized,

\[ \int g(x)\,dx=\sum_j\alpha_j. \]

Our estimator becomes

\[ \boxed{ \hat I= \sum_j\alpha_j+ \frac1N\sum_{i=1}^N \frac{f(X_i)-\sum_j\alpha_jp_j(X_i)} {\sum_jw_jp_j(X_i)} } \]

This no longer degenerates unless \(\alpha_j\) is proportional to \(w_j\).
The same representation now serves two independent purposes:

- \(w_j\) determines where we sample.
    
- \(\alpha_j\) determines how we approximate the integrand.
**multiple importance sampling with control variates**
## Resampled Importance Sampling (RIS)

RIS enables *unbiased* estimation and sample generation from a non-negative target function $\hat p$ with an unknown normalization factor $\int_\Omega \hat p(y)\,\mathrm{d}y$. It does so by rewriting the standard Monte Carlo estimator from Equation (3) as

$$
\frac{1}{N}\sum_{i=1}^{N}
\frac{f(x_i)}{\hat p(x_i)}
\left(\int_\Omega \hat p(y)\,\mathrm{d}y\right).
\tag{4}
$$

The normalization factor is estimated by generating $M \geq 1$ candidate samples $\mathbf{y}=\{y_1,\ldots,y_M\}$ from a source PDF $q$ that may be suboptimal but easy to sample from (e.g., $q\not\propto\hat p$), yielding

$$
\frac{1}{N}\sum_{i=1}^{N}
\frac{f(x_i)}{\hat p(x_i)}
\left(
\frac{1}{M}\sum_{j=1}^{M}
\frac{\hat p(y_j)}{q(y_j)}
\right).
\tag{5}
$$

The samples $\mathbf{x}=\{x_1,\ldots,x_N\}$ in turn are selected by randomly choosing an index $j\in\{1,\ldots,M\}$, $N$ times, from the candidate pool $\mathbf{y}$ with discrete probabilities:

$$
\mathbb{P}(j\mid\mathbf{y})
=
\frac{w(y_j)}{\sum_{k=1}^{M}w(y_k)}.
\tag{6}
$$

Here the *resampling weight* $w$ for each candidate $y_j$ is given by

$$
w(y_j)=\frac{1}{M}\hat p(y_j)W(y_j),
\tag{7}
$$

where $W:=1/q(y_j)$ is called the *(unbiased) contribution weight* for $y_j$. The selected samples $x_i$ are likewise given contribution weights

$$
\widehat W(x_i)
:=
\frac{1}{\hat p(x_i)}
\left(\sum_{j=1}^{M}w(y_j)\right),
\tag{8}
$$

that assume the role of a reciprocal PDF, though these weights are only unbiased estimates for elements of the resampled set $\mathbf{x}$. This is because the parenthesized term for the normalization factor of $\hat p$ is itself an estimator that has variance. Each $x_i\in\mathbf{x}$ is also distributed only approximately in proportion to $\hat p$ (i.e., $\hat p$ is sampled perfectly only in the limit as $M\to\infty$). Since we resample *with replacement*, the set $\mathbf{x}$ can contain duplicate samples, which reflects that samples are selected in proportion to $\hat p$. With this setup, Talbot [2005] shows that the RIS estimator

$$
\widehat I_{\mathrm{RIS}}
:=
\frac{1}{N}\sum_{i=1}^{N}
f(x_i)\widehat W(x_i),
\tag{9}
$$

is unbiased as long as $\hat p$ and $q$ are non-zero on the support of $f$, i.e.,

$$
\mathbb{E}[\widehat I_{\mathrm{RIS}}]
=
\int_\Omega f(x)\,\mathrm{d}x.
\tag{10}
$$
### Combining with Multiple Importance Sampling (MIS)

There are often several reasonable sampling strategies available in rendering, e.g., BSDF or light sampling. MIS [Veach and Guibas 1995b] allows multiple strategies to be combined robustly within RIS [Talbot 2005]. When each candidate $y_j$ has its own source PDF $q_j$, then MIS weights generalize the parenthesized term in Equation (5) with

$$
\sum_{j=1}^{M}
m_j(y_j)\frac{\hat p(y_j)}{q_j(y_j)}.
\tag{11}
$$

Here, $m_j\geq 0$ is the MIS weight for the $j$th sampling technique. These weights must form a partition of unity, i.e., $\sum_{j=1}^{M}m_j(y)=1$. A common choice is the *balance heuristic*

$$
m_j(y)=\frac{q_j(y)}{\sum_{k=1}^{M}q_k(y)}
$$

[Veach and Guibas 1995b]. With MIS, the resampling weight in Equation (7) becomes:

$$
w(y_j)=m_j(y_j)\hat p(y_j)W(y_j),
\qquad
\text{where}\quad
W(y_j)=\frac{1}{q_j(y_j)}.
\tag{12}
$$

Notice we recover $m_j=1/M$ when source PDFs are the same for each sample $y_j$. MIS weights play an important role in ReSTIR—beyond reducing noise in the resampling weights, they also remove bias when the supports of the source and target distributions do not match integrand $f$’s support (see Section 4 in Bitterli et al. [2020] and Section 5 in Lin et al. [2022] for further details).

In practice, using RIS with the balance heuristic is costly, as all sampling strategies (i.e., the source PDFs) must be evaluated for each candidate sample $y_j$. Bitterli [2022, Chapter 9.1.3] provides a similarly robust but more efficient heuristic called *Pairwise MIS*, which only requires $O(M)$ PDF evaluations over the entire candidate pool. We use pairwise MIS when the number of sampling strategies $M$ is greater than 2 (e.g., during spatial resampling in ReSTIR; see Section 2.4); otherwise we use the balance heuristic.

## 2.2 Generalized Resampled Importance Sampling (GRIS)

So far we assumed the resampling inputs $y_j\sim q_j$ share a common integration domain $\Omega$ with integrand $f$. This assumption may no longer hold when reusing spatially or temporally across an image (as in ReSTIR), and depends on the integral formulation used for the rendering equation. For instance, ReSTIR applied to global illumination [Ouyang et al. 2021; Lin et al. 2022] generates samples from PDFs with respect to solid angle. Reuse across pixels therefore requires a change of integration domain, necessitating a correction term in the resampling weights [Ouyang et al. 2021, Equation (11)]. ReSTIR for direct lighting [Bitterli et al. 2020] instead integrates over the surface of all lights, ensuring $\Omega$ is fixed across samples.

Recent work by Lin et al. [2022] generalizes RIS to use candidate samples $y_j$ originating from different domains $\Omega_j$. It achieves this via *shift mapping*, i.e., a bijective transformation of samples from one pixel to corresponding samples on another pixel [Lehtinen et al. 2013]. In particular, if $\Omega$ denotes the domain of integration for $f$, and $S_j:\Omega_j\to\Omega$ are shifts that map $y_j\in\Omega_j$ to the modified sample $y_j'\in\Omega$, then the resampling weight for $y_j$ becomes

$$
w(y_j)
=
m_j(y_j')\hat p(y_j')W(y_j)
\cdot
\left|
\frac{\partial y_j'}{\partial y_j}
\right|,
\tag{13}
$$

where the Jacobian determinant $\left|\partial y_j'/\partial y_j\right|$ accounts for the change of integration domain from $\Omega_j$ to $\Omega$. (Jacobians also appear in MIS weights $m_j$; see Appendix B). The rest of the RIS procedure in Section 2.1 remains unchanged—substituting these resampling weights to Equation (8) provides the contribution weight for the selected $y_j'$.

Various shift mappings have been proposed to maximize the similarity between $y_j'$ and $y_j$ such that $\left|\partial y_j'/\partial y_j\right|\approx 1$ [Hua et al. 2019, Section 3]. We describe the shift mappings we use in Section 4.

### Algorithm 1: Weighted reservoir sampling ($N=1$)

**Class:** `Reservoir`

1. $x\leftarrow\varnothing$ — output sample
2. $w_{\mathrm{sum}}\leftarrow 0$ — sum of resampling weights
3. $M\leftarrow 0$ — number of samples seen so far
4. $\widehat W\leftarrow 0$ — contribution weight (set in Algorithm 2)

**Function:** $\operatorname{update}(y,w)$

1. $w_{\mathrm{sum}}\leftarrow w_{\mathrm{sum}}+w$
2. $M\leftarrow M+1$
3. **if** $\operatorname{rand}()<w/w_{\mathrm{sum}}$ **then**
   - $x\leftarrow y$

## 2.3 Weighted Reservoir Sampling (WRS)

WRS [Chao 1982] facilitates efficient RIS implementations using a single pass over elements in a stream $\{y_1,\ldots,y_M\}$ to select a random sample. As in Section 2.1, each stream element has an associated resampling weight $w$. The basic idea is to process the stream one element at a time, and to select—from the $m<M$ elements processed so far—a sample $y_j$ with probability

$$
\frac{w(y_j)}{\sum_{k=1}^{m}w(y_k)}.
$$

The next stream element $y_{m+1}$ then replaces $y_j$ with probability

$$
\frac{w(y_{m+1})}{\sum_{k=1}^{m+1}w(y_k)}.
$$

The stream length $M$ need not be known ahead of time, and WRS can be used to select $N>1$ samples if needed [Wyman 2021, Chapter 22.6].

WRS reduces the storage needed for resampling to $O(N)$. A lightweight data structure called a *reservoir* is typically used to process the stream and store the selected samples, the stream length $M$ and the weight sum $\sum_{j=1}^{M}w(y_j)$; see Algorithm 1.

## 2.4 Reservoir-based Spatiotemporal Resampling

ReSTIR applies RIS and WRS in a *chained* fashion within and across pixels of an image. The first key idea is to approximately importance sample multiple terms in the rendering equation’s integrand through a per-pixel target function $\hat p$. The second is to reuse samples from neighboring pixels to exploit the similarity between their target functions. The algorithm performs four steps every frame:

1. *(Initial resampling)* Select $N$ samples from a candidate pool of $M$ samples at each pixel. Equations (12) and (8) provide the resampling and contribution weights for the candidate and selected samples respectively. A reservoir stores the selected samples and their *estimated* contribution weights.
2. *(Temporal resampling)* Use Algorithm 2 to reuse samples across two corresponding pixels in consecutive frames $t$ and $t-1$. The resampling weight for each sample is computed using the contribution weight already stored in its reservoir.
3. *(Spatial resampling)* For each pixel, select $K$ random reservoirs from a small spatial neighborhood and merge them into the pixel’s reservoir. This is similar to Algorithm 2 and can be repeated multiple times; for reference see Bitterli et al. [2020, Algorithm 4] and Ouyang et al. [2021, Algorithm 2].
4. *(Final shading)* Use Equation (9) to compute each pixel’s color.

### Algorithm 2: Combining two reservoirs for temporal reuse ($N=1$)

**Input:** Reservoirs $r_i$ and $r_j$ for pixels $i$ and $j$ from frames $t$ and $t-1$ (respectively), and a cap for the sample count in $r_j$.

**Output:** A combined reservoir $s$ for frame $t$.

**Function:** $\operatorname{combineTemporalReservoirs}(i,j,r_i,r_j,M_{\mathrm{cap}})$

1. *Cap confidence weight for $r_j$.*
2. $r_j.M\leftarrow\min(r_j.M,M_{\mathrm{cap}})$
3. *Compute resampling weight for sample in $r_i$.*
4. $x_i\leftarrow r_i.x$
5. $m_i\leftarrow\operatorname{computeMis}(x_i,\hat p_i,r_i.M,\hat p_j,r_j.M)$ — Equation (31)
6. $w_i\leftarrow m_i\cdot\hat p_i(x_i)\cdot r_i.\widehat W$ — Equation (12)
7. *Shift sample in $r_j$ to pixel $i$ and compute its resampling weight.*
8. $x_j',\left|\partial x_j'/\partial x_j\right|\leftarrow\operatorname{shiftMap}(r_j.x,j,i)$ — Section 4
9. $m_j\leftarrow\operatorname{computeMis}(x_j',\hat p_j,r_j.M,\hat p_i,r_i.M)$ — Equation (32)
10. $w_j\leftarrow m_j\cdot\hat p_i(x_j')\cdot r_j.\widehat W\cdot\left|\partial x_j'/\partial x_j\right|$ — Equation (13)
11. *Combine weighted samples into a single reservoir.*
12. Create reservoir $s$.
13. $s.\operatorname{update}(x_i,w_i)$
14. $s.\operatorname{update}(x_j',w_j)$
15. $s.M\leftarrow r_i.M+r_j.M$
16. $s.\widehat W\leftarrow\frac{1}{\hat p_i(s.x)}s.w_{\mathrm{sum}}$ — Equation (8)
17. **return** $s$

Spatiotemporal reuse gives each pixel access to a large population of samples from its local neighborhood. As a result, ReSTIR quickly finds samples that make large contributions to pixels, using MIS weights and shift mappings to ensure unbiased estimation within the pixel where samples are reused. Nonetheless, gains from sharing samples are not indefinite, and correlation artifacts may arise from undersampling, imperfect shift mappings, and wrongly set parameters. For instance, performing multiple rounds of spatial resampling with too small a pixel radius can lead to blotchy artifacts. This happens when RIS identifies too few samples to effectively importance sample the integrand, e.g., due to difficult-to-sample lighting. Likewise, inadequately designed shift mappings may introduce geometric singularities into a sample’s resampling weight via the Jacobian determinant, causing the sample to be widely reused.

During temporal resampling, one must cap the stream length $M$ of a temporally reused sample (Algorithm 2, line 3) to guarantee convergence—not doing so results in convergence to a wrong result [Lin et al. 2022, Section 6.4]. Unfortunately, the ideal $M_{\mathrm{cap}}$ cannot always be determined in a scene-agnostic way—small caps inadequately utilize the temporal history and result in higher variance (Lin et al. [2022, Figure 9]), while large caps increase correlation. In particular, increasing $M_{\mathrm{cap}}$ decreases the relative weight and hence selection probability of newly proposed samples, while artificially inflating a reservoir sample’s importance. As a result, an outlier reservoir sample’s estimated contribution weight must first decay to match a pixel’s actual value. Unfortunately, the outlier may be spread between neighboring pixels before it is replaced. This can lead to visible correlation artifacts and sample impoverishment over multiple frames (see Figure 4). We use the Metropolis-Hastings algorithm, described next, to address these issues in ReSTIR.

> **Figure 4.** Parameters for ReSTIR sample reuse can be difficult to set in a scene agnostic way. For instance, a small $M_{\mathrm{cap}}$ inadequately exploits prior samples, leading to noise (left), while a large $M_{\mathrm{cap}}$ value introduces correlations (right). Our approach offers greater leeway in setting parameter values that trade noise for correlation (see Figures 11 and 12).
>
> Shown values: $M_{\mathrm{cap}}=5,20,50$; RMSE: $0.1432,0.1185,0.0964$, respectively. Left to right: more noise → more correlation artifacts.

## 2.5 Metropolis–Hastings (MH)

Like RIS, the MH [Metropolis et al. 1953; Hastings 1970] algorithm generates a set of samples distributed proportionally to a non-negative and possibly unnormalized target function $\hat p$. While RIS uses resampling to achieve this goal, MH instead constructs a *Markov chain* that has a stationary distribution proportional to $\hat p$. In more detail, given an initial sample $x^0\in\Omega$, MH incrementally constructs a sequence of random samples $x^0,x^1,x^2,\ldots$ as follows:

1. For $k\geq 0$, generate a candidate sample $z^k$ by applying a random *mutation* to the current sample $x^k$ in the chain, i.e., sample $z^k$ from a *proposal density* $T(x^k\to z^k)$.
2. Compute an acceptance probability for the candidate $z^k$:

$$
a(x^k\to z^k)
:=
\min\left(
1,
\frac{
\hat p(z^k)T(z^k\to x^k)
}{
\hat p(x^k)T(x^k\to z^k)
}
\right).
\tag{14}
$$

3. Set $x^{k+1}=z^k$ with probability $a$; otherwise set $x^{k+1}=x^k$.

The acceptance probability $a(x^k\to z^k)$ ensures that samples are distributed proportional to the target function $\hat p$. The *detailed balance* condition guarantees the existence of the Markov chain’s stationary distribution by requiring the transition density between any two sample values to be equal:

$$
\begin{aligned}
&\hat p(x^k)T(x^k\to z^k)a(x^k\to z^k)
\\
&\qquad=
\hat p(z^k)T(z^k\to x^k)a(z^k\to x^k).
\end{aligned}
\tag{15}
$$

To generate the correct distribution from all inputs, Markov chains must be *ergodic*. This can be guaranteed easily with mutations that always propose candidate samples over the entire support of $\hat p$, i.e., $T(x^k\to z^k)>0$ for all $x^k$ and $z^k$ where $\hat p(x^k)>0$ and $\hat p(z^k)>0$. Even with this constraint, there is still much freedom in choosing mutation strategies—Section 4 describes the strategies we use.

Unlike RIS, MH does not estimate the value of integrals. It does however produce valid samples from its target function which can be used by a secondary estimator such as RIS for estimation (Section 3).

> **Figure 5.** Our approach introduces Metropolis-Hastings mutations as an additional block into the larger ReSTIR algorithm for spatiotemporal sample reuse. Samples are mutated within each pixel after temporal resampling (Algorithm 2) to mitigate correlation artifacts and sample impoverishment.

### Eliminating start-up bias

MH assumes the initial sample $x^0$ is generated with probability density proportional to $\hat p$; using a sample not from this distribution results in *start-up bias*. A typical solution runs the Markov chain for several iterations until the initial state is “forgotten”, i.e., discarding several early samples generated by MH. Sadly, the length of this *burn-in* period is tricky to determine as it depends on the initial sample value and its actual distribution.

Veach [1998, Chapter 11.3.1] instead proposed resampling $x^0$ from $M$ candidate samples $\mathbf{y}=\{y_1,\ldots,y_M\}$ generated using an easy-to-sample source PDF (much like Section 2.1). Equations (6) and (7) then provide the discrete probabilities and resampling weights (respectively) needed to select a candidate, i.e., $x^0=y_j$ for some $j\in\{1,\ldots,M\}$. Contributions of mutated samples initialized from $x^0$ are weighted by Equation (8) to guarantee unbiasedness. Our mutations likewise leverage ReSTIR’s built-in resampling to avoid start-up bias.


# ReSTIR
this whole scheme is basically a way to sample from much larger effective sample size, than if we were sampling directly right?

from what i understood, we want to integrate f_{x, t}(w) iteratively over time. Regular montecarlo simply samples uniformly w_i and averages. Importance sampling uses a proposal q instead, and weights each sample by it, effectively averaging f(w)/q(w). If q=f, then we would have ideal proposal, and thats what we want to sample from. Multiple importance sampling samples from q as from a mixture of multiple proposals. Resampling keeps around multiple samples from q and either draws a completely new sample, or samples one from this set according to their weights. Reservoir sampling draws a sample from a stream of unknown size with one element at a time, instead of collecting all elements and sampling from their list, and it does so basically with survival probability proportional to already seen item count.

The method basically combines all of them so that as t increments, for every x we would have high effective sample size (items seen in the stream) while storing only a few samples for the next iteration and using neighboring x and t positions to importance resample them together with heuristic base proposals. 

For each pixel $x$ at a single frame $t$, we want to estimate

$$ I_{x,t}=\int_\Omega f_{x,t}(\omega)\,d\omega $$
The main inputs are:

| Input                     | Mathematical form                  | Description                                                                          |
| ------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------ |
| Integrand                 | $f_{x,t}(\omega)$                  | The scene setup at every time step                                                   |
| Proposal density          | $q_{x,t}(\omega)$                  | The initial sampling probabilities                                                   |
| Proposal sampler          | $\omega_i\sim q_{x,t}$             | Generates candidate samples                                                          |
| Target importance         | $\hat p_{x,t}(\omega)\geq0$        | Target proposal distribution. Hard to sample directly, but easy to evaluate exactly. |
| Temporal reservoir        | $R_{x,t-1}$                        | Previous-frame reuse candidates                                                      |
| Spatial reservoirs        | $R_{y,t}$, $y\in N(x)$             | Neighboring reuse candidates                                                         |
| Spatiotemporal reservoirs | $R_{y,t'}$, $y\in N(x)$, $t'\le t$ | Spatiotemporal reuse candidates                                                      |


antithetic sampling

Quasi-Monte Carlo. Choose points that cover the integration domain systematically rather than independently. For sufficiently regular functions, randomized QMC can achieve substantially better rates than ordinary Monte Carlo, and deterministic QMC has error bounds approaching \(O(N^{-1})\) for certain function classes.

Higher-order quadrature. If the function is smooth, polynomial or spectral approximations can converge much faster, sometimes exponentially in the approximation order for analytic functions.

Multilevel Monte Carlo. Construct increasingly accurate approximations \(f_\ell\) and estimate differences between levels. These differences become progressively smaller, allowing fewer samples on expensive levels.
Also population monte carlo and [sequential monte carlo](https://www.stats.ox.ac.uk/~doucet/doucet_defreitas_gordon_smcbookintro.pdf). 
optimal MIS?

https://blog.demofox.org/2020/06/04/a-link-between-russian-roulette-and-rejection-sampling-importance-sampling/
https://blog.demofox.org/2020/11/25/multiple-importance-sampling-in-1d/
https://blog.demofox.org/2018/06/12/monte-carlo-integration-explanation-in-1d/
https://blog.demofox.org/2019/05/25/generating-random-numbers-from-a-specific-distribution-with-the-metropolis-algorithm-mcmc/
https://blog.demofox.org/2020/07/11/interpolating-data-over-arbitrary-shapes-with-laplaces-equation-and-walk-on-spheres/
https://blog.demofox.org/2022/03/02/sampling-importance-resampling/
https://blog.demofox.org/2022/03/01/picking-fairly-from-a-list-of-unknown-size-with-reservoir-sampling/
https://blog.demofox.org/2023/04/07/random-sampling-experiments-avoid-the-sides/

control variates
https://www.semanticscholar.org/paper/Residual-path-integrals-for-re%E2%80%90rendering-Xu-Li/2641e97ae83d4e155bacc71792a836af2302e234
https://www.semanticscholar.org/paper/Imperfect-Image-Space-Control-Variates-for-Monte-Yang-Moon/3304c54cabfe68cd8fff7c35d8f671e70a4e4f6d
https://www.semanticscholar.org/paper/Spatio-Temporal-Control-Variates-with-ReSTIR-for-Shi-Wu/15cb5dce6fbcd76302af4b314e4c3d72a920bab8


spatiotemporal upsampling/restir
https://www.researchgate.net/publication/220792188_Spatio-temporal_upsampling_on_the_GPU
https://github.com/lukedan/ReSTIR-Vulkan?tab=readme-ov-file
https://research.nvidia.com/labs/prl/sawhney2024decorrelating/restirmcmc2024.pdf?utm_source=chatgpt.com
https://research.nvidia.com/sites/default/files/pubs/2020-07_Spatiotemporal-reservoir-resampling/ReSTIR.pdf
https://github.com/jacquespillet/SVGF?tab=readme-ov-file
https://www.cg.tuwien.ac.at/sites/default/files/course/4411/attachments/08_next%20event%20estimation.pdf
https://d1qx31qr3h6wln.cloudfront.net/publications/siga21_volumeReSTIR.pdf
https://www.semanticscholar.org/paper/Ghost-ReSTIR%3A-Volumetric-Resampling-with-Ghost-in-Zhang-Lin/61fa4a9aab1b771d28be2de40b78da87792c6fc0
https://cescg.org/wp-content/uploads/2018/04/Dundr-Progressive-Spatiotemporal-Variance-Guided-Filtering-2.pdf
https://www.semanticscholar.org/paper/Area-ReSTIR%3A-Resampling-for-Real-Time-Defocus-and-Zhang-Lin/a25ea55a8d9a12202dd1d07e209c5b04779a6911
https://www.semanticscholar.org/paper/Generalized-resampled-importance-sampling-Lin-Kettunen/a1b654e7fb62aa329409392313d9bb6f77700bb3
https://www.semanticscholar.org/paper/Multi-Layer-Reservoir-Splatting-for-Temporal-Reuse-Hong-Zhang/6b6a3793942f824b2613336ef29f54c226a3d723
https://www.semanticscholar.org/paper/Blue-Noise-Dithering-for-Reservoir-Based-Importance-Shi-Xu/ffbe9f12a32a13a942c063c9b3476058d5ba128f
https://www.semanticscholar.org/paper/Reservoir-Splatting-for-Temporal-Path-Resampling-Liu-Lin/069a441e1a1e0774b313641b8db43523c220bb6e
https://www.semanticscholar.org/paper/Efficient-Visibility-Reuse-for-Real-time-ReSTIR-Tokuyoshi/1a0da168da4a3e63a2316bbd3abd4e38bf92d617
https://www.semanticscholar.org/paper/ReSTIR-PT-with-MCMC-Decoupled-Shading-Lee-Chang/ddfa0a20c099f00063dfc459e3fce524484276c6
https://www.semanticscholar.org/paper/Guided-Lens-Sampling-for-Efficient-Monte-Carlo-Huang-Zheng/8b18cc9c18878257c32e4f826e8b1dd3a8b1a276
https://www.semanticscholar.org/paper/Real-Time-Level-of-Detail-rendering-with-ReSTIR-Wang-Kettunen/b233fe57bd97ae16ce75640339be8edd361d5b7f
https://www.semanticscholar.org/paper/Efficient-Caustics-Rendering-via-Spatial-and-Path-Xu-Wang/8b43c0c44dedf6b708d059c601894fee55a57d5a
https://www.semanticscholar.org/paper/Spatial-and-Temporal-Resampling-for-Interactive-Dav-Karsakov/1932521865048821c0dfe9c34b4e9ab714f4bf0e
https://www.semanticscholar.org/paper/ReSTIR-PT-Enhanced%3A-Algorithmic-Advances-for-Faster-Lin-Kettunen/ce50617e11dfac0469f993576ffc9bba421b938f
https://www.semanticscholar.org/paper/Histogram-Stratification-for-Spatio-Temporal-Sala%C3%BCn-B%C3%A1lint/dcb727251fc646732518d642cc77472c4af3793d
https://www.semanticscholar.org/paper/Spatio-Temporal-Control-Variates-with-ReSTIR-for-Shi-Wu/15cb5dce6fbcd76302af4b314e4c3d72a920bab8
https://www.semanticscholar.org/paper/Sample-Space-Partitioning-and-Spatiotemporal-for-Hong-Duan/d78d0482a9b26367485d308261349da846caaaa5
https://www.semanticscholar.org/paper/Decorrelating-ReSTIR-Samplers-via-MCMC-Mutations-Sawhney-Lin/969acfe8a6838042c96d59cb18fc2a2161d1bad4
https://www.semanticscholar.org/paper/ReSTIR-BDPT%3A-Bidirectional-ReSTIR-Path-Tracing-with-Hedstrom-Kettunen/5474557db7e97b4048de256f40aeaf613dfa55e5
https://www.semanticscholar.org/paper/Reservoir-Splatting-for-Temporal-Path-Resampling-Liu-Lin/069a441e1a1e0774b313641b8db43523c220bb6e
https://www.semanticscholar.org/paper/ReSTIR-Subsurface-Scattering-for-Real-Time-Path-Werner-Sch%C3%BC%C3%9Fler/c103186a00c8b10c5584949023ad770f3bb52bcc
https://www.semanticscholar.org/paper/Multi-Layer-Reservoir-Splatting-for-Temporal-Reuse-Hong-Zhang/6b6a3793942f824b2613336ef29f54c226a3d723?citedSort=relevance&citedPage=3
https://research.nvidia.com/labs/prl/sawhney2024decorrelating/restirmcmc2024.pdf?utm_source=chatgpt.com

https://pbr-book.org/3ed-2018/Monte_Carlo_Integration/Metropolis_Sampling
https://pbr-book.org/3ed-2018/Monte_Carlo_Integration/Bias
https://pbr-book.org/4ed/Monte_Carlo_Integration/Improving_Efficiency#eq:splitting-candidate-integral
https://www.semanticscholar.org/paper/Practical-approach-to-the-fast-Monte-Carlo-Gruzdev-Frolov/255f93658617156c20f54cb9f0dc6b4b8c84dcb6


https://blog.demofox.org/2025/08/03/toroidally-progressive-stratified-sampling-in-1d/

we can iteratively do stratified sampling as follows:
1. Take random sample on the whole domain
2. split in half the domain
3. take random sample on the domain that doesnt have a sample
4. repeat from step 2 for one random half set as the whole domain
i think this can also be extended to arbitrary distributions, not just uniform.

delta/ratio tracking/estimation https://chatgpt.com/c/6b09e4e3-174c-83eb-954e-30b2a3c8fec8

higher order variance reduction https://chatgpt.com/c/6b0988ce-9504-83ed-adee-7aae9263c994

