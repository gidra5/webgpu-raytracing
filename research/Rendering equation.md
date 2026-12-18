https://perso.crans.org/sylvainrey/Biblio%20Physique/Physique/Optique/%5BMax%20Born%5D%20Principles%20of%20Optics%20-%20Electromagnetic%20Theory%20of%20Propagation%2C%20Interference%20and%20Diffraction%20of%20Light.pdf?utm_source=chatgpt.com

https://www.reddit.com/r/GraphicsProgramming/s/a1ErgWWrw3

To describe visual appearance of the scene we have to first define ground rules - what are we actually trying to simulate. Any rendered scene is characterized by scattering events, that happen on the way between a light source and camera sensor. Thus we need to consider when scattering happens and what happens during and in-between scattering.

This process can be view in multiple different perspectives:
* An integral over all paths from source to sensor
* A differential equation considering change of radiosity at a point.
* An explicit equation considering radiosity at a point incoming from a particular direction or surface patch.
* Wave equation capturing wave-optics effects like diffraction.

Each formulation is suitable to a different rendering problem domain, thus a combination of such formulations if usually required for closed form solutions and efficient evaluation.

When it is known a function depends on more arguments than shown, assume it is explicitly passed through.

Ideally we want to be able, at least in theory, to evaluate such wave-optical effects, [like](https://imadr.me/pbr/): 
- Reflection / Refraction / Transmission (Ray Optics)
- Diffraction (Wave Optics)
- Interference
- Polarization (EM Optics)
- Dispersion
- Fluorescence (Quantum Optics)
- Phosphorescence
# Radiative Transfer Equation
https://www.youtube.com/watch?v=FS8NotZ3diY
https://en.wikipedia.org/wiki/Radiative_transfer
https://math.stanford.edu/~papanico/pubftp/TRANSPORT.pdf
https://habr.com/ru/articles/958088/
https://www.pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/The_Equation_of_Transfer
https://d38rqfq1h7iukm.cloudfront.net/media/papers/Jakob2010Radiative.pdf
https://hal.science/hal-00002848/file/RTVI_OC_Revised.pdf
https://arxiv.org/pdf/2001.10050
https://arxiv.org/pdf/2401.09511
https://arxiv.org/pdf/1412.4371

The process raytracing simulates is based on Radiative Transfer Equation (RTE). 
Let's consider a radiosity along fragment of the ray $x(s)$. From energy conservation we have that the change in radiance is equal to the energy source input and scattered radiance minus absorbed fraction of current radiance:
$$\partial_sL=L_e+\sigma_sS-\sigma_aL$$
Where
* $\partial_sL$ is the change in radiance along the ray.
* $L_e$ is the emission of radiance in direction of the ray.
* $S$ is the change in radiance due to scattering.
* $\sigma_{a}$, $\sigma_{s}$, $\sigma_{t}=\sigma_{a}+\sigma_{s}$ are the absorption, scattering, and extinction coefficients along the ray respectively.
We can split scattering term into in-scattering and out-scattering. Since the in-scattering at one point is part of out-scattering at the other, the coefficient for both of these terms is $\sigma_s$. We can think of it as the in-scattered energy completely replacing the out-scattered, keeping the overall flow of energy due to scattering zero. 
The out-scattering is proportional to the current radiance, which gives us:
$$S=S_{in}-L$$
With this we can group out-scattered and absorbed radiance into an extinction term:
$$\partial_sL=L_e+\sigma_s(S_{in}-L)-\sigma_aL=L_e+\sigma_sS_{in}-(\sigma_a+\sigma_s)L=L_e+\sigma_sS_{in}-\sigma_tL$$
Where $\sigma_{t}=\sigma_{a}+\sigma_{s}$ is the extinction coefficients along the ray.
The in-scattering term can be expressed as an integral over all incoming radiance:
$$S_{in}=\intop\nolimits_{S} p\left(s_{i}\to s\right)L\left(s_{i}\right)\mathrm{d}s_{i}$$
The function $p$ is often called phase function, and it describes what portion the incoming light from a particular direction is scattered into the current one. The $p$ must obey normalization constraint:
$$\intop\nolimits_{S}p\left(s_{i}\to s\right)\mathrm{d}s_{i}=1$$
Note that the integral is over phase-space state, and not just over all directions. That encompasses that scattering is happening not only in directions, but also in wavelength, polarization. 
## RTE Integral form
Solving RTE in terms of the ray parametrization we get the integral form:
$$L\left(s\right)=\int_{0}^{\infty}e^{-\intop\nolimits_0^{t}\sigma_{t}\left(x_{u}\right)\mathrm{d}u} [L_e+\sigma_sS_{in}]( x_t)\mathrm{d}t$$

First, lets introduce the [transmittance](https://www.pbr-book.org/4ed/Volume_Scattering/Transmittance) $T\left(x\to x_{t}\right)$ function defined by:
$$T\left(x\to x_{t}\right)=e^{-\intop\nolimits_0^{t}\sigma_{t}\left(x_{u}\right)\mathrm{d}u}$$
Which yields a bit simpler form:
$$L\left(s\right)=\int_{0}^{\infty}T\left(x\to x_{t}\right) [L_e+\sigma_sS_{in}]( x_t)\mathrm{d}t$$
We can split it at discontinuities (surface boundary) to get a form suitable to evaluation in complex scenes:
$$L\left(x\right)=T\left(x\to x_{surf}\right)L_{surf}( x_{surf})+\int_{0}^{t_{surf}}T\left(x\to x_{t}\right)[L_e+\sigma_sS_{in}]( x_t)\mathrm{d}t$$
Where $\boldsymbol x_{surf}$ and $\boldsymbol x_{t}$ are shorthand for $x_{t}=x(s+t)$ and $x_{surf}=x(s+t_{surf})$, and $L_{surf}$ is the radiance at the surface. $t_{surf}$ is the boundary condition for the surface hit of a ray and entirely depends on the actual scene.
## Transmittance
The transmittance also satisfies some properties such as:
$$T(x\to x)=1$$
$$T(x\to z)=T(x\to y)T(y\to z)$$
$$T(x\to z)=T(z\to x)$$
## Surface term
The $L_{surf}$ term is the one expressed in a standard rendering equation. But it is usually simplified to only consider reflected light. The exact form is as follows:
$$L_{surf}\left(x\right)=L_{e}+\sigma_{r}\intop\nolimits_{\Omega}p_{surf}(x_{i} \to x)L(x_{i})\mathrm{d}x_{i}$$
Where
* $L_e$ the emitted radiance in the direction $x$
* $p_{surf}$ is the surface's phase function.
* $\sigma_{r}\in[0,1]$ is the surface scattering factor.

The $p_{surf}(x_{i}\to x)$ must also obey the same normalization constraint, as the regular phase function.

![[Pasted image 20261206163422.png]]
The $\Omega$ here basically defines all the points that contribute radiance, but we can express them in two ways:
1. Direction $\omega \in S^2$ of where we look, until the next surface
2. Point $x' \in A$ on some surface that is visible from current point, where we want to look

These have different jacobian terms. The first one only has cosine term:
$$L_{surf}\left(x\right)=L_{e}+\sigma_{r}\intop\nolimits_{S^2}p_{surf}(x, \omega)L(x_{hit},\omega)\mathrm{d}\omega$$
, while second one additionally has distance terms and visibility terms.
$$L_{surf}\left(x\right)=L_{e}+\sigma_{r}\intop\nolimits_{S^2}p_{surf}(y\to x)L(y,\omega)G(x,y)V(x,y)\mathrm{d}y$$
$$ G(x,y)= \frac{|\cos\theta_x\cos\theta_y|} {\|x-y\|^2}. $$
First one is best suited to diffuse terms, second one for zero measure objects sampling

## Path integral
We may further collapse recursive integral form above into a [path integral](https://graphics.stanford.edu/papers/veach_thesis/thesis.pdf):
$$
L=\int_Pf(\bar x)d\mu(\bar x)
$$
Where:
* $P$ is the space of all paths between sensor and light source
* $\bar x$ is a single path
* $f(\bar x)$ is path throughput
* and $\mu$ is the path measure that encodes different differential terms.

The path throughput is calculated based on the intermediate nodes:
$$
f(\bar x)=\sum_{i=0}^{k-1} L_e(x_i\to x_{i+1})\left[
\prod_{j=i}^{k-1}T_v(x_j\to x_{j+1})f_{j+1}
\right]T_v(x_{k-1}\to x_k)$$
$$T_v(x_i\to x_j)=G(x_i\to x_j)T(x_i\to x_j)$$
$$L_e(x_i\to x_j)=\int_{x_i}^{x_j} L_e(x)T(x\to x_j)dx$$
Where $f_j$ is the interaction function corresponding to the scattering at $x_j$ and $G$ is the geometry term encoding cosine attenuation factors.

The path integral also can be [generalized](https://ssteinberg.xyz/2025wt/2025_wave_tracing_low_res.pdf) to describe region-to-region light transport by making $x_i$ represent phase-space regions.
## Reciprocity
[Helmholtz principle](https://en.wikipedia.org/wiki/Helmholtz_reciprocity) states that rays following the same path in opposite directions experience the same events, which is often called the reciprocity constraint. This allows us to choose which way do we measure light - from camera to source or the other way around.
There are only two functions that depend both on incoming and outgoing light directions - $p(\omega_{i}\to\omega)$ and $f(\omega\to\omega_{i})$. Thus we impose additional constraints on these functions:
$$\sigma_s(\omega_i)p\left(\omega_{i}\to\omega\right)=\sigma_s(\omega)p\left(\omega\to\omega_{i}\right)$$
$$\sigma_r(\omega_i)f\left(\omega_{i}\to\omega\right)=\sigma_r(\omega)f\left(\omega\to\omega_{i}\right)$$
## Ray path and state
The ray $x(s)$ in is defined by polarization, light speed and frequency, besides the regular position and direction. It's path is constrained by refractive index and spacetime metric/curvature. Direction, speed and frequency can be combined into a wave-vector. If we also introduce uncertainty, position and wave-vector also gain variance.
All of these parameters' evolution depend on each other, which means the ray's path is inherently defined by all of them, basically tracing in the whole phase space, not only in regular space.
### Electromagnetism
it is described by two vector fields $E$ and $H$ for electric and magnetic fields respectively.
They are dependent and described by Maxwell's equations:
$$\nabla\cdot E=\frac \rho {\varepsilon_0}$$
$$\nabla\cdot B=0$$
$$\nabla \times E=-\partial_t B$$
$$\nabla \times B=\mu_0(J+\varepsilon_0\partial_tE)$$
$\rho$ the [electric charge density](https://en.wikipedia.org/wiki/Electric_charge_density "Electric charge density") and $J$ the [current density](https://en.wikipedia.org/wiki/Current_density "Current density"). $\varepsilon_0$ is the [vacuum permittivity](https://en.wikipedia.org/wiki/Vacuum_permittivity "Vacuum permittivity") and $\mu_0$ the [vacuum permeability](https://en.wikipedia.org/wiki/Vacuum_permeability "Vacuum permeability").
Current density has a [continuity relation](https://en.wikipedia.org/wiki/Current_density#Continuity_equation) as well:
$$\nabla \cdot J=-\partial_t\rho$$
We can describe all of the equations above with [geometric algebra notation](https://habr.com/ru/articles/958088/). 
At the core of geometric algebra is geometric product:
$$ab=a\cdot b + a\times b$$
Where dot and cross products are now called inner and outer products.
Scalars and vectors are generalized to multivectors, expressed in terms of basis vectors:
$$v=a+(v_1e_1+v_2e_2+v_3e_3)+(b_1e_1e_2+b_2e_2e_3+b_3e_3e_1)+ce_1e_2e_3$$
First term is called a scalar, second in a vector, third is a bivector, and fourth is trivector. Last two represent oriented areas and volumes respectively. It is also a secret to interpreting 3d rotations as quaternions intuitively.

First define electromagnetic field $F$ as a bivector:
$$F=E+icB$$
Where $icB$ becomes a bivector with $i=e_1e_2e_3$.
We can also collect sources of electric field into a single multivector:
$$\bar J=c\rho +J=\rho v$$
And now Maxwell's equations can be compactly written as:
$$\nabla F=\frac 1 {\varepsilon_0c} \bar J$$
We can express it as a wave equation by taking one more gradient:
$$\nabla^2 F=\frac 1 {\varepsilon_0c} \nabla \bar J$$
Spacetime has Minkowski metric, which means $\nabla^2$ is exactly the Laplacian that would define a wave equation:
$$\nabla^2=\nabla_x^2-\partial_t^2$$
And with this we get vector field wave equation. But since current must be conserved, we also get equality $\nabla \cdot \bar J=0$, which means we can reduce RHS to outer product part:
$$\nabla^2 F=\frac 1 {\varepsilon_0c} \nabla\times \bar J$$
Now, we can also introduce a potential field, such that its gradient is exactly $F$:
$$F=\nabla \times A$$
Substituting in the original equation this gives us:
$$\nabla (\nabla \times A)=\nabla^2 A-\nabla(\nabla\cdot A)=\frac 1 {\varepsilon_0c} \bar J$$
Notice that this equation is invariant under so called gauge transformations:
$$A'= A+\nabla B$$
$$F'=\nabla \times A'=\nabla \times A+\nabla \times \nabla B=\nabla \times A=F$$
Since partial derivatives commute, $\nabla \times \nabla B$ vanishes.
Thus $A$ is unique up to some scalar field $B$, and we can choose $B$ such that it eliminates the $\nabla(\nabla\cdot A)$ in the equation above:
$$\nabla(\nabla\cdot (A+\nabla B))=0$$
$$\nabla\cdot (A+\nabla B)=\nabla\cdot A+\nabla\cdot \nabla B=0$$
$$\nabla\cdot \nabla B=\nabla^2 B-\nabla\times \nabla B=\nabla^2 B=-\nabla\cdot A$$
For equations of the form $\nabla^2 B=f$ we can always find a solution as long as $\int f(x) dx$ is finite:
$$B=\int G(x,x')f(x')dx'$$
Where $G$ is [the Green's function](https://en.wikipedia.org/wiki/Green%27s_function). The particular solution for our case does not matter, since dependence on $B$ vanishes anyway.
So we can always impose $\nabla\cdot A=0$ to "fix" the potential's base level and eliminate redundant term, leaving pure wave equation:
$$\nabla^2 A=\frac 1 {\varepsilon_0c} \bar J$$
Vector potentials $A$ are a bit easier to grasp, since it is a regular vector, and not a bivector.
#### Lorentz force
The Maxwell's equations are not enough to describe dynamics of the EM field, since the source term depends on charge distribution, which can change due to EM field itself. Thus we need to introduce [Lorentz force law](https://en.wikipedia.org/wiki/Spacetime_algebra#Maxwell's_equation):
$$m\dot v=qF\cdot v$$
Since all electrons are identical, we can express the charge and mass densities through number density:
$$\rho=q_en,\ \rho_m=m_en$$
And now Lorentz law can be expressed as force density:
$$\rho_m\dot v=\rho F\cdot v=F\cdot \bar J$$
#### Macroscopic equations
The Maxwell equations assume vacuum, where speed of light and other quantities can be assumed constant. But in a medium the effective values of these constants may change. To account for that They are extended to so called macroscopic equations, that additionally model microscopic interactions as ensemble average, integrated into the equations as magnetization $M$ and polarization $P$. They are, in simple cases, proportional to transformed EM fields, and their coefficients define the speed of light in that medium, as well as index of refraction.
https://chatgpt.com/c/6910ddc3-47b0-8333-b107-7efe680b95b0
### Polarization
https://en.wikipedia.org/wiki/Polarization_(waves)

We can express any vector field as a continuum of plane waves:
$$F(x)=\int\hat F(k)e^{-ik\cdot x}dk$$
Where $\hat F$ is amplitude and polarization of a particular plane wave with wavevector $k$. By substituting it into Maxwell's equation we get a constraint on $k$ and $\hat F$:
$$ik\hat F=-\frac 1 {\varepsilon_0c}\hat J$$
Which defines a plane in which oscillations happen, that makes angle proportional to the transformed source term.

We can describe a polarization state in this plane with two values, each containing a phase and amplitude. Complex numbers give a natural way of encoding the state as a 2D complex vector:
$$\hat F=s=\left[
A_xe^{i\varphi_x}\atop
A_ye^{i\varphi_y}
\right]=\left[
a_x+ib_x\atop
a_y+ib_y
\right]=a+ib$$
In that plane we can arbitrarily choose an orthogonal basis, that will be used to describe polarization state. The polarization states along each basis are considered basis polarizations. In principle any two orthogonal polarization states can be chosen as the basis. These satisfy the following constraint:
$$\left<s_1, s_2\right>=\bar{s}_{1x}s_{2x}+\bar{s}_{1y}s_{2y}=0$$
Thus the basis can be chosen to simplify the particular computations.

The wave may also be unpolarized, which means that no single polarization can be distinguished in the ray. In that case we can describe it with statistical values describing variations and correlations in polarization state over time. It can be described with coherence matrix, averaged over time:
$$J=s\bar{s}^T=\left[
s_x\bar{s}_x\ s_x\bar{s}_y\atop
s_y\bar{s}_x\ s_y\bar{s}_y
\right]$$
Equivalently, we can represent this matrix as 4 parameters called Stokes vector:
$$S=\left[\array{J_{11}+J_{22} \cr J_{11}-J_{22}\cr J_{12}+J_{21}\cr i(J_{12}-J_{21})}\right]$$
This representation allows for easier visualization and computations. Additionally, the $S_1$ parameter represents total intensity of the ray, which is convenient for rendering.

The light may also be partially polarized, with a fraction of purely polarized light $p$. The other fraction is unpolarized light, that is described by the average coherence matrix. We may assume that unpolarized light has absolutely no correlations, which makes $S_{1,2,3}=0$, and allows us to split the stokes vector into polarized and unpolarized parts. Otherwise we need 3 more values describing which fractions of each parameter belong to unpolarized matrix' parameters. Or we can literally track two such vectors.

One useful basis is based on the plane of incidence, which is the plane defined by incoming propagation direction and surface normal. The term that is parallel to the plane is called *p-like*, and the perpendicular one is *s-like*. Refracted and reflected amount of polarized light from Fresnel equations are defined in terms of this basis.
### Index of Refraction
Any material's optical response is fundamentally described by an index of refraction (IoR), which is a complex number $\eta(x, \omega, \lambda)=n+ik$ encoding both refraction ratio $n$ and extinction coefficient $k$. The real and complex parts are not independent, they follow [Kramers–Kronig relations](https://en.wikipedia.org/wiki/Kramers%E2%80%93Kronig_relations), since it is the result of a physical process, which makes it a [linear response function](https://en.wikipedia.org/wiki/Linear_response_function). That also means we can derive imaginary part from real, and vice versa. The absorption coefficient used in RTE can be expressed in terms of $k$:
https://en.wikipedia.org/wiki/Refractive_index#Complex_refractive_index
$$\sigma_a=\frac{4\pi k}{\lambda}$$
It is not unphysical if we also include explicit surface reemission, as long as we scale it down proportional to absorption coefficient. That way, whatever reemission happens due to volumetric absorption, it is not double counted.

IoR is [related](https://en.wikipedia.org/wiki/Refractive_index#Relative_permittivity_and_permeability) to a physical measures called electric permittivity and permeability:
$$\eta=\sqrt {\varepsilon\mu}$$
For non-magnetic materials $\mu$ can be ignored, simplifying relation to:
$$\eta=\sqrt {\varepsilon}$$
Since light is an electromagnetic wave, it directly interacts with electrons in the material. When there are free electrons, like in conductors, they absorb the wave and create current, which then dissipates into heat or gets reemitted. Thus, materials that absorb light are called conductors, and non-absorbing ones are dielectrics.

Permittivity, just like IoR, is a complex number, generally modeled as follows:
$$\varepsilon=\varepsilon'-i\sigma\lambda\kappa$$
Where $\sigma$ is conductivity, and $\kappa$ is a [constant](https://en.wikipedia.org/wiki/Relative_permittivity#Lossy_medium) depending on speed of light and permeability.

Following [Drude-Lorentz model](https://www.mdpi.com/2076-3417/11/21/9902), we can also describe permittivity as follows:
$$
\varepsilon=1-\frac {f_0\omega_p^2}{\omega(1-i\Gamma_0)}+\sum\frac {f_i\omega_p^2}{\omega_i^2-\omega^2-i\omega\Gamma_i}=1-\frac {f_0\omega_p^2\lambda}{2\pi-i2\pi\Gamma_0}+\sum\frac {f_i\omega_p^2\lambda^2}{(\omega_i\lambda)^2-i2\pi\lambda\Gamma_i-4\pi^2}
$$
Where $\Gamma_i$ is the damping constant related to the electron collision frequency, $f_i$ is the free-electron oscillator strength, $\omega_p$ is the plasma frequency, $\omega_i$ are the oscillation frequencies of the bound electrons.
We can compress all constants into single coefficients, and get the following relation in terms of wavelength:
$$\varepsilon=1-f_0\lambda+\sum\frac {f_i}{\lambda-\gamma_i}-\frac {f_i}{\lambda-i\Gamma_i}$$
That showcases that at large wavelengths permittivity is dominated by a linear term, but requires inverse proportional corrections at smaller values.

Fermat's principle - light travels shortest-time path

https://perso.crans.org/sylvainrey/Biblio%20Physique/Physique/Optique/%5BMax%20Born%5D%20Principles%20of%20Optics%20-%20Electromagnetic%20Theory%20of%20Propagation%2C%20Interference%20and%20Diffraction%20of%20Light.pdf?utm_source=chatgpt.com
### Birefringence
https://en.wikipedia.org/wiki/Birefringence
https://en.wikipedia.org/wiki/Huygens_principle_of_double_refraction
https://www.ijfcc.org/papers/150-K00012.pdf
https://dc.etsu.edu/cgi/viewcontent.cgi?article=1436&context=honors
Dependance of refractive index on direction of the ray and its polarization.
### General relativity
https://docs.google.com/document/d/1Ueo_gLj2LiP7dUPGt_-ERMB3dszPQkrqaGAIKRV7omc/edit?tab=t.0

Gr describes relation between energy and space curvature.
For raytracing we only need to be able to evaluate metric tensor at a sample point, which allows us to follow geodesics.

If we introduce time dependance into RTE, we can simulate effects predicted by general relativity, like lensing, phase redshifts, time dilation and stretching. We may improve even further by tracing geodesics instead of regular rays, which would allow simulation of light bending in space.

https://en.wikipedia.org/wiki/Metric_tensor
First, lets look at a notion of a metric tensor. 
Suppose that $g$ is the metric tensor. We can think of it as a parametrization for the dot product:
$$a\cdot b=g(a, b)=a^TGb$$
Which implies a few things:
1. It is a n by n matrix, where n is the number of dimensions
2. It is completely described by a matrix $G$.
3. It inherits all the properties of a dot product (bilinear, symmetric)
4. $G$ is symmetric

Note that under a coordinate transformation from $x_n$ to $x_n'$ the $G$ matrix also changes proportional to a jacobian $J$:
$$G'=J^TGJ$$
$$J=\left[\frac {\partial x_i}{\partial x_j'}\right]$$
The $G$ itself can be viewed as a collection of partial derivatives:
$$G=\left[\frac {\partial s}{\partial x_i}\cdot \frac {\partial s}{\partial x_j}\right]$$
Where $s$ is a higher dimensional parametrization of the surface. Something like $s(u,v)=[x(u,v),y(u,v),z(u,v)]$. 

(?) The dot product here corresponds to the geometry of infinitesimals, and usually assumed to be flat surface. That means if we "zoom in" close enough, it will look like a flat surface, which implies a standard dot product.

https://en.wikipedia.org/wiki/Einstein_field_equations
Einstein's field equations:
$$R_{\mu\nu}-\frac 1 2 Rg_{\mu\nu}+\Lambda g_{\mu\nu}=\kappa T_{\mu\nu}$$
$$R=g^{\mu\nu}R_{\mu\nu}$$
$$R_{\mu\nu}=?$$
$$T_{\mu\nu}=T^{\alpha\beta}g_{\alpha\mu}g_{\beta\nu}=?$$
$$\kappa=\frac {8\pi G}{c^4}$$
Stress-energy tensor $T$, ricci curvature tensor $R$.

GR RTE:
https://arxiv.org/pdf/1612.02828
$$
\frac {dL'}{ds}(\lambda_0)-\sigma_t'(\lambda_0)L'(\lambda_0)=V'(\lambda_0)
$$
$$L'(\lambda_0)=G^3\lambda_0^3L(\lambda_0G)$$
$$V'(\lambda_0)=G^2\lambda_0^2RV(\lambda_0G)$$
$$\sigma_t'(\lambda_0)=G\lambda_0R\sigma_t(\lambda_0G)R^{-1}$$

special relativity is the general relativity with minkowski metric
minkowski metric:
$$\eta=\left[\matrix{
1& 0& 0& 0\cr
0& 1& 0& 0\cr
0& 0& 1& 0\cr
0& 0& 0& -1\cr
}
\right]$$

For rendering purposes we can "abstract away" the curvature of the spacetime in a single metric tensor $g_{ij}(x)$. The laws of physics are invariant to changes of reference frame, so we can always alight it with curvature, basically unwarping the space into a flat one.

We can derive a rotor $R$ such that it aligns some static basis with curved spacetime. Lets say we have static basis $e_i$, such that $e_i\cdot e_j=\eta_{ij}$. Then we can transform them into $e'_i=Re_i\bar R$, such that $e'_i\cdot e'_j=g_{ij}$.

Now given such a rotor, we may define so called covariant derivative:
$$R\partial \psi\bar R=\nabla (R\psi\bar R)$$
With it we can generalize all our derivations to curved spacetime. If needed, we can derive the actual operator in terms of the gradient:
$$\partial=\nabla-(\nabla R)\bar R\times$$

general relativity renderers
https://iopscience.iop.org/article/10.3847/0004-637X/820/2/105/pdf
https://github.com/hungyipu/Odyssey
https://arxiv.org/pdf/1207.4234
https://itp.uni-frankfurt.de/~hees/publ/kolkata.pdf
https://arxiv.org/pdf/astro-ph/0406401
https://arxiv.org/pdf/2304.03804
https://www.researchgate.net/publication/362968273_Skylight_a_new_code_for_general-relativistic_ray-tracing_and_radiative_transfer_in_arbitrary_space-times
https://arxiv.org/html/2507.16165v1?utm_source=chatgpt.com
https://github.com/ABHModels/raytransfer?utm_source=chatgpt.com
https://arxiv.org/pdf/2407.10431


special relativity
https://www.linkedin.com/pulse/rendering-relativity-webgl-javascript-dmitry-lavrov?utm_source=chatgpt.com
https://github.com/freemeson/specRelTrace?utm_source=chatgpt.com

### Wave equation
https://ssteinberg.xyz/2023/03/27/rtplt/
https://en.wikipedia.org/wiki/Wave_equation
https://dl.acm.org/doi/pdf/10.1145/3450626.3459791
We can also look at this as a wave propagation problem in an absorbing and emitting medium. Let's consider a function $\psi(x, t)$ in electromagnetic field, satisfying the wave equation:
$$\nabla^2\psi=S$$
It has a source $S$, describing emission. 

For the wave function $\psi$ we can define a cross-correlation function:
$$\Psi(x,\zeta)=\bar{\psi}(x-\frac \zeta 2)\psi(x+\frac \zeta 2)$$
This function encodes the wave function up to a constant phase:
$$\Psi(x,\zeta)=\Psi'(x,\zeta)\iff \psi(x)=e^{i\phi}\psi'(x)$$
Since global phase is irrelevant, we can safely ignore it and assume it is complete. We can "reconstruct" wave function given some boundary condition at a point $x_0$:
$$\Psi(x,\zeta)=\psi(x)\bar{\psi}(x-\zeta)=\psi(x)\bar\psi(x_0)$$
$$\psi(x)=\frac {\Psi(x,x_0-x)}{\bar\psi(x_0)}$$
And with it we can define a Wigner distribution function (WDF) as a Fourier transform:
$$W(x,k)=\frac 1 {(2\pi)^3}\int\Psi(x,\zeta)e^{-i\zeta\cdot k}d\zeta$$
Where a new parameter $k$ is the wave-vector.

A [wave-vector](https://en.wikipedia.org/wiki/Wave_vector) encodes a direction and a frequency of the wave at some point. We can define it as follows:
$$k=\omega\frac {2\pi\eta} {\lambda}=\omega\ 2\pi\nu\ \eta$$
Where $\omega$ is the direction of propagation, $\nu$ is the frequency, $\eta$ is the refractive index of the medium.
With that, WDF describes the direction spread of $\omega$ for a particular frequency $\nu$ at a given position $x$. We can recover the wave function $\psi$ from it up to a global phase shift, which gives a complete description of light.

We can use a gaussian WDF with [the following shape](https://ssteinberg.xyz/2025wt/2025_wave_tracing_supplemental.pdf):
$$g_{\Sigma,\rho}(x, k;x_0, k_0)=\frac 1 {\pi^3}e^{-q(x-x_0,k-k_0)}$$
$$
\begin{aligned}
q(x,k)&=(x-\rho k)^T\Sigma^{-1}(x-\rho k)+k^T\Sigma k\\
\end{aligned}$$
$$\int g(x,k)dx\ dk=1$$
Where $x_0$, $k_0$ are the mean position and wave-vector, $\Sigma$ is the initial spatial variance (symmetric positive definite) matrix of the distribution, and $\rho\ge 0$ is the correlation parameter that depends on propagation distance $z$ (initially $\rho=0$ and it grows linearly with the distance travelled). $\Sigma$ does not change on free-space propagation, but it may mutate upon lightmatter interactions.

The corresponding variances in space and wavevector are as follows:
$$\sigma_x=\frac {\rho^2} 2\Sigma^{-1}+\frac 1 2\Sigma$$
$$\sigma_k=\frac 1 2\Sigma$$

This distribution represents a *generalized ray*, which allows us to apply regular raytracing approaches, while still getting wave-optics accurate result.

We can derive a corresponding wave function for a given $g_{\Sigma,\rho}$:
$$\psi_{\Sigma,\rho}(x;x_0,k_0)=\frac {|Re(\Sigma+i\rho I)^{-1}|} {\pi^{3}}e^{q'(x-x_0,k_0)}$$
$$q'(x,k)=ik\cdot x-\frac 1 2x^T(\Sigma+i\rho I)^{-1}x$$
With that the measured intensity is computed as follows:
$$L=\int W(x,k)W_D(x,k)dx\ dk$$
Where $W_D$ is the detector's WDF.
If we assume our detectors are classical photoelectric detectors, the $\rho$ is 0. Then detector's WDF is computed as follows:
$$W_D(x,k)=\int_D \alpha(x_0) g_{\Sigma,0}(x,k;x_0)dx_0$$
Where $\alpha$ is the detection efficiency, and $D$ is the spatial extent of the detector.

Substituting into $L$ and swapping order of integration we get the following expression:
$$L=\int \alpha(x_0) \int W(x,k)g_{\Sigma,0}(x,k;x_0)dx\ dk\ dx_0$$

We can then apply the ordinary approach of measuring backwards by evolving $W_D$ under time-reversed dynamics. That approach can be characterized as *weakly local* (not a point, but a gaussian in phase space), *linear* (the "rays" do not interfere) and *complete* (fully describes wave-optics).

Consider the WDF $W_s$ of the light source. It interacts with the scene, until it reaches the detector. At that point the WDF transformed into $KW_s$ by the interaction kernel $K$ as follows:
$$KW_s(x,k)=\int K(x',k',x,k)W_s(x',k')dx'dk'$$
Where $K$ is a kernel representing the change in light distribution.

Since we want to apply this transform in reverse time, the directions change $k\to-k$, and phases get conjugated. Which means that we can express $L$ equivalently as follows:
$$L=\int \alpha(x_0) \int W(x,k)K^{-1}g_{\Sigma,0}(x,k;x_0)dx\ dk\ dx_0$$
Then we further integrate over $k_0$, $\beta$ and $\rho$.
For a given WDF $W$ and light source WDF $W_s$ we can compute measured light as follows:
$$L_s=\int W(x,k)W_s(x,k)dx\ dk=\int g_{\beta,\rho}(x,k)W_s(x,k)dx\ dk=\frac 1 {(2\pi)^3}\left|\int \psi_s(x)\bar{\psi}_{\beta,\rho}(x)dx\right|^2$$

The interaction kernels can be classified in two categories:
* Simple linear optics interactions. The same interactions that are simulated by classical raytracing following RTE.
* Diffractive interactions. These are the interactions that heavily depend on interference of the waves, such as scattering by rough surfaces.

Reflection/refraction and free-space propagation fall under simple interactions, which makes them easy to define:
$$K_{free}g_{\Sigma,\rho}(x_0, k_0)=g_{\Sigma,\rho}(x_0-\bar zk_0, k_0)=g_{\Sigma,\rho'}(x_0, k_0)$$
$$\bar z = z /|k_0|,\ \rho'=\rho+\bar z$$
$$K_{r}\{g_{\Sigma,\rho}(k_0)\}=Rg_{\Sigma,\rho}(reflect(k_0))$$
$$K_{t}\{g_{\Sigma,\rho}(k_0)\}=(1-R)g_{\Sigma,\rho}(refract(k_0))$$
Where $z$ is the propagation distance.

We can see that as ray travels in completely free space, its spatial extend increases. If we only care about some mass fraction $p$ of the distribution, we can form a cone around mean direction, that starts at mean position as an ellipse. We can define the ellipse as follows:
$$Cone=\{x|((x-x_0)^T\sigma_x(x-x_0))^{1/2}<p\}$$
$$p=\sqrt{\chi_3^2(x)}=\sqrt{F^{-1}(x/2)}$$
$$F(x)=erf(\sqrt {x})-\sqrt {\frac {4x} \pi}e^{-x}$$
We can project this ellipsis onto plane $P$ orthogonal to the wavevector and get a cross-section of the cone in terms of diameters $a$ and $b$. Given some orthonormal basis $u_x$ and $u_y$ in the plane $P$, we can define a matrix $U=[u_x, u_y]$ that would project onto the plane. The covariance matrix gets projected into plane-variance $S=U^T\Sigma U$, and by getting its eigenvalues $\lambda_1$ and $\lambda_2\ge\lambda_1$ we can compute the diameters:
$$a=p\sqrt{\lambda_1},\ b=p\sqrt{\lambda_2}$$
If we can choose $u_x$ and $u_y$ aligned with projected ellipse, eigen values are just diagonals:
$$\lambda_1=S_{xx},\ \lambda_2=S_{yy}$$
When 



With that, rays have the following state:
* Mean wave-vector + variance
* Mean position + variance
* Polarization state (Stokes vector)

In general, any interaction that happens between rays and the scene can depend on all of them. But primarily it depends on wavelength, direction and polarization.

Reflection/refraction distribution s for angular extent

With WDF we can derive RTE-like equation from a regular wave equation. Take cross-correlation function $\Psi$, lets label its two components as $\psi_{\pm}=\psi(x\pm\frac \zeta 2)$. We may use similar notation for other terms as well. Each of them satisfy corresponding wave equation:
$$\nabla_{\pm}^2\psi_{\pm}=S_{\pm}$$
Where $\nabla_{\pm}=\nabla_{x}\pm\frac 1 2\nabla_{\zeta}$ is just sum of partial derivatives.
By multiplying them with corresponding conjugates, we can get $\Psi$ function on LHS:
$$\nabla_{+}^2\Psi=S_{+}\bar\psi_{-}$$
$$\nabla_{-}^2\Psi=\psi_{+}\bar S_{-}$$
Now if we combine them into a difference of equations, we get:
$$(\nabla_{+}^2-\nabla_{-}^2)\Psi=(\nabla_{+}-\nabla_{-})(\nabla_{+}+\nabla_{-})\Psi=2\nabla_{\zeta}\nabla_{x}\Psi=S_{+}\bar\psi_{-}-\bar\psi_{+}S_{-}$$
Which is cross-correlation equivalent of the wave equation.
Now if we apply Laplace transform, we get RTE-like form:
$$2\zeta\cdot \nabla_x W=W_e-W_a$$
Where $W$ play the role of radiosity, $W_e$ is the emission term, $W_a$ is the absorption term, and $2\zeta$ is the direction term $\omega$. In the actual EM field obeying Maxwell's equation and external forces that can change the EM sources distribution, the emission and absorption terms also contain in- and out-scattering based on the values of $W$.
When describing full EM field, we also get matrices instead of regular numbers, since cross-correlation now becomes a matrix.
WDF is also related to the Stokes vectors, used for describing polarization. We can follow similar procedure to get a kind of 4x3x3 tensor, encoding polarization between electric and magnetic parts.

This transport equation can capture the diffraction through curvature or inhomogeneous refractive index, which will generate additional terms when expanded.

The WDF is usually highly oscillatory and may have negative values, which is unphysical for energy-like quantity. We can transform it with a gaussian kernel to get so called [Husimi Q function](https://en.wikipedia.org/wiki/Husimi_Q_representation):
$$Q(a)=\int W(b)e^{-2(a-b)^2}db$$
It is complete, since we can transform it back into WDF via inverse. The crucial property if this function is that it is non-negative, which makes it perfect candidate for interpretation as the energy of the field.

https://chatgpt.com/c/690e1f07-ced8-832f-8cc1-83384e59a653
https://chatgpt.com/c/690da14d-af78-832d-9ba4-bd7f82fb1094
https://chatgpt.com/c/690cb0f2-4e08-8330-b813-2bd7ced213d6
https://chatgpt.com/c/690b893c-f368-832c-9879-885ff15dd8f3
https://chatgpt.com/c/690e1f07-ced8-832f-8cc1-83384e59a653
https://chatgpt.com/c/6910ddc3-47b0-8333-b107-7efe680b95b0
### Helmholtz equation
Equivalently, we can represent wave function if frequency domain with [Helmholtz equation](https://en.wikipedia.org/wiki/Helmholtz_equation):
$$\nabla^2\widehat\psi+k^2\widehat\psi=\widehat S$$
$$\widehat\psi=\mathcal{F}_t\psi$$
$$\widehat S=\mathcal{F}_tS$$
For this wave function we can derive a [Kirchhoff integral theorem](https://en.wikipedia.org/wiki/Kirchhoff_integral_theorem):
$$\widehat\psi(x)=\frac 1 {4\pi}\int_{\partial S}\left(\widehat\psi\nabla\frac {e^{iks}} {s}\cdot n-\frac {e^{iks}} {s}\nabla \widehat\psi\cdot n\right)dx'=\frac 1 {4\pi}\int_{\partial S}\left(\widehat\psi\frac {e^{iks}(1-iks)} {s^2}\bar x\cdot n-\frac {e^{iks}} {s}\nabla \widehat\psi\cdot n\right)dx'$$
Where $s=|x-x'|$, $\bar x=\frac {x-x'} s$, and $n$ is the normal vector to the surface $S$ at $x'$.

We can also apply the [Angular Spectrum Method](https://arxiv.org/pdf/2505.13869) and derive this expression for a plane surface $z=0$, which is easy to represent via Fourier transform:
$$\widehat\psi(x,y,z)=\mathcal{F^{-1}}_{xy}(P\mathcal{F}_{xy}(\widehat\psi(x,y,0))e^{ik_zz})$$
Where $P$ encodes interference of components in case of vector field:
$$P=\left[\matrix{
1-\omega_x^2&-\omega_x\omega_y&-\omega_x\omega_z\cr
-\omega_x\omega_y&1-\omega_y^2&-\omega_y\omega_z\cr
-\omega_x\omega_z&-\omega_y\omega_z&1-\omega_z^2
}\right]$$
Otherwise it is 1.

https://www.google.com/search?q=Rayleigh%E2%80%93Sommerfeld+diffraction+formula&rlz=1C1SQJL_enUA1119UA1119&oq=Rayleigh%E2%80%93Sommerfeld+diffraction+formula&gs_lcrp=EgZjaHJvbWUyBggAEEUYOTIGCAEQRRhAMggIAhAAGBYYHjIHCAMQABjvBTIKCAQQABiABBiiBDIKCAUQABiABBiiBDIHCAYQABjvBdIBCDEwNjFqMGo3qAIAsAIA&sourceid=chrome&ie=UTF-8
https://arxiv.org/pdf/0911.3663
https://arxiv.org/pdf/2104.04772
https://www.researchgate.net/publication/269878028_Vector_Fourier_optics_of_anisotropic_materials/link/55b77edf08ae092e965718b8/download
https://journals.aps.org/prab/pdf/10.1103/PhysRevSTAB.11.012801

https://www.reddit.com/r/GraphicsProgramming/s/e2jXE4amob

## Radiance differential
https://cseweb.ucsd.edu/~ravir/diff_rendering.pdf
It is useful to also have a derivative of radiance relative to some parameter $\pi$, which could represent things like time, animation state, camera movement, light changes, position or direction of the ray, etc. 

Generally, as some parameter changes, if boundaries also depend on it, we must differentiate both the integrand and the boundaries. That complicates things, as these boundaries may represent visibility boundaries, which are much harder to evaluate. fortunately, we can differentiate RTE directly, and treat it as another quantity to transport, just with different equations. This effectively computes chain-rule with backpropagation, and can even be done in constant space.

Lets say that the radiance, besides $x$ also depends on some parameter $\pi$ (or they could coincide). Recall RTE with the auxillary parameter:
$$\begin{aligned}
L\left(x,\pi\right)&=T\left(x\to x_{surf}\right)\left(L_{e}+\sigma_{r}\intop\nolimits_{\Omega}p_{surf}(x_{i} \to x)L(x_{i}, \pi)\mathrm{d}x_{i}\right)\\&+\int_{0}^{t_{surf}}T\left(x\to x_{t}\right)[L_e+\sigma_sS_{in}]( x_t, \pi)\mathrm{d}t\end{aligned}$$
If we differentiate it we get 
$$\begin{aligned}
\partial_\pi L\left(x,\pi\right)&=\partial_\pi T\left(x\to x_{surf}\right)\left(L_{e}+\sigma_{r}\intop\nolimits_{\Omega}p_{surf}(x_{i} \to x)L(x_{i}, \pi)\mathrm{d}x_{i}\right)\\
&+T\left(x\to x_{surf}\right)\partial_\pi L_{e}\\
&+T\left(x\to x_{surf}\right)\partial_\pi \sigma_{r}\intop\nolimits_{\Omega}p_{surf}(x_{i} \to x)L(x_{i}, \pi)\mathrm{d}x_{i}\\
&+T\left(x\to x_{surf}\right)\left(\partial_\pi \sigma_{r}\intop\nolimits_{\Omega}p_{surf}(x_{i} \to x)L(x_{i}, \pi)\mathrm{d}x_{i}+\sigma_{r}\partial_\pi \intop\nolimits_{\Omega}p_{surf}(x_{i} \to x)L(x_{i}, \pi)\mathrm{d}x_{i}\right)\\
&+\partial_\pi \int_{0}^{t_{surf}}T\left(x\to x_{t}\right)[L_e+\sigma_sS_{in}]( x_t, \pi)\mathrm{d}t\end{aligned}$$
## Radiosity
We can discretize the equation by picking a discrete set of states. This lets us approximate the solution on this specific set without solving the continuous one. With discrete states the problem transforms into linear algebra from calculus, which is much more manageable, even if the dimensionality is still quite extreme. But nevertheless it allows us to use linear algebra tools to solving the equation. Then the rest of the problem becomes choosing the states themselves so that it approximates source function as well as it can.
# BSDF
https://blog.demofox.org/2020/05/25/casual-shadertoy-path-tracing-1-basic-camera-diffuse-emissive/

Bidirectional Scattering Distribution Function (BSDF) is basically the surface's phase function.
We define BSDF as the function that describes radiance transfer across a surface boundary. It describes how much light is reflected or exits from inside the object between an incoming and outgoing directions.

https://media.disneyanimation.com/uploads/production/publication_asset/48/asset/s2012_pbs_disney_brdf_notes_v3.pdf
https://blog.selfshadow.com/publications/s2015-shading-course/burley/s2015_pbs_disney_bsdf_notes.pdf

If we interpret this distribution as a measure $P_{\omega_o}(d\omega_i)$, it can be decomposed, by the Lebesgue decomposition theorem, into absolutely continuous and singular terms:
$$ P_{\omega_o} = P_{\omega_o}^{\mathrm{ac}} + P_{\omega_o}^{\mathrm{sing}} $$
where
$$ P_{\omega_o}^{\mathrm{ac}}(d\omega_i) = p(\omega_i,\omega_o)d\omega_i. $$
The singular part can be further decomposed into atomic and singular non-atomic parts:
$$ P^{\mathrm{sing}} = P^{\mathrm{atomic}} + P^{\mathrm{sc}}. $$
These can be interpreted as different physical terms:

| Component             | Physical interpretation                                                        |
| --------------------- | ------------------------------------------------------------------------------ |
| Absolutely continuous | Diffuse, glossy, rough scattering                                              |
| Atomic                | Perfect mirror, perfect refraction, ideal retroreflection                      |
| Singular non-atomic   | Scattering supported on lower-dimensional sets without individual point masses |

For example,

$$ P^{\mathrm{atomic}}_{\omega_o} = \sum_j a_j(\omega_o) \delta_{g_j(\omega_o)}. $$

The mappings $g_j$ may represent mirror reflection, Snell refraction, retroreflection or other deterministic directional transformations.

The surface integral then becomes
$$ \begin{aligned} \intop\nolimits_{S^2}p_{surf}(x_{i} \to x)L(x_{i})\mathrm{d}x_{i} ={}& \int p(\omega_i,\omega_o)L(\omega_i)d\omega_i\\ &+\sum_j a_j(\omega_o)L(g_j(\omega_o))\\ &+\int L(\omega_i)P^{\mathrm{sc}}_{\omega_o}(d\omega_i). \end{aligned} $$
This decomposition is exact and unique for a given reference measure.

It also has immediate computational significance: atomic scattering requires function evaluations, regular scattering requires angular integration, and lower-dimensional singular scattering may admit lower-dimensional integration. All of these terms are exploited in modern rendering methods one way or another to improve efficiency and visual accuracy.

The AC term can be decomposed further into isotropic and anisotropic terms. Isotropy is a symmetry under simultaneous rotation of both directions around the surface normal, so we can define isotropic term as averaging over possible rotations around it. Let $R_\alpha$ denote such a rotation. Define the isotropic projection:
 $$\boxed{ (P_{\mathrm{iso}}p)(\omega_i,\omega_o) = \frac1{2\pi} \int_0^{2\pi} p(R_\alpha\omega_i,R_\alpha\omega_o) \,d\alpha } $$
The anisotropic component is simply whats left
$$P_{\mathrm{aniso}}p=p-P_{\mathrm{iso}}p $$
We can even generalize this further using Fourier analysis of the rotation group:
$$
p=\frac1{2\pi}\sum_{m\in\mathbb Z} \int_0^{2\pi} p(R_\alpha\omega_i,R_\alpha\omega_o) e^{-im\alpha}d\alpha  $$
Instead of just isotropic and anisotropic, we now have an infinite hierarchy of rotational modes. However, individual nonzero modes are signed or complex-valued contributions, not necessarily physically valid BSDFs by themselves.

Consider a fixed outgoing direction and expand the regular part of the scattering kernel in an angular basis:

\[ p(\omega_i,\omega_o)= \sum_{l=0}^{\infty} \sum_{m=-l}^{l} a_{lm}(\omega_o)Y_{lm}(\omega_i). \]

For an individual hemisphere, we could instead use hemispherical harmonics or another complete basis on that domain.

This gives a hierarchy of angular complexity.

**Constant**

Direction-independent component

**Low frequencies**

Broad directional scattering

**Medium frequencies**

Localized glossy scattering

**High frequencies**

Narrow lobes and fine angular structure

Illustrative scattering lobes requiring progressively greater angular bandwidth, rather than individual harmonic basis functions.

This is closer to a principled generalization of diffuse and glossy effects.

However, there is a subtlety: Lambertian scattering corresponds to a constant **BRDF**, not a constant projected scattering kernel. If \(p\) includes the cosine factor, the Lambertian component is proportional to \(|n\cdot\omega_i|\).

We can account for this by choosing the projected solid-angle measure

\[ d\mu(\omega)=|n\cdot\omega|d\omega. \]

Under this measure, a constant BRDF is precisely the zeroth-order angular component.
On the reflective hemisphere, define

\[ (P_Df)(\omega_i,\omega_o) = \frac1\pi \int_{H_r} f(u,\omega_o)d\mu(u). \]

Then

\[ f=P_Df+(I-P_D)f. \]

The second term satisfies

\[ \int_{H_r}(I-P_D)f\,d\mu=0. \]

This is an exact decomposition into an incoming-direction-independent component and a directional residual. For a fully Lambertian component independent of both directions, we would project onto constants over both hemispherical variables.

The limitation is that the residual can be negative. This is an orthogonal function decomposition, not necessarily a decomposition into positive physical scattering processes.
Angular frequency alone does not distinguish mirror reflection from retroreflection.

Instead, define directional mappings:

\[ g_{\mathrm{mirror}}(\omega_o) = 2(n\cdot\omega_o)n-\omega_o, \]

\[ g_{\mathrm{retro}}(\omega_o)=\omega_o. \]

We can construct basis functions localized around these mappings:

\[ \phi_{g,k}(\omega_i,\omega_o) = \psi_k\bigl(\omega_i;g(\omega_o)\bigr). \]

For example, a spherical Gaussian family:

\[ \phi_{g,\lambda} = \exp\left[ \lambda(\omega_i\cdot g(\omega_o)-1) \right]. \]

Angular spread

0.25

Narrow / specularBroad / diffuse-like

This gives us physically meaningful basis families, but **mirror-centered and retroreflection-centered lobes alone are not complete**.

A general BSDF can have:

- Multiple scattering peaks.
    
- Peaks displaced from both canonical directions.
    
- Grazing-angle scattering.
    
- Ring-shaped scattering distributions.
    
- Asymmetric or irregular lobes.
    
- Direction-dependent lobe shapes and orientations.
    

To achieve completeness, we must either allow arbitrary directional centers and shapes or supplement these specialized families with a complete residual basis.

A BSDF is fundamentally a four-dimensional angular function:

\[ f:\mathbb S^2\times\mathbb S^2\to\mathbb R. \]

Given complete orthonormal bases \(\{\phi_i\}\) and \(\{\psi_j\}\) on the incoming and outgoing angular domains, their tensor product is complete on the product domain:

\[ \boxed{ f(\omega_i,\omega_o)= \sum_{i,j=0}^{\infty} a_{ij}\phi_i(\omega_i)\psi_j(\omega_o) } \]

with coefficients

\[ a_{ij}= \iint f(\omega_i,\omega_o) \overline{\phi_i(\omega_i)\psi_j(\omega_o)} \,d\mu_i\,d\mu_o. \]

This is complete for square-integrable BSDFs under the selected measure.

It also turns the surface integral into a matrix-vector product:

\[ L_i=\int \phi_i(\omega)L(\omega)d\mu(\omega), \]

\[ (\mathcal SL)(\omega_o) = \sum_j\psi_j(\omega_o) \sum_i a_{ij}L_i, \]

using real orthonormal bases for simplicity.

In coefficient space,

\[ \boxed{\mathbf L_{\mathrm{out}}=A\mathbf L_{\mathrm{in}}.} \]

This provides a very general interpretation of material scattering as a linear operator on the angular radiance function.

### **7. The intrinsic basis of a BSDF: singular functions**

Rather than choosing a universal basis, we can ask what basis is optimal for a particular scattering operator.

For a square-integrable kernel, the continuous analogue of SVD gives

\[ \boxed{ f(\omega_i,\omega_o)= \sum_{k=0}^{\infty} s_k u_k(\omega_o)v_k(\omega_i) } \]

and consequently

\[ (\mathcal SL)(\omega_o) = \sum_k s_k u_k(\omega_o) \langle v_k,L\rangle. \]

The scattering integral is reduced to a sequence of projections of incoming radiance.

Truncating this expansion after \(N\) terms gives the optimal rank-\(N\) approximation in Hilbert–Schmidt norm:

\[ \|\mathcal S-\mathcal S_N\|_{\mathrm{HS}}^2 = \sum_{k>N}s_k^2. \]


### Reflection and Refraction
chatgpt'd
Dielectrics and conductors are the base for any other materials. So we assume that any material is a mixture of such materials and local geometric properties of the surface.

We assume polarization ratios are $w_s$ and $w_p$, such that $w_s+w_p=1$.
First we compute the incidence angle $\theta_i$:
$$\cos\theta_{i}=\left|\omega_{i}\cdot n\right|$$
Then we can compute refraction angle $\theta_t$ with Snell's law:
$$\sin\theta_{t}= \frac{\eta_i}{\eta_o}\sin\theta_i$$

Then we can compute reflected and refracted components for s- and p- polarized light:
$$r_{s} = \frac{\left(\eta_{i}\cos\theta_{i}-\eta_{o}\cos\theta_{t}\right)}{\eta_{i}\cos\theta_{i}+\eta_{o}\cos\theta_{t}},t_{s}=\frac{\left(2\eta_{i}\cos\theta_{i}\right)^{}}{\eta_{i}\cos\theta_{i}+\eta_{o}\cos\theta_{t}}$$
$$
r_{p} = \frac{\left(\eta_{o}\cos\theta_{i}-\eta_{i}\cos\theta_{t}\right)}{\eta_{o}\cos\theta_{i}+\eta_{i}\cos\theta_{t}},

t_{p}=\frac{\left(2\eta_{i}\cos\theta_{i}\right)^{}}{\eta_{o}\cos\theta_{i}+\eta_{i}\cos\theta_{t}}
$$
Which the are combined to get the $R$ as follows:
$$R\left(\lambda,\theta_{i}\right)=w_s|r_s|^2+w_p|r_p|^2$$
$$T(\lambda,\theta_{i})=\frac{Real(\eta_o\cos\theta_t)}{Real(\eta_i\cos\theta_i)} (w_s|t_s|^2+w_p|t_p|^2)$$
We may also compute $T$ simply by conservation of energy from $R$:
$$T(\lambda,\theta_{i})=1-R(\lambda, \theta_i)$$
The transmittance usable in BSDF needs to be scaled by refractive index:
$$T_{BSDF}=T\left|\frac{\eta_o}{\eta_i}\right|^2$$
If computed $\sin \theta_t\ge 1$ , then Total Internal Reflection occurs, since $R$ reduces to 1. In that case $\cos\theta_i$ is purely imaginary value, which means components of $R$ have the following form:
$$
\begin{aligned}
r_{s,p}^2 &=\left|\frac{a-ib}{a+ib}\right|^2=\left|\frac{\left(a-ib\right)^2}{a^2+b^2}\right|^2 \\
&=\frac{\left|a^2-2iab-b^2\right|^2}{\left(a^2+b^2\right)^2}\\
&=\frac{\left(a^2-b^2\right)^2+\left(2ab\right)^2}{\left(a^2+b^2\right)^2} \\
&=\frac{a^4-2a^2b^2+b^4+4a^2b^2}{\left(a^2+b^2\right)^2} \\ &=\frac{\left(a^2+b^2\right)^2}{\left(a^2+b^2\right)^2} \\
&=1
\end{aligned}$$

Thus, in a case of perfectly smooth surface, BSDF is as follows:
$$\begin{aligned}
f_{s}\left(x,\omega_{i}\to\omega_{o},\lambda\right)

&=R\left(\lambda,\omega_{i}, n\right)\delta(\omega_o-reflect\left(\omega_{i},n\right))\\

&+T_{BSDF}\left(\lambda,\omega_{i}, n\right)\delta(\omega_o-refract(\omega_{i}, \eta(x, \omega_{i}, \lambda), n))
\end{aligned}$$
# Phase function
chatgpt'd
https://miepython.readthedocs.io/en/v2.3.1/01_basics.html
https://drive.google.com/file/d/1xIU8YB-R6iS2JHanA9v9P-3WbmqALxfe/view

The $1/4\pi$ factor is omitted from phase functions to unclutter a bit.

Phase function is the basis for volumetric rendering, since it describes generically how the light scatters in a volume.
For phase function there isn't any universal and simple model. The most precise formulation for the phase function is given by Mie theory, which requires high computational resources.
We describe participating media by particle radius $a$ and complex refractive index $n$.
If we assume particles to be much smaller than wavelength, we get Rayleigh scattering:
https://en.wikipedia.org/wiki/Rayleigh_scattering
$$\cos\theta=\omega_i\cdot \omega$$
$$\sigma_s(\lambda)=\left(\frac{2\pi}{\lambda}\right)^4\frac{8\pi a^6|n^2-1|^2}{3|n^2+2|^2}$$
$$p(\omega_i\to\omega)=\frac{3}{2}(1+\cos^2\theta)$$
Can be extended for anisotropic volumes:
chatgpt'd
$$p(\omega_i\to\omega)=\frac{3}{4}\frac{1+\rho\cos^2\theta}{1+\rho/3},\ \rho=\frac{1-\delta}{1+\delta}$$
Where $\delta(\lambda)\in[0,6/7]$ is the depolarization factor that accounts for molecular anisotropy
Can be approximated similarly to HG with $g$ factor:
chatgpt'd
$$p(\omega_i\to\omega)=\frac{3}{2}(1+\cos^2\theta)(1+g\cos\theta)$$
For particles larger or at the order of wavelength we would need to evaluate Mie equations. Instead we can get arbitrarily close approximation with a weighted sum:
https://www.pbr-book.org/4ed/Volume_Scattering/Phase_Functions
$$p(\omega_i\to\omega)=\sum_{i=1}^{n}w_ip_i(\theta-\varphi_i, g_i),\ \sum_{i=1}^{n}w_i=1$$
Where:
* $w_i$ is the weights for each phase function.
* $p_i$ are the constituent phase functions.
* $\varphi_i$ is the phase shift to allow off-ray preferred scattering direction.
* $g_i\in[-1,1]$ is the anisotropy factor. Must be equal mean cosine value of the distribution.

The $p_i$ can be chosen arbitrarily, as long as constraints on the phase function are respected. Common choices are:
* Henyey–Greenstein phase function
$$p_{HG}(\omega_i\to\omega)=\frac{1-g^2}{(1+g^2-2g\cos\theta)^{3/2}}$$
* Cornette–Shanks Phase Function:
Note that it is equivalent to rayleigh when $g=0$
$$p_{CS}(\omega_i\to\omega)=\frac{3(1+\cos^2\theta)}{2(1+g^2)}p_{HG}=\frac{p_{rayleigh}\ p_{HG}}{(1+g^2)}$$
* [Xiao-Lei Fan](https://cornercodes.com/2020/11/04/mie-phase-functions-comparison/):
Faster to compute due to removal of square-roots. Better approximates Mie for low $g$. Not physically based, which causes a worse result for larger $g$ values.
$$p_{XLF}(\omega_i\to\omega)=p_{CS}(1+g^2-2g\cos\theta)^{1/2}+g\cos\theta$$
* [von Mises–Fisher distribution](https://persci.mit.edu/pub_pdfs/translucency.pdf):
It is found that mixing it with the HG results in better approximations. Allows to approximate sharp peaks in scattering. $\kappa$ is the parameter that controls the sharpness of peaks and plays similar role to $g$, but they are not the same.
$$p_{vMF}(\omega_i\to\omega)=\frac{\kappa e^{\kappa\cos\theta}}{\sinh\kappa}$$
$$g_{vMF}=\coth\kappa-1/\kappa\ge 0$$
* [van de Hulst approximations](https://en.wikipedia.org/wiki/Anomalous_diffraction_theory)
chatgpt'd
These are the asymptotic approximations for Mie phase function when particle size $a\gg1$ and $n-1\ll1$.
$$p(\omega_i\to\omega)=\frac{1}{\pi a^2}\left(\frac{J_1(2ka\sin\frac{\theta}{2})}{ka\sin\frac{\theta}{2}}\right)^2$$
$$k=\frac{2\pi n}{\lambda}$$
$$x=ka$$
$$J_1(2z)=\sum\limits_{n=0}^{\infty}\frac{(-1)^{n}}{n!(n+1)!}z^{2n+1}$$
$$J_1(z)=\frac{1}{\pi}\intop_{0}^{\pi}\cos(\tau-z\sin\tau)d\tau$$
$$J_1(z) \backsim \sqrt{\frac{2}{\pi z}}\cos(z-\frac{3\pi}{4})\ \ (z\to\infty)$$
With the scattering and absorption coefficients:
$$\sigma_e=N\pi a^2(2-\frac{4\sin p}{p}-\frac{4(1-\cos p)}{p^2})$$
$$p=2x(n-1)$$
Where $N$ is number of particles per unit volume.

The phase function and transmittance admit similarly principled decompositions, but they have fundamentally different mathematical structures.

- **BSDF:** an angular scattering operator defined at a surface boundary.
    
- **Phase function:** an angular scattering operator defined throughout a volume.
    
- **Transmittance:** a multiplicative propagation operator along a ray.
    

The first two redistribute radiance between directions, whereas transmittance attenuates radiance without redistributing it.

Using your formulation,

\[ L(x)=T(x\to x_{\mathrm{surf}})L_{\mathrm{surf}}(x_{\mathrm{surf}}) +\int_0^{t_{\mathrm{surf}}} T(x\to x_t)[L_e+\sigma_s S_{\mathrm{in}}](x_t)\,dt, \]

we can analyze the phase function inside \(S_{\mathrm{in}}\), the transmittance \(T\), and eventually the spatial integral itself.

### **1. Phase function**

At a fixed spatial position \(r\), define

\[ S_{\mathrm{in}}(r,\omega_o)= \int_{\mathbb S^2} p(r,\omega_i\to\omega_o) L(r,\omega_i)\,d\omega_i. \]

Unlike surface scattering, there is no intrinsic tangent plane or surface normal. Consequently, reflection and transmission are not canonical categories.

Instead, the natural reference direction is the incoming or outgoing propagation direction.

### **1.1. Forward and backward scattering**

Using propagation-direction conventions, we can partition the sphere into

\[ H_+(\omega_o)= \{\omega_i:\omega_i\cdot\omega_o>0\}, \]

\[ H_-(\omega_o)= \{\omega_i:\omega_i\cdot\omega_o<0\}. \]

Then

\[ p=p_++p_-, \]

where

\[ p_\pm=p\,\mathbf 1_{H_\pm}. \]

Forward and backward scattering form an exact hemispherical partition, apart from the grazing boundary, which can be assigned separately if it carries singular mass.

This is analogous to reflection/transmission for a BSDF. However, the forward/backward distinction is less fundamental because there is no physical interface separating the hemispheres.

### **1.2. Regular and singular scattering**

The same Lebesgue decomposition applies:

\[ P=P_{\mathrm{ac}}+P_{\mathrm{atomic}}+P_{\mathrm{sc}}. \]

|Component|Interpretation|
|---|---|
|Regular|Rayleigh, Mie, Henyey–Greenstein scattering|
|Forward delta|Perfect preservation of propagation direction|
|Backward delta|Perfect reversal of propagation direction|
|Other atomic|Deterministic directional redistribution|
|Singular non-atomic|Scattering concentrated on curves or other zero-area sets|

A particularly interesting case is the forward delta:

\[ p(\omega_i,\omega_o)= \delta(\omega_i-\omega_o). \]

Its scattering operator is simply the identity:

\[ S_{\mathrm{in}}(r,\omega)=L(r,\omega). \]

This component can actually be eliminated from the scattering integral and absorbed into transmittance, as shown later.

### **1.3. Rotational symmetry**

For randomly oriented particles in an isotropic medium, the phase function is invariant under arbitrary simultaneous rotations:

\[ p(R\omega_i,R\omega_o) = p(\omega_i,\omega_o), \qquad R\in SO(3). \]

Consequently, it depends only on the scattering angle:

\[ p(\omega_i,\omega_o)= q(\omega_i\cdot\omega_o). \]

For an arbitrary phase function, the isotropic-medium component can be extracted using group averaging:

\[ P_{\mathrm{rot}}p= \int_{SO(3)} p(R\omega_i,R\omega_o)\,dR, \]

where \(dR\) is normalized Haar measure.

Thus,

\[ p=P_{\mathrm{rot}}p+(I-P_{\mathrm{rot}})p. \]

This is the volumetric analogue of the \(SO(2)\) symmetry decomposition for BSDFs, except that the symmetry group is now \(SO(3)\).

Note that rotational invariance does not imply uniform scattering. A strongly forward-scattering medium can still be rotationally invariant.

### **1.4. Complete Legendre decomposition**

For a rotationally invariant phase function, there is a particularly natural complete basis: **Legendre polynomials**.

\[ \boxed{ p(\omega_i,\omega_o)= \frac1{4\pi} \sum_{l=0}^{\infty} (2l+1)a_l P_l(\omega_i\cdot\omega_o) } \]

The coefficients are

\[ a_l=2\pi\int_{-1}^{1}q(u)P_l(u)\,du. \]

For a normalized phase function,

\[ a_0=1. \]

The remaining coefficients describe different angular properties.

\(P_0(\cos\theta)\)Uniform scattering

\(P_1(\cos\theta)\)Forward–backward asymmetry

\(P_2(\cos\theta)\)Axial versus lateral scattering

\(P_3(\cos\theta)\)Higher-order asymmetry

\(P_4(\cos\theta)\)Finer angular structure

Individual Legendre modes are signed basis functions, not necessarily physical phase functions on their own.

In particular,

\[ a_1=\mathbb E[\cos\theta]=g, \]

which is the familiar asymmetry parameter used in volumetric rendering.

The entire sequence

\[ (a_0,a_1,a_2,\ldots) \]

can therefore be interpreted as a generalization of the asymmetry parameter.

### **Common phase functions in this basis**

|Phase function|Legendre coefficients|
|---|---|
|Uniform|\(a_0=1,\ a_{l>0}=0\)|
|Rayleigh|\(a_0=1,\ a_2=1/10\), others zero|
|Henyey–Greenstein|\(a_l=g^l\)|
|Perfect forward scattering|\(a_l=1\)|
|Perfect backward scattering|\(a_l=(-1)^l\)|

The delta cases are understood in the generalized, distributional sense.

This is considerably more principled than categorizing phase functions into fog, clouds, smoke and atmospheric scattering. Those are particular coefficient distributions within a common representation.

### **1.5. Phase function as a diagonal scattering operator**

The Legendre representation has an especially useful property. By the spherical harmonic addition theorem,

\[ \frac{2l+1}{4\pi}P_l(\omega_i\cdot\omega_o) = \sum_{m=-l}^{l} Y_{lm}(\omega_o)\overline{Y_{lm}(\omega_i)}. \]

If we represent radiance as

\[ L(r,\omega)= \sum_{l,m}L_{lm}(r)Y_{lm}(\omega), \]

then

\[ \boxed{ S_{\mathrm{in}}(r,\omega)= \sum_{l,m}a_l(r)L_{lm}(r)Y_{lm}(\omega) } \]

or simply

\[ (S_{\mathrm{in}})_{lm}=a_lL_{lm}. \]

Thus, **every rotationally invariant phase function is a diagonal operator in the spherical harmonic basis.**

This is analogous to convolution becoming multiplication under a Fourier transform.

#### **Henyey–Greenstein as an angular frequency filter**

Asymmetry parameter g

##### **0.70**

BackwardUniformForward

\[ a_l=g^l=(0.70)^l \]

Higher angular frequencies decay geometrically with scattering order.

For repeated scattering in a homogeneous medium, ignoring spatial propagation between events,

\[ (\mathcal S^nL)_{lm}=a_l^nL_{lm}. \]

For Henyey–Greenstein specifically,

\[ a_l^n=g^{ln}=(g^n)^l. \]

Therefore, composing \(n\) Henyey–Greenstein angular scattering operators produces another Henyey–Greenstein operator with parameter \(g^n\).

This helps explain why multiple scattering tends toward angular uniformity, even when individual scattering events are highly directional.

### **1.6. General anisotropic phase functions**

For oriented particles, fibers, crystals or other anisotropic media, the Legendre expansion alone is insufficient.

The complete regular representation is

\[ p(\omega_i,\omega_o)= \sum_{lm}\sum_{l'm'} A_{lm,l'm'} Y_{lm}(\omega_o) \overline{Y_{l'm'}(\omega_i)}. \]

Consequently,

\[ \mathbf S_{\mathrm{in}}=A\mathbf L. \]

Rotationally invariant scattering corresponds to the special case

\[ A_{lm,l'm'}= a_l\delta_{ll'}\delta_{mm'}. \]

Anisotropy introduces coupling between angular modes.

This gives us a natural hierarchy:

|Structure|Representation|
|---|---|
|Uniform scattering|Single scalar mode|
|Rotationally invariant scattering|Diagonal harmonic operator|
|Axisymmetric oriented medium|Block-diagonal harmonic operator|
|General anisotropic scattering|Full harmonic operator|
|Singular scattering|Direction mappings and singular measures|

The harmonic expansion is complete for square-integrable kernels. Singular and non-square-integrable kernels require a measure-based or weaker representation.

### **2. Transmittance**

Transmittance is fundamentally different because it satisfies a composition law.

For scalar extinction,

\[ T(x\to x_t)= \exp\left( -\int_0^t\sigma_t(x_s)\,ds \right). \]

Along a fixed ray,

\[ \boxed{ T(a\to c)=T(a\to b)T(b\to c) } \]

for ordered points \(a,b,c\).

This means that an additive basis expansion of transmittance itself is not necessarily the natural representation.

Instead, define optical depth:

\[ \tau(x,t)=-\log T(x\to x_t). \]

Then

\[ \tau(x,t)=\int_0^t\sigma_t(x_s)\,ds \]

and

\[ \tau(a\to c)=\tau(a\to b)+\tau(b\to c). \]

**Optical depth is the additive quantity underlying the multiplicative transmittance operator.**

### **2.1. Exact decomposition by extinction mechanism**

For independent extinction mechanisms,

\[ \sigma_t=\sigma_a+\sigma_s. \]

Consequently,

\[ \tau=\tau_a+\tau_s, \]

and

\[ \boxed{T=T_aT_s.} \]

This generalizes to any number of overlapping media or extinction mechanisms:

\[ \sigma_t=\sum_k\sigma_k \quad\Longrightarrow\quad T=\prod_k T_k. \]

This is the multiplicative analogue of the additive BSDF decomposition.

### **2.2. Regular and singular extinction**

We can generalize optical depth from an ordinary integral to a measure along the ray:

\[ \tau([0,t])=\mu([0,t]). \]

Applying the Lebesgue decomposition,

\[ \mu=\mu_{\mathrm{ac}}+ \mu_{\mathrm{atomic}}+ \mu_{\mathrm{sc}}. \]

For example,

\[ d\mu(s)= \sigma_t(s)\,ds+ \sum_j\kappa_j\delta_{s_j}(ds) +d\mu_{\mathrm{sc}}(s). \]

Then

\[ \boxed{ T(t)= e^{-\int_0^t\sigma_t(s)\,ds} \prod_{s_j\leq t}e^{-\kappa_j} e^{-\mu_{\mathrm{sc}}([0,t])} } \]

This provides a common mathematical representation for continuous volumetric attenuation and discrete attenuation events.

#### **Continuous and discrete attenuation**

Volume extinction

0.15

Layer opacity

55%

Final transmittance

##### **0.1004**

|Extinction component|Rendering interpretation|
|---|---|
|Absolutely continuous|Fog, smoke, absorption|
|Atomic|Thin absorbing sheets, straight-through opacity layers|
|Infinite optical depth|Completely opaque obstruction|
|Singular non-atomic|Generalized singular extinction distributions|

There is an important distinction here: an ordinary opaque surface terminates the current propagation segment and introduces a BSDF boundary condition. It should not simply be replaced by infinite extinction if its reflected or transmitted radiance must also be evaluated.

### **2.3. Complete spatial basis for extinction**

Suppose we expand the extinction field itself:

\[ \sigma_t(r)=\sum_k c_k\phi_k(r). \]

Then

\[ \tau(x,t)= \sum_k c_k \underbrace{\int_0^t\phi_k(x_s)\,ds}_{B_k(x,t)}. \]

Therefore,

\[ \boxed{ T(x,t)= \exp\left(-\sum_k c_kB_k(x,t)\right) } \]

or equivalently,

\[ T(x,t)= \prod_k e^{-c_kB_k(x,t)}. \]

The functions \(B_k\) are ray-integrated basis functions.

This suggests that an optimal extinction basis should not merely approximate the density field well. It should also permit efficient line integration.

|Extinction basis|Ray integration|
|---|---|
|Piecewise constant voxels|Segment length multiplication|
|Piecewise linear functions|Polynomial integration|
|Gaussian functions|Error function|
|Fourier modes|Analytical oscillatory integration|
|Polynomial basis|Analytical antiderivatives|
|Wavelets|Localized hierarchical integration|
|Arbitrary residual|Numerical quadrature or stochastic tracking|

For example, consider a Gaussian extinction primitive

\[ \phi(r)= e^{-\frac12(r-c)^TA(r-c)}, \]

where \(A\) is positive definite.

Substituting the ray \(r=o+t\omega\) gives

\[ \phi(o+t\omega)= e^{-\frac12(at^2+2bt+d)}. \]

This is analytically integrable using the error function.

A mixture of Gaussian density primitives could therefore provide analytically evaluable transmittance without discretizing the ray into marching steps.

### **2.4. Directional extinction**

In general, extinction can depend on direction:

\[ \sigma_t=\sigma_t(r,\omega). \]

This is relevant for oriented fibers, foliage and anisotropic participating media.

We can again use spherical harmonics:

\[ \sigma_t(r,\omega)= \sum_{lm}c_{lm}(r)Y_{lm}(\omega). \]

Since the direction is constant along a straight ray,

\[ \tau(x,t)= \sum_{lm}Y_{lm}(\omega) \int_0^t c_{lm}(r+s\omega)\,ds. \]

Thus, directional and spatial integration can be separated.

The zeroth mode describes direction-independent extinction, while the remaining modes describe directional attenuation.

For reciprocal directional extinction satisfying

\[ \sigma_t(r,\omega)=\sigma_t(r,-\omega), \]

only even angular degrees are required.

### **3. A connection between phase function and transmittance**

These two decompositions are not entirely independent. Certain scattering components can be moved into the propagation operator exactly.

Consider the differential RTE:

\[ \omega\cdot\nabla L= -\sigma_tL+\sigma_s\mathcal SL+j_e. \]

Suppose the phase function contains a forward delta component:

\[ p= \alpha\delta_{\mathrm{forward}} +(1-\alpha)\widetilde p. \]

Then

\[ \mathcal SL= \alpha L+(1-\alpha)\widetilde{\mathcal S}L. \]

Substituting,

\[ \omega\cdot\nabla L= -(\sigma_t-\alpha\sigma_s)L + (1-\alpha)\sigma_s \widetilde{\mathcal S}L+j_e. \]

Define

\[ \boxed{ \begin{aligned} \sigma_t'&=\sigma_t-\alpha\sigma_s,\\ \sigma_s'&=(1-\alpha)\sigma_s,\\ p'&=\widetilde p. \end{aligned} } \]

We obtain an equivalent RTE with a different transmittance and phase function.

Perfect forward scattering does not change the radiance field, so there is no need to simulate it as a scattering event.

This is related to the **delta-M method** in atmospheric radiative transfer, where a strongly forward-peaked phase function is approximated by a forward delta plus a smoother residual. The transformation is exact for an actual delta component and approximate when a finite-width peak is replaced by one.

### **3.1. Extinction and scattering as a single angular generator**

We can go further and combine extinction and scattering into a local angular operator:

\[ \mathcal Q=\sigma_s\mathcal S-\sigma_t I. \]

Then

\[ \omega\cdot\nabla L=\mathcal QL+j_e. \]

For rotationally invariant scattering and scalar extinction, this operator is also diagonal in spherical harmonics:

\[ \boxed{ (\mathcal QL)_{lm} = -\left[\sigma_a+\sigma_s(1-a_l)\right]L_{lm} } \]

Define a generalized extinction coefficient for each angular frequency:

\[ \boxed{ \sigma_{\mathrm{eff},l} = \sigma_a+\sigma_s(1-a_l). } \]

|Angular mode|Effective extinction|
|---|---|
|\(l=0\)|\(\sigma_a\)|
|\(l=1\)|\(\sigma_a+\sigma_s(1-g)\)|
|\(l=2\)|\(\sigma_a+\sigma_s(1-a_2)\)|
|General \(l\)|\(\sigma_a+\sigma_s(1-a_l)\)|

The first-order expression is precisely the familiar **transport coefficient** used in diffusion approximations.

For Henyey–Greenstein,

\[ \sigma_{\mathrm{eff},l} = \sigma_a+\sigma_s(1-g^l). \]

![Chart](data:image/png;base64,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D7K/+n6h3DYjR256epdMWZAvX/8UmDqP1mNtAvNGGmI0EiCBkggwjwRIgARIgARIgATKh0CFC/j9+/fLTz/9ZPX2sMMOs1L9g+fhq1WrJrt375YffvhBwwlLH3jgAbtujLZ3bFn8ueya1X3yt5417P0K/dqyVsOqctpNt0iPp+ZIW39aad/nYQIbYttNXGssWUW23ckSHLdRbMRMAay+KbDbnx2a1r1onfdz2b/+uU8++iYw5bt+/frSbsDzrgJeBbUzLaHpGZc1adIkGTp0qGe/8ejIiy++KF27dvXchxkkQAIJIMAqSYAESIAESIAESKCUBCpcwBcUFMiff/7p2Vws9oTMvLw8JFHZrl27xDS3SpCPkX7N63aKMUSswWCKV22d2jQ0Cv9FjSwp+Hmm/Ww2BLvTnKPX5naw2oQlENRqe2s2F7Vqx/QTmApspBDZ9TpMENMQM0exD+29SNSwn3MUG9uo1zTUbYrrs7qHFlb71/JC+fDrgEg3Iez13xx54t/54r/HY4UvuugiK9U/OGemaVxTMw++xs0UcdPMPPhmHnzETEPMaWY+/Fjz41GHtmHQoEGC57LvvPNOwbT6/v37W6/amj17tvUKLky3131xXNM0rqmZp77maapxTTWuqcY11biZap6mZh58jWuKmGkaN1MzH76ZBx8x0xAzzcxT38yHr3FNETNN45qaeeprnqYa11TjmmpcU42bqeZpaubB17imiJmmcTM18+GbefARMw0x08w89c18+BrXFDHTNK6pmae+5mmqcU01rqnGNdW4mWqepmYefI1riphpGjdTMx++mQcfMdMQM83MU9/Mh69xTREzTeOamnnqa56mGtdU45pqXFONm6nmaWrmwde4poiZpnEzNfPhm3nwETMNMdPMPPXNfPga1xQx0zSuqZmnvuZpqnFNNa6pxjXVuJlqnqZmHnyNa4qYaRo3UzMfvpkHHzHTEDPNzFPfzIevcU0RM03jmpp56muephrXVOOaalxTjZup5mlq5sHXuKaImaZxMzXz4Zt58BEzDTHTzDz1zXz4GtcUMdM0rqmZp77maapxTTWuqcY11biZap6mZh58jWuKmGkaN1MzH76ZBx8x0xAzzcxT38yHr3FNETNN45qaeeprnqYa11TjmmpcU42bqeZpaubB17imiJmmcTM18+GbefARMw0x08w89c18+BrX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97//bTHF99jN5s+fX0Lp8s1K9aPt379f1q1bZ13r3XjjjQLDdR9iyEv1/iVT+8Fz/fr1cv/991ucoWXwb+Pvv/+eTM1MybaA7caNG2XChAkyb968EvsA3uAO/sOHD5c5c+bE/G8lBbwH8tzcXJk4caLgH0z8sDz88MNSVFQkTzzxhCDPoxjDURDYu3evLF26VB555BGBgKeYjAJiKYpA1Dz33HOCC+9jjjlGWrRoYX2n33vvPeu7zu91KSCWchf8sOOC79NPP5WePXvKueeeK4gtXLhQFixYUMpauFu0BFasWCEbNmyItjjLRSCwc+dOWblypdSpU0cOOOAA28444wypXr16hNLMLisB3BSZNWuWjB8/3rom6du3r/Wb3b59+7JWxf1dCOAmH36rq1atan+X9Xtdq1YtycrKkpYtW7qUTMlQhTf6gw8+kGeffVY6deokU6ZMsQw+Ysir8AamUQPAE9d9uAaBfrnrrrusATJoml9++SWNelq+XQG7p59+WiDKv/vuO+v6zqsF2Be8K1euLEjHjh0rX3/9tTVAjOtyr3KR4pUi7ZCp+RCSP/74o/Tp00caNmwoNWvWtC7EcSLmzp1b4snKVGbR9htf6rPOOktGjRolhx9+eLTVsFwEAt988434fD558MEHBXcAMYqDH/P69esL7iJC9ESogtmlJPD9999bvxkYfe/atavgghujDNWqVZNPPvmEM3lKyTGa3X766SfBdxmsoynPMpEJQOw0b97cuhjBqLtax44dIxfmHmUigBur06ZNs26YdPX/luDir0OHDlKjRo0y1cOdvQls3rxZDj30UHn00UdFv8uann/++dKoUSNem9j4YnPwfV68eLGccsop0q1bN6lSpYpl55xzjjRp0kQwoMBBnNgYa+mtW7fK66+/LrjRd/rpp0ulSpXksMMOk0GDBlkz015++WWJRUDqcTIxxW8CZurg2q6k/mOAEqPtu3fvtvQktCQ0ZY8ePaxZKEuWLCmpeIl5FPAuePCl/+ijj6wf9KOOOsreA1/8xo0byxdffCEQ8nYGnbgQ8Pl81g+M8L+EENi2bZv07t3bGk3QA+A73b17d0vYf/vttxpmGiOBI444wro48fl8dk1HHnmkHHLIIdY/mJheb2fQiRsBXIy8+eabgotBCpy4YQ2rCBfga9askXbt2oXFuRF/Avg+4xEnzCZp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wb+JWM142rRp1k3Ws846ixeEJWOLKbdhw4YWc1yHgDtWkcZNlJgqZWFPApjSikUwOX3eE1HMGT6fTzD6iFFh/I7ge40BHMR8Ps5ujRlwsIL27dtb13y40YobJrwpFQQThwTXeBDiuL4zDcyLVe8PgD1uoOC7/thjjwnWoIr1RgoFvB8sPyRAAiRAAiRAAiRAAiRAAiRAAiSQLAS82kEB70WGcRIgARIgARIgARIgARIgARIgARJIIgKlFPBJ1GI2hQRIgARIgARIgARIgARIgARIgAQykED5CPgMBMsukwAJkAAJkAAJkAAJkAAJkAAJkEA8CaSEgI9nh1kXCZAACZAACZAACZAACZAACZAACaQigUwQ8Kl4XthmEiABEiABEiABEiABEiABEiABEggjQAEfhsNtgzESIAESIAESIAESIAESIAESIAESqHgCFPCJPgesnwRIgARIgARIgARIgARIgARIgATiQIACPg4QE1kF6yYBEiABEiABEiABEiABEiABEiABEKCAB4X0NfaMBEiABEiABEiABEiABEiABEggTQhQwKfJiUxMN1grCZAACZAACZAACZAACZAACZBAshCggE+WM5GO7WCfSIAESIAESIAESIAESIAESIAE4kaAAj5uKFlRvAmwPhIgARIgARIgARIgARIgARIggRABCvgQC3rpRYC9IQESIAESIAESIAESIAESIIG0IkABn1ank52JHwHWRAIkQAIkQAIkQAIkQAIkQALJRYACPrnOB1uTLgTYDxIgARIgARIgARIgARIgARKIMwEK+DgDZXUkEA8CrIMESIAESIAESIAESIAESIAEnAQo4J1EuE0CqU+APSABEiABEiABEiABEiABEkhDAhTwaXhS2SUSiI0AS5MACZAACZAACZAACZAACSQjAQr4ZDwrbBMJpDIBtp0ESIAESIAESIAESIAESCAhBCjgE4KVlZIACURLgOVIgARIgARIgARIgARIgATcCVDAu3NhlARIIDUJsNUkQAIkQAIkQAIkQAIkkLYEKODT9tSyYyRAAmUnwBIkQAIkQAIkQAIkQAIkkLwEKOCT99ywZSRAAqlGgO0lARIgARIgARIgARIggQQSoIBPIFxWTQIkQAJlIcB9SYAESIAESIAESIAESKAkAhTwJdFhHgmQAAmkDgG2lARIgARIgARIgARIIM0JUMCn+Qlm90iABEigdAS4FwmQAAmQAAmQAAmQQLIToIBP9jPE9pEACZBAKhBgG0mABEiABEiABEiABBJOgAI+4Yh5ABIgARIggUgEmE8CJEACJEACJEACJBCZAAV8ZEbcgwRIgARIILkJsHUkQAIkQAIkQAIkkBEEKOAz4jSzkyRAAiRAAt4EmEMCJEACJEACJEACqUGAAj41zhNbSQIkQAIkkKwE2C4SIAESIAESIAESKCcCFPDlBJqHIQESIAESIAE3AoyRAAmQAAmQAAmQQGkJUMCXlhT3IwESIAESIIHkI8AWkQAJkAAJkAAJZBABCvgMOtnsKgmQAAmQAAmEE+AWCZAACZAACZBAKhGggE+ls8W2kgAJkAAJkEAyEWBbSIAESIAESIAEypUABXy54ubBSIAESIAESIAElABTEiABEiABEiCBshGggC8bL+5NAiRAAiRAAiSQHATYChIgARIgARLIOAIU8Bl3ytlhEiABEiABEiABETIgARIgARIggdQjQAGfeueMLSYBEiABEiABEqhoAjw+CZAACZAACVQAAQr4CoDOQ5IACZAACZAACWQ2AfaeBEiABEiABKIhQAEfDTWWIQESIAESIAESIIGKI8AjkwAJkAAJZCgBCvgMPfHsNgmQAAmQAAmQQKYSYL9JgARIgARSlQAFfKqeObabBEiABEiABEiABCqCAI9JAiRAAiRQYQQo4CsMPQ9MAiRAAiRAAiRAAplHgD0mARIgARKIngAFfPTsWJIESIAESIAESIAESKB8CfBoJEACJJDRBCjgM/r0s/MkQAIkQAIkQAIkkEkE2FcSIAESSG0CFPCpff7YehIgARIgARIgARIggfIiwOOQAAmQQAUToICv4BPAw5MACZAACZAACZAACWQGAfaSBEiABGIlQAEfK0GWJwESIAESIAESIAESIIHEE+ARSIAESEAo4PklIAESIAESIAESIAESIIG0J8AOkgAJpAMBCvh0OIvsAwmQAAmQAAmQAAmQAAkkkgDrJgESSAoCFPBJcRrYCBIgARIgARIgARIgARJIXwLsGQmQQHwIUMDHhyNrIQESIAESIAESIAESIAESSAwB1koCJBAkQAEfBMGEBEiABEiABEiABEiABEggHQmwTySQPgQo4NPnXLInJEACJEACJEACJEACJEAC8SbA+kggiQhQwCfRyWBTSIAESIAESIAESIAESIAE0osAe0MC8SRAAR9PmqyLBEiABEiABEiABEiABEiABOJHgDWRQBgBCvgwHNwgARIgARIgARIgARIgARIggXQhwH6kGwEK+HQ7o+wPCZAACZAACZAACZAACZAACcSDAOtIOgIU8El3StggEiABEiABEiABEiABEiABEkh9AuxB/AlQwMefKWskARIgARIgARIgARIgARIgARKIjQBLuxCggHeBwhAJkAAJkAAJkAAJkAAJkAAJkEAqE0jPtlPAp+d5Za9IgARIgARIgARIgARIgARIgASiJZCk5Sjgk/TEsFkkQAIkQAIkQAIkQAIkQAIkQAKpSSBRraaATxRZ1ksCJEACJEACJEACJEACJEACJEACZSfgWYIC3hMNM0iABEiABEiABEiABEiABEiABEggeQiUTsAnT3vZEhIgARIgARIgARIgARIgARIgARLISALlIuAzkiw7TQIkQAIkQAIkQAIkQAIkQAIkQAJxJJAKAj6O3WVVJEACJEACJEACJEACJEACJEACJJCaBDJAwKfmiWGrSYAESIAESIAESIAESIAESIAESMAkQAFv0nDzGSMBEiABEiABEiABEiABEiABEiCBJCBAAZ/gk8DqSYAESIAESIAESIAESIAESIAESCAeBCjg40ExcXWwZhIgARIgARIgARIgARIgARIgARKwCFDAWxjS9Q/7RQIkQAIkQAIkQAIkQAIkQAIkkC4EKODT5Uwmoh+skwRIgARIgARIgARIgARIgARIIGkIUMAnzalIv4awRyRAAiRAAiRAAiRAAiRAAiRAAvEjQAEfP5asKb4EWBsJkAAJkAAJkAAJkAAJkAAJkIBBgALegEE3nQiwLyRAAiRAAiRAAiRAAiRAAiSQXgQo4NPrfLI38SLAekiABEiABEiABEiABEiABEggyQhQwCfZCWFz0oMAe0ECJEACJEACJEACJEACJEAC8SZAAR9voqyPBGInwBpIgARIgARIgARIgARIgARIoBgBCvhiSBgggVQnwPaTAAmQAAmQAAmQAAmQAAmkIwEK+HQ8q+wTCcRCgGVJgARIgARIgARIgARIgASSkgAFfFKeFjaKBFKXAFtOAiRAAiRAAiRAAiRAAiSQGAIU8InhylpJgASiI8BSJEACJEACJEACJEACJEACHgQo4D3AMEwCJJCKBNhmEiABEiABEiABEiABEkhfAhTw6Xtu2TMSIIGyEuD+JEACJEACJEACJEACJJDEBCjgk/jksGkkQAKpRYCtJQESIAESIAESIAESIIFEEqCATyRd1k0CJEACpSfAPUmABEiABEiABEiABEigRAIU8CXiYSYJkAAJpAoBtpMESIAESIAESIAESCDdCVDAp/sZZv9IgARIoDQEuA8JkAAJkAAJkAAJkEDSE6CAT/pTxAaSAAmQQPITYAtJgARIgARIgARIgAQST+D/AQAA//8hKtgLAAAABklEQVQDAIzC0z1xu/oOAAAAAElFTkSuQmCC)

■ g = 0.0

■ g = 0.5

■ g = 0.9

■ g = 0.99

Effective angular extinction due to scattering, normalized by σₛ, as a function of harmonic degree.

This is a particularly useful interpretation: absorption attenuates all angular frequencies, while scattering selectively attenuates directional information.

However, the full RTE is not diagonal in this basis. The spatial streaming operator \(\omega\cdot\nabla\) couples angular modes. Only the local collision operator has been diagonalized.

This is the foundation of spherical harmonic \(P_N\) methods for solving the RTE.

### **4. Transmittance approximation and residual correction**

The multiplicative structure also suggests a different way to construct hybrid estimators.

Suppose

\[ \sigma_t=\widetilde\sigma_t+\Delta\sigma_t, \]

where the first term is cheaply integrable.

Then

\[ \boxed{ T=\widetilde T \exp\left(-\int_0^t\Delta\sigma_t(x_s)\,ds\right). } \]

Unlike the additive residual decomposition for scattering, this is a **multiplicative residual decomposition**.

We can expand the correction:

\[ T=\widetilde T \sum_{n=0}^{\infty} \frac{(-\Delta\tau)^n}{n!}. \]

Alternatively, residual ratio tracking can estimate the exponential correction stochastically.

For a Poisson point process with positive intensity \(m(s)\), an estimator is

\[ \boxed{ \widehat T= \widetilde T \prod_{s_j} \left( 1-\frac{\Delta\sigma_t(s_j)}{m(s_j)} \right) } \]

under suitable integrability conditions.

Its expectation is the exact transmittance. Its relative variance is

\[ \boxed{ \frac{\operatorname{Var}(\widehat T)}{T^2} = \exp\left( \int_0^t \frac{\Delta\sigma_t(s)^2}{m(s)}\,ds \right)-1. } \]

This provides an explicit criterion for selecting the extinction basis: minimize the weighted squared residual of extinction along rays.

It is not necessary for the approximate density to be exact, provided the residual is evaluated correctly.

### **5. Unified decomposition of the RTE**

We can now identify different natural mathematical structures in each part of your original equations.

|RTE component|Natural decomposition|Composition|
|---|---|---|
|Surface scattering|Hemisphere partition, measures, angular operators|Additive|
|Volume scattering|Symmetry modes, measures, angular operators|Additive|
|Extinction|Spatial and directional density basis|Additive|
|Optical depth|Ray-integrated density basis|Additive|
|Transmittance|Exponentiated optical-depth components|Multiplicative|
|Emission|Spatial, angular and spectral basis|Additive|
|Surface intersection|Geometric boundary and visibility partition|Domain restriction|

This suggests a rendering architecture with three fundamentally different classes of representation:

**Angular redistribution**

\[ \mathcal S=\sum_k a_k\mathcal S_k \]

BSDFs, phase functions, diffuse and specular scattering.

**Multiplicative propagation**

\[ T=\prod_k T_k \]

Absorption, extinction, straight-through attenuation.

**Geometric domain restriction**

\[ D=\bigcup_k D_k,\qquad D_i\cap D_j=\varnothing \]

Surface intersections, visibility, silhouettes, integration boundaries.

Each admits a different approximation strategy and a different notion of completeness.

In particular, geometry should probably be treated separately from transmittance. A visibility discontinuity is not necessarily a singularity in the extinction field; it can instead be a discontinuity in the integration boundary \(t_{\mathrm{surf}}(x)\).

That leaves the geometric boundary function as the next major component to analyze. It would complete this structural decomposition of the RTE, and connect directly to silhouettes, shadow boundaries, manifold light transport and temporal reprojection.
# Geometry
Different effects happen and contribute significantly at different geometric detail scales, or have implications that make impractical approaches used for other scales.

We can split geometric detail into following categories:
1. Scene. The highest level in the hierarchy, describing the whole world's composition from distinct objects. Allows for crude approximations and efficient evaluation.
2. Macro-scale. Defines explicit object geometry with a combination of primitives, which are shaded and traced against explicitly. 
3. Meso-scale. Significant geometric detail along the surface of an object. Usually mapped from object surface domain to a 2D domain defining geometric detail with less data and spatial variance.
4. Micro-scale. A detail, that is imperceptable at any given rendering resolution, but yields significant shading contributions due to self-shadowing and multiple bounces in vicinity of the surface.
5. Nano-geometry. A wavelength scale detail, that is insignificant to self-shadowing and multiple-bounce lighting, but introduces various dispersion effects due to wave optics.

Each scale requires distinct approaches to allow practical and universal shading of any surface.

The classification is applicable not only to surface detail, but also to volumetric detail.
## Meso-geometry
https://research.nvidia.com/sites/default/files/pubs/2016-02_Real-time-Rendering-of/ZirrKaplanyan_MultiscaleI3D2016.pdf
Meso-geometry is any geometry on the scale between micro and macro. It is detail that is impractical to describe with macro-geometry (wasteful and expensive), but not as fine as microgeometry, that we can treat it completely statistically.

While useful, overusing it may create too much visible artifacts due to it being limited to the primitive's plane\volume. While it is possible to trace against meso-geometry, it is often impractical. Since we don't recognize global texture of such geometry as distinct, we just need the pattern to be distinct locally, which allows this detail to be procedurally generated.

Many techniques to describe it rely on procedural or tabulated data, or textures.
### Surface detail
https://userpages.cs.umbc.edu/olano/papers/lean/lean.pdf
https://inria.hal.science/file/index/docid/967847/filename/LEADRmapping.pdf

https://www.youtube.com/watch?v=43Ilra6fNGc (why normal maps and height maps produce different shading? Seems to have rotated normals which causes incorrect shading)
https://learnopengl.com/Advanced-Lighting/Parallax-Mapping
We can represent additional surface detail on the single triangle with a variety of displacement maps, such as height/bump/parallax map. A similar effect is achieved with normal map, which is not strictly a displacement map, since it only *implies* displacement due to its effect on shading. Shell maps

https://www.shlom.dev/articles/geometry-behind-normal-maps/

### Thin geometry
Another class of meso-geometry is thin geometry like cloth, fur and hair, that adds further complications to the modelling.
https://www.reddit.com/r/GraphicsProgramming/s/kiCumycbe5

### Fibers
https://shuangz.com/courses/cloth-sa12/cloth-sa12.pdf
A fiber, represents "building block" of any cloth. A fiber then woven against itself multiple times to create plies. The same way plies form yarns, and yarns form even deeper textiles. In some sense this process can be indefinite in both scaling up and down the fiber size.  Scaling up is both impractical and unrealistic, in a sense that we don't encounter usually such extreme cases. If needed they might be better modelled with explicit geometry.

fiber rendering
https://dl.acm.org/doi/pdf/10.1145/3023368.3023372
We can split how fibers are woven in the following categories: 
* migration - when there is $n$ fibers in a ply which twist around its center.
* loop - the fibers that were accidentally pulled out.
* hair - fibers that have open endpoints that stick outside.

cloth
https://s3.amazonaws.com/srmweb/publications/IrawanThesis.pdf
Woven cloth is constructed by interlacing two sets of parallel yarns, known as the warp and weft, at right angles to each other. In the process of weaving, warp yarns are raised or lowered and weft yarns (also known as fillings) are inserted in the space that resulted. Figure 2.1 shows a loom with the warp yarns before the weft yarns are inserted. The pattern in which the warp and weft are interleaved varies greatly, but the majority of fabrics are made in one of the three simplest weave patterns: plain weave, twill, and satin.

https://dl.acm.org/doi/pdf/10.1145/74333.74359
### Fur
A sparse field of independent fibers.
http://kunzhou.net/2013/fur-rendering-tvcg.pdf
### Hair
A not so sparse field of independent fibers.
https://www.pbr-book.org/4ed/Reflection_Models/Scattering_from_Hair
https://www.cemyuksel.com/research/hairmesh_rendering/
https://www.cs.cornell.edu/~srm/publications/SG03-hair-lr.pdf
https://www.reddit.com/r/GraphicsProgramming/s/kiCumycbe5
### Glint
glints
https://cseweb.ucsd.edu/~ravir/glints.pdf
https://rgl.epfl.ch/publications/Zeltner2020Specular
https://igg.unistra.fr/People/chermain/real_time_glint/
https://rgl.epfl.ch/publications/Loubet2020Slope
https://hal.science/hal-02364885/file/glint_ms.pdf
https://igg.unistra.fr/People/chermain/assets/pdf/Chermain2021ImportanceSampling.pdf
https://cs.uwaterloo.ca/sites/ca.computer-science/files/uploads/files/cs-2024-02.pdf
https://cs.uwaterloo.ca/sites/default/files/uploads/documents/cs-2024-02_0.pdf
https://ggx-research.github.io/publication/2023/06/09/publication-glints.html
https://www.youtube.com/watch?v=j-B8ymGWlIE

more references
https://www.semanticscholar.org/paper/Importance-Sampling-of-Glittering-BSDFs-based-on-Chermain-Sauvage/f9f6ddb7b159264c9510a51db96321bdea68017f
### Scratch
https://rgl.epfl.ch/publications/Werner2017Scratch
https://inria.hal.science/hal-01321289/document
### Foam
https://hal.science/hal-04220006/file/micrograin_HAL.pdf
## Micro-geometry
While general RTE fully describes the radiance, it is unfeasible to render the micro details of objects. Besides unpracticality, such fine details are also imperceivable, since all of the detail is in a single pixel area, which is averaged in the final render. Thus it is a great place for statistical methods that describe microgeometry properties statistically.
In that case for every sample point $x$ we evaluate a statistical model of properties in an infinitesimal volume at that point, which simulates averaged result of fine details in both participating media and surface. 
There were developed two theories that give tools to handle both cases.
Together with broad scattering simulated in raytracing directly, it gives a complete description of radiance in the scene.
### Microfacet theory
https://d1qx31qr3h6wln.cloudfront.net/publications/microfacet-theory-non-uniform-heightfields_1.pdf
https://jcgt.org/published/0003/02/03/paper.pdf
https://blog.selfshadow.com/categories/rendering/
The fresnel terms define reflection and transmission for ideal smooth surfaces. But that misses the imperfection of real world. Lets define a map from surface coords to world coords $H: R^2\to R^3$. If we assume that for a local patch $A$ the function $H$ is a heightmap, we can apply microfacet theory.

We define geometric surface properties as a combination of two functions:
* $D(x,h, n, t)$ - the Normal Distribution Function (NDF). The fraction of normals that is aligned with $h$.
* $G(x,\omega,h, n, t)\in[0,1]$ - the masking function. Describes a fraction of normals $h$ that is visible from direction $\omega$.
The parameters $n$ and $t$ are the geometric normal and tangent vectors, $h$ is a normal that would reflect/refract the $\omega_i$ into $\omega_o$, also called a half-vector.  Together these allow modelling a single successful scattering event at the surface from $\omega_i$ to $\omega_o$.

We also need to apply correction factors to first transform incident irradiance onto the microsurface and then transform the scattered radiance back to the macrosurface, because both irradiance and radiance are measured relative to a surface’s projected area.

They add up emitted light proportionally, over all possible normals, producing the following definition (some parameters omitted for compactness):
$$
\begin{aligned}
f &=\intop\nolimits_{H}\left|\frac{\omega_i\cdot m}{\omega_i\cdot n}\right|\frac{f_m}{{|\omega_o\cdot m|}}\left|\frac{\omega_o\cdot m}{\omega_o\cdot n}\right|D(m)G(m)dm\\

&=\intop\nolimits_{H}
\left|\frac{(\omega_i\cdot m)(\omega_o\cdot m)}{(\omega_o\cdot m) (\omega_i\cdot n)(\omega_o\cdot n)}\right|f_mD(m)G(m)dm\\

&=\intop\nolimits_{H}
\left|\frac{\omega_i\cdot m}{(\omega_i\cdot n)(\omega_o\cdot n)}\right|f_mD(m)G(m)dm\\

&=\frac{1}{|\omega_i\cdot n| |\omega_o\cdot n|}\intop\nolimits_{H}
|\omega_i\cdot m|f_mD(m)G(m)dm\\

\end{aligned}
$$
$$f_m=R(\omega_o, m)\delta(\omega_i - \omega_r)+ T(\omega_o, m)\delta(\omega_i-\omega_t)$$
where $\omega_r=reflect(\omega_o, m)$ and $\omega_t=refract(\omega_{o}, m, \eta)$.

These use two functions that compute refraction and reflection directions with the following formulas:
$$reflect(\omega_o, n) = \omega_o - 2(\omega_o\cdot n)n$$
$$k=1-\eta^2(1-(n\cdot \omega_o)^2)$$
$$refract(\omega_o, n, \eta) = \eta I - (\eta (n \cdot \omega_o) + \sqrt{k})\ n$$
https://registry.khronos.org/OpenGL-Refpages/gl4/html/refract.xhtml
https://registry.khronos.org/OpenGL-Refpages/gl4/html/reflect.xhtml

We can apply change of variables theorem for delta-function and get the following expression for the $f_m$:
$$
f_m=R(\omega_o)\delta(m-h_r)\left\|\frac{\partial \omega_r}{\partial \omega_o}\right\|+T(\omega_o)\delta(m-h_t)\left\|\frac{\partial \omega_t}{\partial \omega_o}\right\|
$$
$$\left\|\frac{\partial \omega_r}{\partial \omega_o}\right\|=\frac{1}{4|\omega_o\cdot h_r|}$$
$$\left\|\frac{\partial \omega_t}{\partial \omega_o}\right\|=\frac{\eta_o^2|\omega_o\cdot h_t|}{(\eta_i(\omega_i\cdot h_t) + \eta_o(\omega_o\cdot h_t))^2}$$
$$h_r=\frac{\omega_i+\omega_o}{|\omega_i+\omega_o|}$$
$$h_t=-\frac{\eta_i\omega_i+\eta_o\omega_o}{|\eta_i\omega_i+\eta_o\omega_o|}$$
The $h_r$ and $h_t$ are the normals that would reflect/refract $\omega_i$ into $\omega_o$. Also note that for $h_r$ we have $\omega_i \cdot h_r = \omega_o \cdot h_r$ by definition which would allow us to cancel out the factor of $\omega_i \cdot m$ below.

With that we can eliminate the integral entirely by the definition of delta-function:
$$\int\delta(x-y)f(x)dx=f(y)$$
$$\begin{aligned}
f &=\frac{1}{|\omega_i\cdot n| |\omega_o\cdot n|}\intop\nolimits_{H}
|\omega_i\cdot m|
(R(\omega_o)\delta(m-h_r)\left\|\frac{\partial \omega_r}{\partial \omega_o}\right\|+T(\omega_o)\delta(m-h_t)\left\|\frac{\partial \omega_t}{\partial \omega_o}\right\|)
D(m)G(m)dm\\

&= \frac{1}{|\omega_i\cdot n| |\omega_o\cdot n|}(R(\omega_o)D(h_r)G(h_r) 
|\omega_i\cdot h_r| \left\|\frac{\partial \omega_r}{\partial \omega_o}\right\| +  T(\omega_o)D(h_t)G(h_t) 
|\omega_i\cdot h_t| \left\|\frac{\partial \omega_t}{\partial \omega_o}\right\|) \\


&= \frac{1}{|\omega_i\cdot n| |\omega_o\cdot n|}(R(\omega_o)D(h_r)G(h_r) 
|\omega_i\cdot h_r| \frac{1}{4|\omega_o\cdot h_r|} 
+ T(\omega_o)D(h_t)G(h_t) \frac{\eta_o^2 |\omega_i\cdot h_t| |\omega_o\cdot h_t|}{(\eta_i(\omega_i\cdot h_t) + \eta_o(\omega_o\cdot h_t))^2}) \\

&=\frac{1}{|\omega_i\cdot n| |\omega_o\cdot n|}(\frac{R(\omega_o)D(h_r)G(h_r)}{4}
+ T(\omega_o)D(h_t)G(h_t) 
\frac{\eta_o^2 |\omega_i\cdot h_t| |\omega_o\cdot h_t|}{(\eta_i(\omega_i\cdot h_t) + \eta_o(\omega_o\cdot h_t))^2}) \\

\end{aligned}$$

https://www.graphics.cornell.edu/~bjw/microfacetbsdf.pdf

#### Normal Distribution Function
chatgpt'd
https://www.pbr-book.org/4ed/Reflection_Models/Roughness_Using_Microfacet_Theory

The constraints on $D$:
1. $D$ is not negative: $D\ge0$
2. $D$ produce the same (signed) projected area as the macrosurface for any direction $v$: $$\intop\nolimits_{H^2}(\boldsymbol v\cdot\omega)D\mathrm{d}\omega=(v\cdot n)$$
3. $D$ total area must be at least as large as the macrosurface: $$\intop\nolimits_{H^2}D\mathrm{d}\omega\ge1$$
4. Is zero outside hemisphere and at the boundary
5. Sometimes it is required that $D(h)=O(1/\cos^3\theta_h)$ or slower.

It is also useful to define a Visible Normal Distribution Function:
$$D_{\omega}(m)=\frac{G(\omega,m)\left<\omega\cdot m\right>D(m)}{\int_HG(\omega,m')\left<\omega\cdot m'\right>D(m')dm'}=\frac{\left<\omega\cdot m\right>}{\omega\cdot n}G(\omega,m)D(m)$$
#### Masking function
The constraints on $G$:
1. $G$ is smooth
2. As $n\cdot\omega\to0$, $G\to0$
3. Proper distribution of normals must project onto $\omega$ the same way as the macro surface. With that we expect that physically plausible distributions must satisfy:
$$\int_HD(m)G(\omega, m)\left<\omega\cdot m\right>dm=\left<\omega\cdot n\right>$$$\left<\omega\cdot m\right>=max(\omega\cdot m,0)$
Where $(x>0)$ is Heaviside function, that is 1 whenever the condition is true.
#### Smith's model
https://www.pbr-book.org/4ed/Reflection_Models/Roughness_Using_Microfacet_Theory
https://jcgt.org/published/0003/02/03/paper.pdf

We can simplify computation of $G$ by making a single assumption that the masking is independent of normal. That means that there is no correlation between the height (or the normal) at one point of the microsurface and the height (or the normal) at any neighboring point, even the closest ones. The material conceptually turns from a connected surface into an opaque soup of little surface fragments that float in space. A consequence of this simplification is that masking becomes independent of the microsurface normal, which allows us to move $G$ from the integral above and solve for it:
$$G(\omega)=\frac{\left<\omega\cdot n\right>}{\int_HD(m)\left<\omega\cdot m\right>dm}$$
This is _Smith’s approximation_. Despite the rather severe simplification, it has been found to be in good agreement with both brute-force simulation of scattering on randomly generated surface microstructures and real-world measurements.

We can also express $G$ in terms of $\Lambda$, the expected number of occluding events:
$$G(\omega)=\frac{1}{1+\Lambda(\omega)}$$
$\Lambda$ arises naturally in the derivation of masking in the slope domain $P_2$. The exact definitions for $\Lambda$ are as follows:
$$\Lambda(\omega)=\int_{\cot\theta}^{\infty}\int_{-\infty}^{\infty}P_2(x, y)(x\tan\theta-1)dydx=\int_{\cot\theta}^{\infty}P(x)(x\tan\theta-1)dx$$
Where $P$ is the slope distribution in the view direction:
$$P(x)=\int_{-\infty}^{\infty}P_2(x, y)dy$$
Where $P_2$ is the slope distribution of the microfacets, related to the NDF as follows:
$$P_2(\bar{m})d\bar{m}=(m\cdot n)D(m)dm$$
$$D(m)=\frac{P_2(\bar{m})}{(m\cdot n)^4}$$
$$\bar{m}=-\frac{[m_x,m_y]}{m_z}=-\tan\theta_m[\cos\phi_m,\sin\phi_m]$$
#### Masking-shadowing function
https://www.pbr-book.org/4ed/Reflection_Models/Roughness_Using_Microfacet_Theory
If we only account for a single scattering event, we should also account for shadowing of outgoing ray. If we assume independence of these two processes, we get:
$$G_s(\omega_i,\omega_o, m)=G(\omega_i, m)G(\omega_o, m)$$
While simple, it can underestimate visibility of peaks and valleys, which causes darkening at some angles.

If the heights are normally distributed, we can extend Smith's formulation to account for shadowing, allowing less conservative estimation:
$$G_s(\omega_i, \omega_o)=\frac{1}{1+\Lambda(\omega_i)+\Lambda(\omega_o)}$$

In particular, both guarantee reciprocity of the resulting BSDF.

#### Stretch invariance
https://jcgt.org/published/0003/02/03/paper.pdf
Some distributions allow for an easy extension to the anisotropic masking function, since they are invariant under stretching in the following sense:
$$P_2(\bar{m},\alpha)=\frac{1}{\lambda_x\lambda_y}P_2(\frac{\bar{m}}{\lambda},\frac{\alpha}{\lambda}),\text{ for any } \lambda>0$$
Intuitively it means that we can stretch the distribution however much we want, the shape will not change. In that case they can be expressed in terms of a single dimensional distribution $f$:
$$P_2(\bar{m},\alpha)=\frac{1}{\alpha_x\alpha_y}f(\left|\frac{\bar{m}}{\alpha}\right|)$$
When $\alpha_x=\alpha_y=\alpha$ we call it isotropic distribution. 
Consider the $\Lambda$ function with invariance and isotropic distribution assumed:
$$\begin{aligned}
\Lambda(\omega)&=\int_{\cot\theta}^{\infty}\int_{-\infty}^{\infty}P_2(x, y)(x\tan\theta-1)dydx \\&=\frac 1 c \int_{c}^{\infty}\int_{-\infty}^{\infty}P_2(x, y)(x-c)dydx \\&=\frac 1 c \int_{c}^{\infty}\int_{-\infty}^{\infty}xP_2(x, y)dydx- \int_{c}^{\infty}\int_{-\infty}^{\infty}P_2(x, y)dydx\\
c&=\cot \theta
\end{aligned}$$

We can reduce anisotropic distribution to isotropic with roughness $\alpha_y$ by stretching it along x-axis by $\alpha_y/\alpha_x$. Since $\Lambda$ only depends on $\omega$, we just need to transform it into stretched coordinates:
$$\omega'=[\frac{\alpha_x}{\alpha_y}\omega_x,\omega_y,\omega_z]$$
$${\tan\theta'}={\sqrt{(\frac{\alpha_x}{\alpha_y}\sin\phi)^2+\cos^2\phi}\tan\theta}$$
Then if we look at parameter a, that we derived above, we should express it in new coords:
$$a=\frac{1}{\alpha_y\tan\theta'}=\frac{1}{\alpha_y{\sqrt{(\frac{\alpha_x}{\alpha_y}\sin\phi)^2+\cos^2\phi}\tan\theta}}=\frac{1}{{\sqrt{(\alpha_x\sin\phi)^2+(\alpha_y\cos\phi)^2}\tan\theta}}=\frac{1}{\alpha\tan\theta}$$
In that case isotropic roughness $\alpha$ has the following value in terms of a roughness projected onto the outgoing direction $\omega_o$:
$$\alpha=\sqrt{(\alpha_x\sin\phi)^2+(\alpha_y\cos\phi)^2}=\frac{|[\alpha_x\omega_x, \alpha_y\omega_y]|}{\sin\theta}$$
#### Unaligned stretching
https://jcgt.org/published/0003/02/03/paper.pdf
The stretching operation does not need to be axis aligned. We can define a matrix $Q$ that would describe the rule for a norm computation:
$$|m|=\sqrt{m^TQm}$$
A standard Euclidean norm uses the unit matrix. Isotropic distributions then will be described with uniform scaling matrix. Anisotropic distributions can be described with non-uniform scaling. Unaligned stretching can be described with additional correlation parameters $r$. Thus we can describe $Q$ as follows:
$$Q=\left[
\matrix{
\alpha_x^2 & r\alpha_x\alpha_y \cr 
r\alpha_x\alpha_y & \alpha_y^2
}
\right]$$
#### Vertical Shearing and Non-Centered Distributions
https://jcgt.org/published/0003/02/03/paper.pdf
Since all the results are derived from slope distribution $P_2$, we can also introduce average slope $\widetilde{m}$ distinct from zero. That would allow us to accurately represent normal and bump maps in our equations, frequently used to add detail. The surface created by off-center the average slope is called meso-surface, being intermediate between macro and micro representation. 
Note that in the presence of meso-surface, the projected area of the micro-surface, as well as all other $\omega\cdot n$ factors, must be adjusted:
$$\intop\nolimits_{H^2}(\boldsymbol v\cdot\omega)D\mathrm{d}\omega=\frac{v\cdot \widetilde m}{n\cdot \widetilde m}$$
#### Generalized Trowbridge–Reitz model
https://media.disneyanimation.com/uploads/production/publication_asset/48/asset/s2012_pbs_disney_brdf_notes_v3.pdf
Lets consider a generic distribution of slopes, parametrized by power $\gamma$ and roughness $\alpha$:
$$f(r)=\frac{1}{\pi(1+\frac{r^2}{\gamma-1})^\gamma}$$
$$
P_2(\bar{m})=\frac{1}{\pi\alpha^2\left(1+\frac{\left|\bar{m}\right|^2}{\alpha^2(\gamma-1)}\right)^\gamma}
$$
 
From it we can derive NDF and masking functions:
https://research.nvidia.com/labs/rtr/student-beyond/publications/student-t-supplemental.pdf
https://chatgpt.com/g/g-p-68d44deb91288191b966e95e66e2b07c/c/68dd4308-a02c-8329-a027-532937397d31
$$D(m)=\frac{1}{\pi\alpha^2(m\cdot n)^4\left(1+\frac{\left|\bar{m}\right|^2}{\alpha^2(\gamma-1)}\right)^\gamma}$$
$$\begin{aligned}
&\Lambda(\omega)=\frac 1 a\int_{a}^{\infty}(x-a)P_2(x)dx\\
&P_2(x)=\frac {\sqrt{\gamma-1}\Gamma(\gamma-\frac 1 2)}{\alpha\sqrt\pi\Gamma(\gamma)}\left(1+\frac {x^2} {\alpha^2(\gamma-1)}\right)^{-(\gamma-\frac 1 2)}
\end{aligned}
$$
$$\begin{aligned}
&\Lambda(\omega)=-\frac {1}{2}+\frac {\Gamma(\gamma-\frac 3 2)}{2b\sqrt\pi\Gamma(\gamma-1)}(1+b^2)^{\frac 3 2-\gamma}+\frac {b\Gamma(\gamma-\frac 1 2)}{\alpha^2\sqrt\pi\Gamma(\gamma)}F_{2,1}(\frac 1 2,\gamma-\frac 1 2,\frac 3 2, -b^2)\\
&b=\frac {a}{\alpha\sqrt{\gamma-1}}
\end{aligned}$$
Works just fine, but hypergeometric term may be slow when implemented naively. For a more detailed derivation look at [[Generalized Trowbridge–Reitz lambda]]

Note that with $\gamma\to\infty$ it approaches normal distribution, which is the basis for Beckmann distribution. For $\gamma=2$ it results in regular Trowbridge–Reitz model.

chatgpt'd
Also note that for $\gamma=\frac \beta 2, \beta\in\mathbb{N}$ we can derive closed forms for the hypergeometric term.

Intuitively, $\gamma$ represents the proportion of steeper facets. Basically "what kind of roughness" the surface has. If a lot of facets are at extreme angles, practically all light will be trapped once it enters surface, because all its energy will dissipate while it bounces between facets.
The higher values usually represent more polished surfaces like glass or ceramics.
#### Generic slope distribution
https://diglib.eg.org/bitstream/handle/10.1111/cgf14590/v41i4pp105-116.pdf
We can describe any distribution as a linear combination of shifted/scaled Trowbridge–Reitz distributions. For a set of distributions $P_i$ with weights $w_i$ that sum to 1 and their corresponding NDFs $D_i$ and $\Lambda_i$, we can define combined distribution $P$, NDF $D$ and $\Lambda$ as follows:
$$P=\sum_{i}w_iP_i$$
$$D=\sum_{i}w_iD_i$$
$$\Lambda=\sum_{i}w_i\Lambda_i$$
While not physically motivated, it is useful to have for application of measured data.
### Microflake theory

https://rgl.epfl.ch/publications/Jakob2010Radiative
Consider an isolated particle illuminated by incident radiance $L(\omega)$. We can characterize the particle using three functions: 
1. $\sigma(\omega)$ is the area of the particle’s projection onto $\omega_{\bot}$. Probability of it hitting the particle.
2. $\alpha(\omega) \in [0,1]$ is the albedo of the particle when illuminated from direction $\omega$. Probability that light is scattered rather than absorbed, conditioned on having hit the particle
3. $p_p(\omega\to\omega')$ is the phase function exhibited by the particle when illuminated from direction $\omega$ and forms a probability density in the outgoing direction $\omega'$. Probability density for scattering to direction $\omega'$, conditioned on having scattered.

Note that the particle phase function $p_p$ is not necessary reciprocal. Rather the whole chain of events from hitting to scattering in a particular direction that is reciprocal:
$$f_p(\omega\to\omega')=\sigma(\omega)\alpha(\omega)p_p(\omega\to\omega')$$
$$f_p(\omega\to\omega')=f_p(\omega'\to\omega)$$
The properties of a volume containing many scattering particles depend on the characteristics of the particles—both their individual properties and the distribution of particle orientations that is present. We assume that particles are rotationally symmetric about some axis, so that their orientation can be entirely described by the direction of the axis. For the same reason we further assume that the particles are identical. A mixture of particle types can be accommodated easily by summing or integrating over the particles’ properties.

Under these two assumptions we can characterize the volume in the neighborhood of a particular point by two quantities: 
1. $\rho$ is the density of particles per unit volume. 
2. $D(m)$, a probability density on the sphere, gives the probability for a particle to be oriented in direction $m$.

With this we can define extinction and scattering coefficients $\sigma_t$, $\sigma_s$, and the phase function $p$:
$$
\sigma_t(\omega)=\rho\int_{S^2}\sigma(m, \omega)D(m)dm
$$
$$
\sigma_s(\omega)=\rho\int_{S^2}\alpha(m,\omega')\sigma(m, \omega')D(m)dm
$$
$$
p(\omega\to\omega')=\frac\rho{\sigma_s(\omega)}\int_{S^2}p_p(m, \omega'\to\omega)\alpha(m,\omega')\sigma(m, \omega')D(m)dm
$$

Now then lets proceed with defining these quantities for a particular type of particles. If we assume that particles are a planar, two-sided flakes, we can define $\sigma$ and $p_p$ as follows:
$$
\sigma(m, \omega)=a|\omega\cdot m|$$
$$p_p(\omega\to\omega')=f_m(m,\omega\to\omega') + f_m(-m, \omega\to\omega')$$
From which we can derive other relevant functions, except albedo. Free albedo allows us to adjust overall phase function to fit a particular model.

#### Generalized SGGX distribution
https://research.nvidia.com/sites/default/files/pubs/2015-08_The-SGGX-microflake/sggx.pdf
We can extend the GGX distribution and its generalization to be usable in microflake theory.
$$\sigma(\omega)=\sqrt {\omega^TS\omega}$$
$$D(m)=\frac 1 {\pi \sqrt S(m^TS^{-1}m)^2}$$
$$S=R[\alpha_x^2, \alpha_y^2, \alpha_z^2]R^T$$
$$S^{-1}=R[\frac 1{\alpha_x^2}, \frac 1{\alpha_y^2}, \frac 1{\alpha_z^2}]R^T$$
$$\bar{m}=R^Tm$$
We can try extend it just like the Generalized Trowbridge–Reitz: 
$$\begin{aligned}
D(m)&=\frac 1 {\pi \sqrt S(m^TS^{-1}m)^{\gamma}}\\
\end{aligned}$$
But note that this naive extension does not produce gaussian distribution in the limit $\gamma\to\infty$. To allow that we need to transform the denominator such that it is in the form $(1+\frac {x^2} a )^a$:
$$\begin{aligned}
D(m)&=\frac 1 {\pi \sqrt S(m^TS^{-1}m)^{2}}\\
&=\frac 1 {\pi \sqrt S (1 + m^TS^{-1}m - 1)^{2}}\\
&=\frac 1 {\pi \sqrt S (1 + \frac {m^TS^{-1}m - 1} {2-1})^{2}}\\
&=\frac 1 {\pi \sqrt S (1 + \frac {m^TS^{-1}m - 1} {\gamma-1})^{\gamma}}\\
\end{aligned}$$
Note that it also agrees with GTR when $S_{33}=1$.

With that last thing we need is to derive $\sigma(\omega)$:
$$
\begin{aligned}
\sigma(\omega)&=a\int_{S^2}|\omega\cdot m|D(m)dm\\
&=a\int_{S^2}\frac {|\omega\cdot m|} {\pi \sqrt S (1 + \frac {m^TS^{-1}m - 1} {\gamma-1})^{\gamma}}dm\\
\end{aligned}
$$

https://cseweb.ucsd.edu/~tzli/cse272/wi2023/lectures/11_microflake.pdf
https://onrendering.com/data/papers/ms16/ms16.pdf
https://cs.dartmouth.edu/~wjarosz/publications/seyb24from-small.pdf
### Multibounce microfacets
https://arxiv.org/pdf/2110.07145
https://sites.cs.ucsb.edu/~lingqi/publications/paper_mbbrdf_arxiv.pdf
https://d1qx31qr3h6wln.cloudfront.net/publications/Position_free_Smith.pdf
https://arxiv.org/pdf/2302.03408

We may consider full RTE at a surface boundary and its neighbouring volume. Given complex index of refraction we can compute absorption rate. If we interpreter surface as microflake volume, we may split flakes into front facing and backfacing and simulate light moving between under and above the surface together with absorption and refraction.

Microfacet theory assumes the facets form a single surface. If we relax this assumption such that facets can be positioned arbitrarily in micro-volume, then we basically get small plane-like dielectric flakes, which opens a possibility for modeling small-scale multi-bounces and subsurface scattering in thin surface volumes.

But its origins are in participating media rendering. It was developed to provide a similar framework to microfacets that allows deriving a valid phase function from some particle distribution and interaction that they have with light.

Fresnel equations and microfacets by themselves can't entirely approximate diffuse light, and I'm not even talking about approximating the rendering equation's output in its entirety. Diffuse light models absolute randomness in scattering distribution, making both $\omega_i$ and $\omega_o$ irrelevant.
When light bounces multiple times, it decorrelates $\omega_i$ and $\omega_o$ directions, making it more and more diffuse. And if the surface is extremely rough and reflective, a lot of bounces will happen, until the ray exits the surface, making it diffuse in nature.

We can evaluate the RTE over the microfacet's volume, bounded between upper and lower depth of the surface. The more bounces we simulate, the better the approximation becomes. Simulating it inside the volume via statistics is much cheaper than full raytracing per each facet, but still quite expensive considering the number of macro-surface intersections.

Following [this paper](https://eheitzresearch.wordpress.com/240-2/) we can simulate random walks in microfacet volumes, and evaluate the RTE at each step. We treat rays that exit the volume as contributing to overall BSDF, and others as part of the random walk.

visible normal distribution function $D_\omega$:
$$D_{\omega}(n)=\frac{(\omega\cdot n)D(n)}{\cos\theta(1+\Lambda(\omega))}$$
Generic phase function:
$$
p(\omega_i\to\omega, n)=\intop\nolimits_{H}f(m, \omega_i\to\omega)(\omega\cdot m)D_{\omega_i}(m)dm
$$

We still assume dielectric interactions for each microfacet, so the paper has only one relevant phase function for us:

$$p(\omega_i\to\omega, n)=\frac{RD_{\omega_i}(h_r)}{4|\omega_i\cdot h_r|} + (\omega\cdot n)\frac{\eta_o^2TD_{\omega_i}(h_t)}{(\eta_i(\omega_i\cdot h_t)+\eta_o(\omega_o\cdot h_t))^2}$$

There are some other models, like Oren-Nayar, Kulla–Conty or Burley, that can similarly restore energy from multiple bounces at the surface, but they are often heuristic or incomplete, which makes this model the most complete.
## Nano-geometry
A near-wavelength geometry detail, that is insignificant to BSDF, but contributes significant color-shifts due to wave-optics. Fine gratings of the surface distort BSDF per wavelength, which creates diffraction patterns.
### Diffraction

https://en.wikipedia.org/wiki/Diffraction

When a wave passes through a slit, it will create interference with itself, whenever measured at some distance from the slit. We can see it by applying [Huygens–Fresnel principle](https://en.wikipedia.org/wiki/Huygens%E2%80%93Fresnel_principle) - each point at the wavefront of planar wave can be treated as a spherical wave. When such wavefront passes through a slit, most of these spherical waves get reflected back, and only those that are between the corners get through. With that there is no compensation for the interference of two spherical waves at the sides of slit, which eventually reveals them at significant distances.

Once we considered how would a slit look, the same principles can be applied to arbitrary aperture. Further more, we can apply [Babinet’s Principle](https://en.wikipedia.org/wiki/Babinet%27s_principle), which basically means that the diffraction pattern for an object and an aperture of the same shape are the same. With that we can apply the diffraction results to any solid object.

[Kirchhoff's diffraction integral](https://en.wikipedia.org/wiki/Kirchhoff%27s_diffraction_formula) is the most general treatment of this phenomena. A bit simpler formular can be obtained by assuming far- and near-field interactions. In particular, far-field result is called Fraunhofer diffraction integral, and is exactly the Fourier transform of the wave function over the aperture. The near-field diffraction is describe by Fresnel diffraction integral and is useful for describing diffraction at nanoscale.

https://eugenedeon.com/
https://ssteinberg.xyz/2024fsdbsdf/steinberg2024_fsd_paper.pdf

Considering Babinet’s Principle, we can split the diffracted field into two parts, covering regions inside and outside aperture.

chatgpt'd
Happens due to wavelength-scale details in surface. For a thin layer, we get phase delay:
$$\delta(\lambda, d, \eta, \theta_t)=\frac{4\pi\ \eta\ d \cos \theta_t}{\lambda }$$
They scale polarized reflection and refraction as follows:

$$r'=\frac{r_1+r_2e^{2i\delta}}{1+r_1 r_2e^{2i\delta}}$$
where $r_1$ and $r_2$ are the entry and exit values for fresnel terms.

iridescence
https://hal.science/hal-01518344/file/paper-small%20%281%29.pdf

https://ssteinberg.xyz/2023rtplt/2023_rtplt_paper.pdf
https://developer.nvidia.com/gpugems/gpugems/part-i-natural-effects/chapter-8-simulating-diffraction
microfacet diffraction
https://inria.hal.science/hal-01515948/file/paper.pdf
wave optics
https://cseweb.ucsd.edu/~ravir/waveoptics.pdf
https://backend.orbit.dtu.dk/ws/files/235458057/wptbsdf.pdf
diffraction shaders
https://www.dgp.toronto.edu/public_user/stam/reality/Research/pdf/diff.pdf

# Layered Materials
https://www.pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF
https://www.pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/Scattering_from_Layered_Materials
https://rgl.s3.eu-central-1.amazonaws.com/media/papers/Jakob2014Comprehensive_2.pdf
https://hal.science/hal-01785457/document
https://arxiv.org/pdf/2110.07145
https://diglib.eg.org/items/fe183de1-de86-41b7-baf3-1efe8521c8c0
Until that point we only considered a uniform surface boundary. Having that foundation, we can extend it to multiple layers. 
Let us model each layer as a thin participating media of depth $d$, with upper boundary described by BSDF $f_l$, and a phase function $p_l$, each carrying the necessary parameters to be described with models for a single surface interface above. 
With this we can express radiance exiting a single layer as follows:
$$T=\left[R_l^{top}\ T_l^{bot}\atop T_l^{top}\ R_l^{bot}\right]$$
$$Q_l=\left[Q_l^{top}\atop Q_l^{bot}\right]$$
$$L_l=\left[L_l^{top}\atop L_l^{bot}\right]$$
$$L_l=TQ_l$$
Where
* $L_l^{top}$ and $L_l^{bot}$ are the radiance exiting the layer at the top and bottom
* $Q_l^{top}$ and $Q_l^{bot}$ are the radiance entering the layers, 
* $R^{top}$ and $R^{bot}$ as the reflected fraction of radiance from top and bottom.
* $T^{top}$ and $T^{bot}$ are the transmitted fractions between boundaries from top and bottom to the other side.
* $L_l$ is the vector of exiting radiance.
* $Q_l$ is the vector of entering radiance.
* $T$ is the Transfer matrix

We can compose two such layers using *adding equations*, which describe how two combine multiple transfer matrices into a single one:
$$R^{top}=R^{top}_1+T^{bot}_1(I-R^{top}_2R^{bot}_1)^{-1}R^{top}_2T^{top}_1$$
$$R^{bot}=R^{bot}_1+T^{top}_1(I-R^{bot}_1R^{top}_2)^{-1}R^{bot}_1T^{bot}_2$$
$$T^{top}=T^{top}_2(I-R^{bot}_1R^{top}_2)^{-1}T^{top}_1$$
$$T^{bot}=T^{bot}_1(I-R^{top}_2R^{bot}_1)^{-1}T^{bot}_2$$
Getting $T$ in general requires computing multiple bounces, which is expensive and often does not yield. We can get arbitrarily fine approximation by choosing finitely small $\Delta d$, where we can neglect multiple scattering, and apply *adding-doubling* algorithm to achieve desired layer depth.
The only issue with this approach is that it disregards the volumetric scattering by phase functions, and essentially replaces them by iteration of reflections and transmittance over the depth of the layer, which may have a significant impact for thick layers.

# Emission
https://www.taylorfrancis.com/books/edit/10.1201/9781003098690/phosphor-handbook-ru-shi-liu-xiaojun-wang?utm_source=chatgpt.com
https://www.cambridge.org/core/books/abs/classical-optics-and-its-applications/ewaldoseen-extinction-theorem/71F7EF2196FBAEF30C650A38E3C69FDF?utm_source=chatgpt.com
Generally emission is a distribution over the ray state.
We can split total emission $L_e$ by the nature of energy used for [emission](https://en.wikipedia.org/wiki/Luminescence):
* $L_h$ emission due to [temperature](https://en.wikipedia.org/wiki/Black-body_radiation) or its [change](https://en.wikipedia.org/wiki/Thermoluminescence).
* $L_a$ emission due to [earlier absorption of light](https://en.wikipedia.org/wiki/Photoluminescence), including [ionization](https://en.wikipedia.org/wiki/Radioluminescence).
* $L_m$ emission due to [mechanical action](https://en.wikipedia.org/wiki/Mechanoluminescence).
* $L_c$ emission due to [chemical reaction](https://en.wikipedia.org/wiki/Chemiluminescence).
* $L_s$ emission due to static electric field, including [electric current](https://en.wikipedia.org/wiki/Electroluminescence) and [Cherenkov radiation](https://en.wikipedia.org/wiki/Cherenkov_radiation).
These categories can be split further, based on particular scale (high/low energy interaction) or mechanism.
Thus we can split the total emission by its nature:
$$L_e = L_h+L_a+L_m+L_c+L_s$$
Almost all of the emission sources are defined as a distribution over ray state (wavelength, polarization, direction), and heavily depend on material properties and are time-varying.

###  Thermal emission

If we want to be even more physically accurate, we can define the $L_e$ and $Q$ functions based on thermal equilibrium or radiative equilibrium, which is "the total thermal radiation leaving an object is equal to the total thermal radiation entering it". Thus we can define them as follows:
$$L_h=B\left(\lambda, T\right)$$
Where $B(\lambda,T)$ is the blackbody radiance of the object, where $T$ is the temperature of the object. Since we assume equilibrium it is equal to the environment's thermal radiance, which we can assume anything. 
The $B(\lambda,T)$ itself is defined as:
$$B(\lambda,T)=\frac{2hc^2\lambda^{-5}}{e^{\frac{hc}{\lambda k_{B}T}}-1}=\frac{a\lambda^{-5}}{e^{b(\lambda T)^{-1}}-1}, a=2hc^2, b=\frac {hc}{k_B}$$

Of them only $L_h$ depends on temperature $T$ and its gradient.
### Chemical emission
### Mechanical emission
### Electric emission
### Photoluminescence

chatgpt'd

$$\int_0^{t} \int_0^{\infty} f_e(\lambda, \lambda_{in}, t, P, \omega) d\lambda_{in} dt$$

Of them only $L_a$ are due to almost instantaneous interaction.
Of them only $L_a$ is dependent on incoming light, and thus need to preserve energy.

We may also add physically accurate light emission for volumes and surfaces due to absorption of the incoming light. The definition of radiance due to photoluminescence:
$$L_p(x,\omega_{out},\lambda_{out})=\intop\nolimits_{S^2}\intop_{0}^{\infty}\eta_{PL}(x,\omega_{out},\lambda_{in}\to\lambda_{out})\sigma_{PL}(x,\omega_{out},\lambda_{in})L(x,\omega,\lambda_{in})d\lambda_{in}d\omega$$
Where:
* $\eta_{PL}(x,\lambda_{in}\to\lambda_{out})$ is the conversion rate at point $x$ from wavelength $\lambda_{in}$ to $\lambda_{out}$.
* $\sigma_{PL}(x,\lambda_{in})$ is the absorption rate at point $x$ for a wavelength $\lambda_{in}$.

$\eta_{PL}$ also has normalization constraint:
$$\intop_0^{\infty}\frac{\lambda_{in}}{\lambda_{out}}\eta_{PL}\left(\lambda_{in}\to\lambda_{out}\right)d\lambda_{out}\le1$$
https://inria.hal.science/hal-01818826/document
https://www.reddit.com/r/GraphicsProgramming/s/nAGtEgcWPm
### Total emission

We write down total re-emission for volumes and objects as follows:
$$Q_a=(1-\eta_v)B_{\lambda}(T) + \eta_v\intop\nolimits_{S^2}Ld\omega$$
In the same manner is defined a surface re-emission term:
$$Q_{surf}=(1-\eta_s)B_{\lambda}(T)+\eta_s\intop\nolimits_{S^2}(n\cdot\omega)f_eLd\omega$$



# Subsurface scattering
A particular class of lighting effect permits reformulation, that allows for cheaper simulations.

subsurface scattering
https://users.cg.tuwien.ac.at/zsolnai/wp/wp-content/uploads/2014/12/ssss.pdf
https://eugenedeon.com/pdfs/zv2020.pdf

# Visibility

When we talked about RTE, and specifically Rendering equation part of it, we needed to integrate over incoming light. That was possible to express either as choosing a direction where it comes from, or a point on another surface that is visible from the current one.
This means that visibility function between two points $V(x,y)$ is essential for rendering equation and basically encapsulates most of the computational work in complex scenes, as intersection starts to dominate the ray tracing. This function has the expected property of reciprocity:
$$V(x,y)=V(y,x)$$
We can reformulate visibility through an occlusion function $V(x, \omega, d)$, that computes how far is the first hit for the point $x$ in the direction $w$: 
$$v(x,\omega, d)=\begin{cases}
    1 & \text{if } x+t_{hit} \omega <d \\
    0 & \text{otherwise}
\end{cases} $$
It essentially simply replaces second point with a direction and a distance to it.
The soft visibility function arises when we marginalize over directions, spatial neighborhoods, uncertain geometry or other information:
Ambient occlusion is marginalization over directions at the infinite distance.

 $$v(d)=\mathbb E[V(d)] =P(D>d)=1-F_D(d). $$
Let the first intersection distance be

 $$D(x,\omega)=\inf\{t>0:x+t\omega\in\mathcal S\}. $$

Then

 $$\boxed{ V(x,\omega,d)= \begin{cases} 1,&d<D(x,\omega),\\ 0,&d\geq D(x,\omega). \end{cases} } $$
 Since

$$ V(x,y)=V(x,m)V(m,y), $$
Since visibility is a step function,

$$\boxed{ D(x,\omega)=\int_0^\infty V(x,\omega,d)\,dd. } $$

Then two points are visible when distance between them agrees with occlusion function:
$$v(x,\omega)=v(y,-\omega)=||x-y||$$
Whats interesting is that we can factorize it in terms of subsets of scene. Suppose the scene consists of objects
$$ \mathcal S=\bigcup_{i=1}^N\mathcal S_i. $$
Define the first-intersection distance considering only object $i$: 
$$D_i(x,\omega)= \inf\{t>0:x+t\omega\in\mathcal S_i\}. $$Then the actual first-intersection distance is
$$\boxed{ D(x,\omega)=\min_i D_i(x,\omega). } $$
Consequently, visibility factorizes multiplicatively:
$$v(x,\omega, d)=\prod_i v_i(x,\omega, d)$$
This means we can precompute these functions for subsets of the scene and compose them hierarchically.
We can marginalize over directional part and retain "elevation" relative to the surface normal as input. Since it is part of the surface radiance integral, keeping the cosine term as input is useful as we already should have it available.
we can marginalize over the remaining cosine term and get ambient occlusion at infinity.

### **3. Non-exponential radiative transfer**

There is a paper remarkably close to what we are discussing:

[**A Radiative Transfer Framework for Non-Exponential Media**](https://benedikt-bitterli.me/nec/?utm_source=chatgpt.com) — Bitterli et al., SIGGRAPH Asia 2018.

The authors explicitly start with binary visibility in realizations of random geometry and derive continuous transmittance by ensemble averaging:

\[ T(x,y)=\mathbb E_{\mathcal S}[V_{\mathcal S}(x,y)]. \]

They investigate correlated obstacles, parametric free-flight distributions, reciprocity and bidirectional transport.

DOI+1
[12/4/2026 5:25 PM] Roman Храновський: General occlusion function is v(x,w,d)={d<D}, where d is any hit distance, its marginals, extinction coeff  
[12/4/2026 5:26 PM] Roman Храновський in reply to Roman Храновський:  
> ‎⁨General occlusion function is v(x,w,d)={d<D},...  
Its gradients basically track occlusion edges?  
[12/4/2026 5:33 PM] Roman Храновський: A Radiative Transfer Framework for Non-Exponential Media — Bitterli et al., SIGGRAPH Asia 2018.  
[12/4/2026 6:04 PM] Roman Храновський in reply to Roman Храновський:  
> ‎⁨General occlusion function is v(x,w,d)={d<D},...  
Can be factorized into per object functions exactly  
[12/4/2026 7:06 PM] Roman Храновський: Spherical harmonics do fourier over the aphere basically, right? Maybe we can try also wavelet so that its better at sharp radiance?  
[12/4/2026 7:35 PM] Roman Храновський in reply to Roman Храновський:  
> ‎⁨General occlusion function is v(x,w,d)={d<D},...  
Similarly, V(x,y) is visibility function between two points, that is also quite useful  
[12/4/2026 8:22 PM] Roman Храновський in reply to Roman Храновський:  
> ‎⁨General occlusion function is v(x,w,d)={d<D},...  
track upper bound on D as well

We can factorize the connection into

\[ \boxed{ V(x,y)= V_i(x,y)V_j(y,x)V_{\mathrm{rest}}(x,y). } \]

This assumes distinct objects and consistent exclusion of the endpoints.

Visibility has a particularly useful property that radiance generally does not: **reciprocity**.

\[ V(x,y)=V(y,x). \]

This allows us to construct a symmetric visibility approximation from independently maintained local representations at both endpoints. We can also exploit the fact that visibility along a segment can be decomposed into visibility along its subsegments.
### Interpreting visibility through optical depth

Another useful transformation is

\[ \tau(x,\omega,d)=-\log S(x,\omega,d). \]

Our midpoint approximation then becomes additive:

\[ \widetilde\tau(x,y)= \tau(x,\omega,d/2)+ \tau(y,-\omega,d/2), \]

\[ \widetilde V(x,y)=e^{-\widetilde\tau(x,y)}. \]

This resembles volumetric transmittance. We can interpret the local visibility representation as an effective statistical extinction field.

In the simplest model,

\[ S(x,d)=e^{-\sigma_x d}, \]

we need only **one scalar per surface sample**, and obtain

\[ \boxed{ \widetilde V(x,y)= \exp\left(-d\frac{\sigma_x+\sigma_y}{2}\right). } \]

This is equivalent to approximating the optical-depth integral by the trapezoidal rule under a local extinction-field model.
# Camera
The cameras are built using multiple lenses, with a "pinhole" in between and a sensor at the end. While its not strictly necessary for creating images, in practice it allows for better exposure times, improved sharpness and zoom capabilities. But that's achievable with a single lens and creates additional problems or imperfections like chromatic abberation, small FoV angles, barrel distortion. Let's dig deeper.

When we are exposing our sensor to scene light, without any additional lenses or even pinholes, the light will come from all directions at once, which will basically give us average illumination from every direction. To fix that we can put our sensor in a box in front of a small hole that would pass light through. Since now it restricts the incoming directions of light, we can get a much less blurred image. Each viewing direction has a smaller footprint on the sensor and by making it proportional to the size of a single sensor, we can get the sharpest possible image in that sense. 

Besides the shape and size of a sensor, now we introduced three more parameters - distance to the pinhole, shape of the pinhole and its area. \[illustration] Distance primarily controls field of view (FoV). Size of the pinhole affects sharpness and exposure - the larger aperture, the more light passes, but at the cost of larger footprint on the sensor, which blurs the image. The shape of the aperture is not really impactful on quality of the image, but can give stylistic control for some effects which are relevant when lenses enter the model.

A technical problem we may face is diffraction. \[illustration] Once pinhole is *too* small (comparable to the wavelength), wave nature of light starts to impact our image. At this scale the wave that is passing through will get spread into a cone with distinct diffraction pattern, which will blur the image.

There are other problems, but they are more about artistic control, like keeping high exposure with low exposure time, have adjustable focus point, wider (panoramic) angles. Larger pinholes also can increase vignetting. \[illustration]

So the first improvement to this is adding a focusing lens after the pinhole. Now the focus length of the lens gives us more control, and since it can stay much closer to the actual pinhole, it helps with capturing more light. This also creates such effects as depth of field and bloom, which are usually undesired, but give artistic control. The lens also may have multiple inner reflections with creates lens flare. And the refraction behavior at the edges may introduce chromatic abberation due to dispersion. \[illustration]

To compensate for these effects cameras use multiple lenses of different shapes, with different materials and coatings, that would effectively "cancel-out" the distortions and capture more light. This also means that there are now *two* apertures - the entrance aperture defined by the shape of the first lens in the system, and aperture stop in the middle of the system. The first one is generally large and is the reason why they can capture more light. But that's still too much, so it needs another aperture that would act as an actual pinhole.

The addition of multiple lenses makes the overall system quite complicated. Each element is now subject to inner reflections, dispersion, etc. The tube inside which the whole system is placed, as well as different mountings and mechanical parts that adjust the lenses, also contribute to the darkening and inner reflections. All of that makes simulation of actual cameras a tricky problem.

Some cameras also involve mirrors, which are used to guide incoming light in a particular direction (like along the phone body). But usually all they do is change direction of the [optical axis](https://en.wikipedia.org/wiki/Optical_axis), which does not affect the actual output image. Only for some specific cases like [catadioptric systems](https://en.wikipedia.org/wiki/Catadioptric_system) they are actually used to form the image, usually as a kind of counterpart to lenses. We can mostly ignore it, simulate as a kind of inverse aperture (block light instead of passing through), or approximate as a regular lens.

All of that motivates the following model \[illustration]:
1. Camera consists of a list of lenses, an aperture in between and a sensor plane at the end.
2. Each element has some definite shape, size, material, relative position and orientation.
3. Lens material is a combination of the lens itself as well as different coatings.

It is quite complete and more than enough to simulate all camera-related effects observable in everyday consumer cameras.
https://resources.mpi-inf.mpg.de/lensflareRendering/pdf/flare.pdf
### Paraxial approximation
Direct simulation of all the physics is really non trivial and computationally expensive. But the actual lens systems are much more determined than some generic scene:
1. Distances that the light travels between collision events are relatively small.
2. The rays do not deviate too much from the optical axis.
3. The system is mostly rotationally symmetric along the optical axis.

All of these conditions justify multiple approximations:
1. The simulation can use near-field approximations.
2. All the angles are small, so sine and cosine can be replaced with small-angle approximations (a truncated Taylor series).
3. The simulation can be evaluated in a single plane along the optical axis.

https://www.ee.bilkent.edu.tr/~haldun/publications/ozaktas074.pdf
https://aaronlemmer.com/uploads/frac-fourier-xform.pdf
https://kilyos.ee.bilkent.edu.tr/~billur/publ_list/or94.pdf
https://disp.ee.ntu.edu.tw/class/The%20Fractional%20Fourier%20Transform%20and%20Its%20Applications.pdf
### Spectrum to RGB

https://larswander.com/writing/spectral-ray-tracing/
Our definitions are wavelength-dependent, but our eyes have a different response for each of the wavelengths. Thus before displaying we need to compute the response for R, G, and B of our eyes.
Given some intensity distribution $L(\lambda)$, we need to compute spectral power distribution $S(\lambda)$ with the following formula:
chatgpt'd
$$S(\lambda)=\int_{A}\int_{\Omega} L(x,\omega,\lambda)(\omega\cdot n)d\omega dx$$
Where $A$ is the area of the pixel, $\Omega$ is aperture area, and $n$ is the direction of view.
This incoming spectra, according to [Grassmann's laws](https://en.wikipedia.org/wiki/Grassmann%27s_laws_(color_science)), can be projected into some basis $\bar c_i(\lambda)$, where each basis function corresponds to the photosensitivity of each sensor $i$. The color component $C_i$ is then the projection, defined via the integral inner product:
$$C_i=\int_0^{\infty}S(\lambda)\bar{c}_i\left(\lambda\right)d\lambda$$
The $\bar c_i(\lambda)$ functions itself must be normalized to have equal area:
$$\int_0^{\infty}\bar{c}_i\left(\lambda\right)d\lambda=\int_0^{\infty}\bar{c}_j\left(\lambda\right)d\lambda$$

The basis usually corresponds to RGB space, denoted as $\overline{r}\left(\lambda\right)$, $\overline{g}\left(\lambda\right)$, $\overline{b}\left(\lambda\right)$.
RGB basis functions can be approximated through XYZ color space as a mixture of two-sided Gaussians $g$:
$$\begin{aligned}\overline{x}\left(\lambda\right)&=1.056g(\lambda,599.8,0.0264,0.0323)\\
&+0.362g(\lambda,422,0.0624,0.0374)\\
&-0.065g(\lambda,501.1,0.049,0.0382)\end{aligned}$$
$$\overline{y}\left(\lambda\right)=0.821g(\lambda,568.8,0.0213,0.0247)+0.286g(\lambda,530.9,0.0613,0.0322)$$
$$\overline{z}\left(\lambda\right)=1.217g(\lambda,437,0.0845,0.0278)+0.681g(\lambda,459,0.0385,0.0725)$$
Where the $g$ gaussians are defined as follows:
$$\tau(x,\mu,\tau_1,\tau_2)=\begin{cases}
    \tau_1 & \text{if } x<\mu \\
    \tau_2 & \text{otherwise}
\end{cases}$$
$$g(x,\mu,\tau_1,\tau_2)=e^{-\frac{\tau^2(x-\mu)^2}{2}}$$
They directly correspond to the photosensitivity of our eyes. They need to be linearly transformed into RGB space:
$$\left[\array{\bar r\cr \bar g\cr \bar b}\right]=\left[\matrix{0.49 & 0.31 & 0.2\cr 0.17697 & 0.8124 & 0.01063\cr 0 & 0 & 0.99}\right]^{-1}\left[\array{\bar x\cr \bar y\cr \bar z}\right]$$

![[chrome_VOI1ndezrZ_1758182559.png]]
https://youtu.be/wA1KVZ1eOuA?si=vBoEcSDCgD2pVAGd
https://en.wikipedia.org/wiki/CIE_1931_color_space
### RGB to spectrum
https://graphics.geometrian.com/research/spectral-primaries.html
https://arxiv.org/pdf/2306.11464
https://dl.acm.org/doi/10.1145/3588432.3591565
https://cg.ivd.kit.edu/publications/2015/spectrum/paper-preprint.pdf

We also need inverse transformations to transform an rgb material color into spectral distribution. But it is inherently underdetermined problem, since multiple spectra can result in the exact same measured color, which is called metamerism. Thus we can transform an rgb value into spectra only up to some metamerism parameter $m$. Lets say the operator $S\{C\}$ transforms the rgb value $C=[r,g,b]$ into a family of spectra $S(\lambda; m)$, such that:
$$\int_{0}^{\infty}S(\lambda;m)\bar c_i(\lambda)d\lambda=C_i$$
Since metamers produce the same color, while having different spectra, for two metamers $m_1$ and $m_2$ we have the constraints:
$$\int_{0}^{\infty}S(\lambda;m_1)\bar c_i(\lambda)d\lambda=\int_{0}^{\infty}S(\lambda;m_2)\bar c_i(\lambda)d\lambda$$
$$S(\lambda, m_1)\neq S(\lambda, m_2) \text{, for any } m_1\neq m_2$$
It is also required that, in vicinity of $C$ for some constant $m$ the spectra varies smoothly.

We can represent correlation between the basis functions with Gram matrix:
$$G_{ij}=\int_{0}^{\infty} \bar c_i(\lambda)\bar c_j(\lambda)d\lambda$$
In case of completely orthogonal basis, it will be a diagonal matrix.
With this we can represent all metameric as follows:
$$S(\lambda;m)=\bar c^TG^{-1}C+m(\lambda)$$
Where $m(\lambda)$ represents the metameric component of the spectra. It must be orthogonal to all basis functions, so that it does not change the projections:
$$\int_{0}^{\infty}m(\lambda)\bar c_i(\lambda)d\lambda=0$$
Since $m(\lambda)$ is still a continuous function, it requires an infinite dimensional basis to be represented exactly by some parametric model. Lets say we want to represent that residue as a sum over orthogonal basis functions $\phi_k$, with arbitrary weights $a_k$:
$$m(\lambda)=\sum_{i=0}^{k} a_i\phi_i(\lambda)$$
We can construct such a basis from an arbitrary initial basis $\bar \phi_k$:
$$\phi_k=\bar \phi_k-(G^{-1}\int_0^{\infty}\bar c(\lambda)\bar \phi_k(\lambda)d\lambda)\cdot \bar c$$
For exact precision we need $k\to\infty$. To avoid limiting case, we must restrict ourselves to some subdomain of metameric spectra, that is covered by first $k$ terms of our sum. 

We can derive a value $k$ for a given quantization step $\Delta_\lambda$, that is exactly representable with some numeric datatype, like `uint8`. Lets say we use Fourier basis as initial to represent $m$:
$$\bar \phi_k(\lambda)=a_k\sin(2\pi k\lambda)$$
If we require to only represent wavelengths in an interval $\lambda\in[\lambda_{min},\lambda_{max}]$, we can make basis normalized:
$$\bar \phi_k(\lambda)=a_k\sin(2\pi k\frac {\lambda-\lambda_{min}} {L})$$
$$L=\lambda_{max}-\lambda_{min}$$
Span of relevant wavelengths is defined by the original basis functions, such that they have at least $p$% of mass in that span. Given some mass function $w_i$ for each $c_i$, we can define normalized mass distribution function $f_i$:
$$f_i(\lambda)=\frac {w_i(\lambda)}{\int_0^{\infty}|w_i(\lambda')|d\lambda'}$$
Then we can define a set of highest density regions $H_{p,i}$ as follows:
$$\int_{H_p}|f_i(\lambda)|d\lambda=p$$
Then the span is defined as $\left[min \bigcup_{i} H_{p,i}, max \bigcup_{i} H_{p,i}\right]$. Or if we are ok with disjoint span, we can pick the union itself as the span. For RGB basis, [span](https://en.wikipedia.org/wiki/Visible_spectrum) is $[380,750]$ nm.

We can resolve frequency only up to quantization in $\lambda$, which gives a Nyquist relation between $\Delta_\lambda$ and $k$:
$$k<\frac L {2\Delta_\lambda}$$
For values of $C_i$, we can resolve oscillation only if samples differ by at least that quantization step $\Delta_c$:
$$
|w'(\lambda)|_{max}\Delta_\lambda>\Delta_c
$$
$$|w'(\lambda)|_{max}=\frac {2\pi k|a_k|} {L}$$
$$k>\frac {L\Delta_c}{2\pi |a_k|\Delta_\lambda}$$
Which means representable $k$ band is:
$$\frac {L\Delta_c}{2\pi |a_k|\Delta_\lambda} <k<\frac L {2\Delta_\lambda}$$
Labeling $A_{max}$ as supremum of the sequence $|a_k|$, we get:
$$\frac {L\Delta_c}{2\pi A_{max}\Delta_\lambda} <\frac {L\Delta_c}{2\pi |a_k|\Delta_\lambda} <k<\frac L {2\Delta_\lambda}$$
Assuming that sequence $a_k$ is monotonically decreasing, we can safely ignore the $k$ term if it is too small to be representable. Thus for any $a_i$ for $i$ below $k$:
$$|a_i|>\frac {\Delta_c} 2$$
Which we can reuse for $k$ bounds:
$$\frac {L\Delta_c}{2\pi A_{max}\Delta_\lambda} <\frac {L\Delta_c}{2\pi |a_k|\Delta_\lambda} <\frac {L}{\pi\Delta_\lambda} <k<\frac L {2\Delta_\lambda}$$
Thus we can pick one of two middle points as compromise between frequency accuracy, slope accuracy, and performance:
$$k=\frac {L\Delta_c}{4\pi A_{max}\Delta_\lambda}+\frac L {4\Delta_\lambda}
=\frac L {4\Delta_\lambda}(\frac {\Delta_c}{\pi A_{max}}+1)$$
$$k=\frac {L}{2\pi\Delta_\lambda}+\frac L {4\Delta_\lambda}
=\frac L {\Delta_\lambda}\frac {2+\pi}{4\pi}$$
Or, equivalently, we can fix number $k$ and derive suitable $\Delta_\lambda$ for discretization on interval $L$:
$$\Delta_\lambda=\frac L {k}\frac {2+\pi}{4\pi}$$
For `f32` and `uint8`, two most common formats on GPU, quantization error is the following:
$$\Delta_{f32}=1.175*10^{-38}$$
$$\Delta_{uint8}=\frac 1 {2^{8}-1}$$
#### Reflectance spectra
If the rgb value describes reflectance additional constraints are required:
* Spectra must be energy preserving:
$$S(\lambda; m)\in [0,1]$$
* For some unpolarized white light illumination spectra $S_w$ we get the corresponding reflected color spectrum:
$$\int_{0}^{\infty}S(\lambda;m)S_w(\lambda)\bar c_i(\lambda)d\lambda=C_i$$

The transform $S$ may just map $C$ to some other parameter space describing the spectra in a more complete sense, in which case we would prefer it to be linear, so that we can interpolate in this space and expect the interpolated spectra to correspond to interpolated color.

The "white light" is standardized to be described by a $D_{65}$ distribution, the [standard daylight illuminant](https://en.wikipedia.org/wiki/Standard_illuminant#Illuminant_series_D). Thus, by definition, the white color must correspond to $D_{65}$'s distribution.

To pick some metamer $m$ we can additionally constrain it to be varying as little as possible. That is motivated by observation that many materials, especially natural, have smooth spectrum.
#### Emission spectra?

### Antialiasing
https://www.iryoku.com/aacourse/
https://www.reddit.com/r/GraphicsProgramming/s/f26q2kQi56
stochactic filtering/AA https://www.shadertoy.com/view/mtXcDN
TAA FXAA MSAA, Stochastic AA
### Depth of field

Depth of Field (DoF) is lens artifact, caused by misplaced imaging plane relative to focus point.
Due to that we see a blurred image.
https://blog.demofox.org/2018/07/04/pathtraced-depth-of-field-bokeh/
### Motion blur
In addition to sensor area, aperture and wavelength integrals required for wavelength-to-rgb conversion for a camera, we also need to integrate over exposure time to get motion blur effects, and... well... total exposure.
https://raytracing.github.io/books/RayTracingTheNextWeek.html#motionblur
ema motion blur https://chatgpt.com/c/6b11d5e0-d0a8-83eb-b214-b6ca02e0ba35
Let \(L(x,t)\) be the radiance arriving at pixel \(x\) at time \(t\), and \(S(t)\) be the shutter response, normalized to integrate to one.

Then the motion-blurred image is

\[ B(x)=\int_{t_0}^{t_1}S(t)L(x,t)\,dt. \]

Suppose we already have a rendered image and a constant screen-space velocity \(v\). Assuming radiance remains constant along the motion trajectory,

\[ L(x,t)=L_0(x-vt). \]

For a normalized shutter interval,

\[ B(x)=\int_0^1 L_0(x-vt)\,dt. \]

This is effectively a convolution with a line-shaped kernel.
We do not actually need to assume constant velocity. We can define a time-dependent transport map

\[ T_t(y):\mathbb R^2\rightarrow\mathbb R^2, \]

which maps a reference image position \(y\) to its position at time \(t\).

Assuming invertibility and constant transported radiance,

\[ L(x,t)=L_0(T_t^{-1}(x)). \]
Instead of gathering radiance at each destination pixel, we could propagate existing surface samples forward through time.

For an invertible, differentiable transport map, the equivalent integral is

\[ B(x)= \iint S(t)L_0(y) |\det J_{T_t}(y)| \delta(x-T_t(y))\,dy\,dt. \]

The determinant accounts for the changing projected area of the transported image elements.

We can sample a source position \(y\), sample a time \(t\), and splat its contribution at \(T_t(y)\).

All three effects can be expressed as integration over additional sampling dimensions.

| Effect              | Sampled variable  | Dimension |
| ------------------- | ----------------- | --------- |
| Antialiasing        | Subpixel position | 2         |
| Motion blur         | Shutter time      | 1         |
| Depth of field      | Aperture position | 2         |
| Diffraction bloom   | PSF displacement  | 2         |
| Spectral dispersion | Wavelength        | 1         |
The **shutter response** \(S(t)\) describes how much light contributes to the final image at each moment during the exposure interval.

A physical camera integrates incoming light while its shutter is open. However, not every moment necessarily contributes equally.

For rendering, we usually normalize the shutter response:

\[ S(t)\geq 0,\qquad \int S(t)\,dt=1. \]

Then the motion-blurred radiance is simply a weighted temporal average:

\[ B(x)=\int S(t)L(x,t)\,dt. \]

**Common shutter responses**

Box

Every moment contributes equally. Conventional motion blur.

Triangular

Emphasizes the middle of the exposure.

Gaussian

Smoothly fades toward the ends of the exposure.

Asymmetric

Emphasizes more recent positions, producing a directional trail.

These are illustrative response shapes; each would be normalized before integration.

The normalization constant of the shutter response is essentially the **effective exposure duration**, assuming aperture, optical transmission and sensor sensitivity remain fixed.

Let \(s(t)\) be the unnormalized shutter response. The accumulated sensor signal is proportional to

\[ E(x)=\int s(t)L(x,t)\,dt. \]

Define

\[ Z=\int s(t)\,dt. \]

Then the exposure-normalized radiance is

\[ \boxed{ B(x)=\frac{E(x)}{Z} =\frac{\int s(t)L(x,t)\,dt}{\int s(t)\,dt} } \]

For an ideal shutter that is either fully open or closed, \(Z\) is simply the exposure duration.

A real camera can compensate for exposure through analog gain, digital gain or subsequent image processing. However, dividing by exposure does not undo sensor saturation or photon noise. Longer exposures collect more photons and generally produce more accurate radiance estimates for static scenes.

Dynamic shutter response

There is no mathematical requirement for the shutter response to be fixed. We could make it dependent on time, pixel position, motion, radiance or even the uncertainty of our radiance estimate:

\[ s=s(x,t). \]

Then

\[ \boxed{ B(x)= \frac{\int s(x,t)L(x,t)\,dt} {\int s(x,t)\,dt} } \]

This effectively gives every pixel its own temporal reconstruction filter.

https://chatgpt.com/c/6b0f12ef-f1ac-83eb-810d-bb110e8313eb
### Lens flare

https://www.youtube.com/watch?v=IbJfZS0o2kg&ab_channel=GameDevelopersConference
### Bloom
https://www.youtube.com/watch?v=QWqb5Gewbx8&ab_channel=AngeTheGreat
https://www.reddit.com/r/GraphicsProgramming/s/m5DX1ToVp6

Under Fraunhofer diffraction, the point spread function (PSF) of an optical system is

\[ K(\omega)=\frac{1}{Z}|\mathcal F[A](\omega)|^2, \]

where \(A\) is the aperture function, potentially complex-valued to account for phase shifts and optical aberrations, and \(Z\) normalizes the kernel.

The resulting image is

\[ B(x)=\int_{\mathbb R^2}L(x-\omega)K(\omega)\,d\omega. \]

Here, \(L\) is the original HDR image.
We can go further and avoid computing the Fourier transform explicitly.

By definition,

\[ \mathcal F[A](\omega) = \int A(u)e^{-2\pi i\omega\cdot u}\,du. \]

Its squared magnitude can be expressed as a double integral:

\[ \begin{aligned} |\mathcal F[A](\omega)|^2 &= \iint A(u)\overline{A(v)} \\ &\qquad\cdot e^{-2\pi i\omega\cdot(u-v)} \,du\,dv. \end{aligned} \]

For a real-valued aperture, the imaginary component cancels:

\[ \boxed{ |\mathcal F[A](\omega)|^2 = \iint A(u)A(v) \cos(2\pi\omega\cdot(u-v))\,du\,dv } \]

Suppose \(A\geq 0\), and define

\[ p(u)=\frac{A(u)}{C}, \qquad C=\int A(u)\,du. \]

We then obtain

\[ |\mathcal F[A](\omega)|^2 = C^2\mathbb E_{u,v\sim p} \left[ \cos(2\pi\omega\cdot(u-v)) \right], \]

where \(u,v\) are independent.
### Tonemapping
https://chatgpt.com/c/6b0f12ef-f1ac-83eb-810d-bb110e8313eb
Tries to solve brightness imbalance of the image with minimal visual impact.

gi can be useful. The eye/camera are not exactly infinitesimal, so the accepting point gathers light from multiple directions, affecting overall visual effect. Physically_Based_Tone_Mapping

![[Pasted image 20261204153006.png]]

Global Tone Mapping

Scale and Clamp • Reinhard • Filmic • ACES 1.3 & 2.0 • AgX • Khronos PBR Neutral Tone Mapper • GT Tone Mapping • GT7 Tone Mapping

Localized Tone Mapping

• Bilateral Grid [Patry 21] • GI-Based local tone mapping [McAuley 18]

Per-channel Mapping
• Scale and Clamp • Reinhard • Filmic (Hable's, AMD) • GT Tone Mapping

Color Volume Mapping
• ACES 1.3 & 2.0 • AgX • Khronos PBR Neutral Tone Mapper • GT7 Tone Mapping
CVM = Color Volume Mapping

Here we compare several tone mapping approaches: – ACES 1.3 (mapping 0.18 to 18 nits) – ACES 2.0 (mapping 0.18 to 18 nits) – AgX (from https://github.com/EaryChow/AgX) – Khronos PBR Neutral Tone Mapper (from https://github.com/EaryChow/AgX) – GT Tone Mapping – GT7 Tone Mapping

We reconstructed adaptation into two stages of the auto-exposure mechanism in our implementation. Short-term adaptation is modeled after the pupil and neural gain mechanisms. By limiting its range, it offers a faster onset to handle sudden changes, such as entering a tunnel. Long-term adaptation is modeled after changes in receptor sensitivity. It progresses so gradually that it goes largely unnoticed, yet it covers a very broad range. Note: The pupil's adjustment range is approximately 3-4 EV, but it is expanded somewhat through the local adaptation of neural gain control. The effective range of receptors is also adjusted, accounting for the dynamic range of luminance as it appears in-game, though the real effective range is said to reach 10 log units for rods and cones combined.

So long-term adaptation requires much higher stability. Luminance measurement from the frame buffer is highly accurate and flexible, but its scope is inherently limited to the in-game camera frustum.
To capture a broader context, we also reference the luminance and color from interpolated light probes, sky-dome luminance and color, and direct sunlight illuminance and color — just as photographers need an exposure meter to know scene-wide information. We use fixed weights to mix them for each exposure and whitebalance separately. Note: Sky visibility is derived from spherical harmonics–based ambient occlusion, which estimates the visibility of both the sky-dome and sunlight at each local position.
![[Pasted image 20261204152236.png]]

Auto White Balance • Using the same mechanism as auto-exposure – Control color temperature and delta instead of luminance – Gradually adapt the scene's color temperature to D65 • Measurement of scene color – Using the same multiple references as auto-exposure – Adding a virtual light for references to stabilize measurement • Adaptation logic – Adapted using similar adaptation logic to avoid abrupt changes – Limits based on the AWB specifications of actual cameras We use the same mechanism as auto-exposure, but instead of controlling luminance, we control the scene’s color temperature and delta. The goal is to slowly adapt the scene’s color tone to match D65, which is the standard daylight white. To measure the color of the scene, we use multiple references—just like in autoexposure. Since a measurement result becomes unstable at night, we add a faint virtual light to improve the results. The adaptation logic is similar to auto-exposure. It prevents sudden changes in color tone. Also, we follow limits based on real camera AWB specifications. Note: To blend the measurement results, each measured RGB is converted to the Yxy color space and blended in that space. During blending, luminance-weighted averaging is applied (excluding the virtual light source), after which the result is blended with the ideal light source. We tried Rec. 2020, Yxy, and XYZ as blending color spaces, and chose Yxy based on parameter tuning and result quality. Using a uniform color space is a potential future improvement. The blended Yxy values are then converted to color temperature and color delta, which are used for the subsequent adaptation process.

Modeling – Modeling the differences between camera sensors and the human visual system – High-precision modeling of glare, automatic exposure, and white balance adjustment, and integration into tone mapping • Modeling the mesopic vision (e.g., the Purkinje shift)

![[Pasted image 20261204151910.png]]

[Watson and Yellott 12] A unified formula for light-adapted pupil size, Journal of Vision 12, 12, 2012

[Sobotka 22] AgX, https://github.com/sobotka/AgX
[Chow 25] AgX, https://github.com/EaryChow/AgX
[Blackwell 1946] Contrast Thresholds of the Human Eye, Journal of the Optical Society of America 36, 624-643, 1946
[Narkowicz 16] ACES Filmic Tone Curve, https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mappingcurve/
[McTaggart et al. 06] High Dynamic Range Rendering in Valve's Source Engine, ACM SIGGRAPH 2006 Courses, 7–es, 2006
[Lalish 24] Khronos PBR Neutral Tone Mapper, https://modelviewer.dev/examples/tone-mapping
[Hable 10] Filmic Tonemapping Operators, http://filmicworlds.com/blog/filmic-tonemapping-operators/

https://bruop.github.io/tonemapping/
https://blog.selfshadow.com/publications/s2025-shading-course/pdi/s2025_pbs_pdi_slides_v1.1.pdf?utm_source=chatgpt.com
### Projections
Cameras usually capture images through a planar sensor, which gives a rectilinear projection of the scene. Some cameras, like GoPro, capture all directions with what would be a fisheye projection. All of them have different tradeoffs, mostly around the barrel distortion and field of view. All of these projections are just mappings from a sphere to some 2d rectangle (frame) and can be computed purely in software as warping of the image.

The graphics hardware is hyper-optimized for pinhole's rectilinear projection, since it has a relatively straightforward math in terms of linear algebra, compared to others. So the core rendering algorithm will capture a simple pinhole projection and then warp it to match desired result.
While that sounds simple, it creates a problem when mapping into fisheye projection. Since it may have full 360 degrees view of the scene, and pinhole projection at mist can capture 180 degrees, we would need to combine multiple projections into a single view.

panini projection
http://tksharpless.net/vedutismo/Pannini/
https://www.scribd.com/document/284463081/The-General-Panini-Projection
https://www.researchgate.net/publication/220795340_Pannini_A_New_Projection_for_RenderingWide_Angle_Perspective_Images

[(PDF) Essential Ray Generation Shaders](https://www.researchgate.net/publication/354065227_Essential_Ray_Generation_Shaders)

# Photometry
Analytic models are very useful, but often fail to fully capture the material's behavior. For that purpose we must include data-driven models that allow applying real-world measurements to the rendering and achieving faithful results.

god damn its so hard
BTFs
https://www.cemyuksel.com/research/stitchmeshes/
# Artistic parametrization
https://media.disneyanimation.com/uploads/production/publication_asset/48/asset/s2012_pbs_disney_brdf_notes_v3.pdf
Reformulation with a different set of parameters, that is much more artist-friendly.

# Summary
To summarize the document, the "rendering equation" may be simplified to a single integral at the surface point, but it is several layers of approximations deep. If we actually want to accurately simulate light, we need to undo all the approximations and derive everything "from first principles".

Most of these models are augmented with satatistical average models, so that we can also simulate complex media with a simpler model, since we don't need such precision, we can't observe the micro interactions anyway. The only thing we get can observe is the average of the micro interactions over space and time.
