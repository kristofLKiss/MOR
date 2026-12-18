# Two-expansion CLN construction and conditioned coordinates

This note specifies the fixed-material construction used in the
[TEAM36 hybrid example](team36_hybrid_250.py). It specializes the current-driven matrix
CLN formulation [1] and the multiple-expansion
recurrence [2] to the constrained TEAM36 operators.
Temperature dependence enters through the selection of construction
states and the reuse policy; the recurrence itself uses fixed real
matrices $K=K_j$, $M=M_j$ and load $\boldsymbol b$.
After boundary elimination, $K$ is symmetric positive definite and
$M$ is symmetric positive semidefinite. Nonconducting regions make
$M$ singular, but its inverse is not required.

## Field recurrence and shift transition

Let $\boldsymbol a_{2k-1}$ denote the raw magnetic modes and
$\boldsymbol e_{2k}$ the auxiliary electric modes. The two shifted
operators and their generation schedule are

$$
Q_0=K,\qquad Q_1=K+s_1M,\qquad
 s_1=2\pi\,2000\ \mathrm{s}^{-1},\qquad
 \iota(k)=
 \begin{cases}
 0,&k=1,2,\\
 1,&k=3,\ldots,6.
 \end{cases}
$$

The impressed-current initialization is

$$
\boldsymbol e_0=\boldsymbol 0,\qquad
 Q_0\boldsymbol a_1=\boldsymbol b.
$$

Away from the shift transition, the magnetic update is

$$
Q_{\iota(k)}
 (\boldsymbol a_{2k-1}-\boldsymbol a_{2k-3})
 =\frac{M\boldsymbol e_{2k-2}}{\lambda_{2k-2}},
 \qquad k=2,4,5,6.
$$

After each magnetic update, compute

$$
\begin{aligned}
 \lambda_{2k-1}
 &=\boldsymbol a_{2k-1}^{\mathsf T}
 Q_{\iota(k)}\boldsymbol a_{2k-1},
\\
 \boldsymbol e_{2k}
 &=\boldsymbol e_{2k-2}
   -\frac{\boldsymbol c_k}{\lambda_{2k-1}},&
 \lambda_{2k}&=\boldsymbol e_{2k}^{\mathsf T}M\boldsymbol e_{2k}.
\end{aligned}
$$

Here $\boldsymbol c_k=\boldsymbol a_{2k-1}$ except at $k=3$,
where the corrected vector below is used. In particular,
$\boldsymbol e_2$ and $\lambda_2$ are obtained before generating
$\boldsymbol a_3$. These equations follow Fig. 1 and the
impressed-current initialization on p. 2 of [2].

At the transition, the ordinary magnetic update is replaced by

$$
Q_1\boldsymbol a_5-Q_0\boldsymbol a_3
 =\frac{M\boldsymbol e_4}{\lambda_4}.
$$

The reconstruction vector is corrected using the preceding modes:

$$
\begin{aligned}
 p_{2i-1}
 &=-\frac{\boldsymbol a_5^{\mathsf T}Q_0\boldsymbol a_{2i-1}}
              {\lambda_{2i-1}},\qquad i=1,2,\\
 \boldsymbol c_3=\boldsymbol a'_5
 &=\boldsymbol a_5+p_1\boldsymbol a_1+p_3\boldsymbol a_3.
\end{aligned}
$$

This is the transition in Eqs. (9)--(14) of [2],
with the source paper's transition index set to three.
The raw vector determines
$\lambda_5=\boldsymbol a_5^{\mathsf T}Q_1\boldsymbol a_5$
and initializes the subsequent magnetic recurrence. The corrected
vector $\boldsymbol a'_5$ is used in the electric update and field
reconstruction. The two vectors therefore have distinct roles.

## Basis conditioning and coordinate transformation

Collect the reconstruction vectors as

$$
C_j=[\boldsymbol a_1\ \boldsymbol a_3\ \boldsymbol a'_5\
       \boldsymbol a_7\ \boldsymbol a_9\ \boldsymbol a_{11}].
$$

Their magnitudes can differ substantially. The implementation uses
two-pass modified Gram--Schmidt in the $K_j$ metric. For column $k$,
initialize $\boldsymbol q=\boldsymbol c_k$ and perform, on each pass,

$$
\boldsymbol q\leftarrow\boldsymbol q-
 \boldsymbol u_\ell
 (\boldsymbol u_\ell^{\mathsf T}K_j\boldsymbol q),
 \qquad \ell=1,\ldots,k-1.
$$

Then normalize by
$\boldsymbol u_k=\boldsymbol q/\sqrt{\boldsymbol q^{\mathsf T}K_j\boldsymbol q}$.
For independent retained columns, exact arithmetic gives

$$
U_j=[\boldsymbol u_1\ \cdots\ \boldsymbol u_6],\qquad
 U_j^{\mathsf T}K_jU_j=I_6,\qquad
 C_j=U_j\mathcal R_j,
$$

where $\mathcal R_j$ is nonsingular and upper triangular.
The implementation detects loss of an independent direction;
all reported models retain six columns. Conditioning takes place
alongside mode generation without replacing the raw recurrence
vectors or changing its coefficients.

Coordinates $\hat{\boldsymbol y}$ in $C_j$ and
$\hat{\boldsymbol x}$ in $U_j$ describe the same field:

$$
\hat{\boldsymbol a}_{r,j}
 =C_j\hat{\boldsymbol y}=U_j\hat{\boldsymbol x},\qquad
 \hat{\boldsymbol x}=\mathcal R_j\hat{\boldsymbol y}.
$$

Thus conditioning is an invertible change of coordinates within
the generated CLN space. It introduces no additional truncation
and uses no snapshot training. Projection in these coordinates gives

$$
K_{r,j}=U_j^{\mathsf T}K_jU_j,\qquad
M_{r,j}=U_j^{\mathsf T}M_jU_j,\qquad
\boldsymbol b_{r,j}=U_j^{\mathsf T}\boldsymbol b,
$$

$$
(K_{r,j}+\mathrm{j}\omega M_{r,j})\hat{\boldsymbol x}
=\boldsymbol b_{r,j}\hat I,\qquad
\hat{\boldsymbol a}_{r,j}=U_j\hat{\boldsymbol x}.
$$

The implementation forms the projected matrices explicitly rather
than replacing $K_{r,j}$ by an exact identity in floating-point arithmetic.

## Relation to the generalized ladder circuit

In the circuit convention of [2], the odd
coefficients are inductances and the even coefficients are conductances:

$$
L_{2k-1}=\lambda_{2k-1},\qquad
 R_{2k}=\lambda_{2k}^{-1}.
$$

At the positive shift, each resistor link with $k\geq3$ has a
parallel inductor $-R_{2k}/s_1$. The transition also introduces

$$
L^*=-\frac{\lambda_5}
 {s_1\lambda_4(\lambda_5+p_3\lambda_3)},
$$

as specified by Fig. 3 and Eq. (17) of [2].
Consequently, the shifted circuit is not an ordinary ladder
containing only positive resistors and inductors.
The finite circuit termination corresponding to the matrix realization
retains the last resistor link to ground together with its shifted
parallel inductor. The production calculation uses the projected
matrices instead of explicitly storing these auxiliary circuit elements.
These fixed-material circuit relations do not supply an error bound
for temperature-dependent reuse or for blending responses from
different material anchors.

## References

1. T. Matsuo, A. Kameari, K. Sugahara and Y. Shindo,
   [Matrix Formulation of the Cauer Ladder Network Method for Efficient Eddy-Current Analysis](https://hdl.handle.net/2433/243800),
   *IEEE Transactions on Magnetics*, 54(11), 7205805, 2018.
2. K. Kuriyama, A. Kameari, H. Ebrahimi, T. Fujiwara, K. Sugahara,
   Y. Shindo and T. Matsuo,
   [Cauer Ladder Network With Multiple Expansion Points for Efficient Model Order Reduction of Eddy-Current Field](https://doi.org/10.1109/TMAG.2019.2900766),
   *IEEE Transactions on Magnetics*, 55(6), 7203404, 2019.
