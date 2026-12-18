# QUILL CPU v1 — The Explanation

## 0. The map

Give the model two copies of the same matrices. Ask the first copy to multiply them. Ask the second to solve a system of linear equations. The answers will be different. The weights, the input numbers, the number of steps and the code that runs will all be the same. **Only the 64 numbers in the program cue change.**

That is the experiment we will follow from input to output.

The name QUILL CPU v1 refers to the **28-program pivot layer** in `src/quill_layer`. Earlier work on this branch includes an experimental 45-program register machine. The checkpoint explained here has no instruction tape. Instead, its wiring already knows how to repeat one mathematical operation. A stored row of coefficients configures that operation for the whole request.

```text
  One cue per example                 A, B, optional presence and mask
          |                                        |
  Match against 28 keys                      Check inputs
          |                                        |
  Select 37 coefficients  --------->  Build working matrix [M | C]
          |                                        |
          |                       +----------------v----------------+
          |                       | Take one column and one row     |
          +---------------------->| Apply a shared law at each pair |
          |                       | Merge with the remaining values |
          |                       | Discard the consumed column     |
          |                       +----------------+----------------+
          |                                        |  n steps
          +---------------------->  Final transform or factor readout
                                                   |
                                         Values, presence, status
```

The explanation follows the same order. First we define the problem and the permanent weights. Then we decode a cue, examine the little neural networks, follow both examples through every step and see how a graph fits the same pattern. Finally we account for the work, the optional modules and the limits.

## 1. The two questions

Use these matrices in both examples.

$$
A=\begin{bmatrix}0.9&0.1\\0.2&0.8\end{bmatrix},
\qquad
B=\begin{bmatrix}0.3&0.1\\0.2&0.4\end{bmatrix}.
$$

**Multiply.** Compute $C=AB$. An entry of $C$ is a row of $A$ paired with a column of $B$, with the products added. The upper left entry is $0.9(0.3)+0.1(0.2)=0.29$.

**Solve.** Find $X$ such that $AX=B$. Each column of $B$ specifies one problem with the same coefficient matrix $A$. For example, the first answer column must satisfy $0.9x_1+0.1x_2=0.3$ and $0.2x_1+0.8x_2=0.2$.

The mathematical targets are

$$
AB=\begin{bmatrix}0.29&0.13\\0.22&0.34\end{bmatrix},
\qquad
X=\frac{1}{35}\begin{bmatrix}11&2\\6&17\end{bmatrix}.
$$

The following is the complete caller for the main example, run from the repository root. The name lookup creates two test cues outside the network. After that, the model sees only tensors. The two results come from one call.

```python
from pathlib import Path
import torch
from experiments.quill_layer.verify import reload_model

layer = reload_model(Path("results/quill_layer/layer.pt"))
a = torch.tensor([[.9, .1], [.2, .8]], dtype=torch.float64)
b = torch.tensor([[.3, .1], [.2, .4]], dtype=torch.float64)

keys = layer.keys[[0, 19]]             # matmul and solve
A = a.repeat(2, 1, 1)
B = b.repeat(2, 1, 1)
value, support, ok = layer(keys, A, B)
```

In the remaining code excerpts, short names expose the mathematical operations. The saved `trace.py` executes the actual checkpoint and records the intermediate values. The model itself never receives either reference answer.

### 1.1 What generalizes

Let $n$ be the number of rows of $A$, which is square. Let $r$ be the number of columns of $B$. This example uses $n=r=2$. The batch size is also two, for an unrelated reason. We put two different requests into one call.

A generalized matrix product replaces ordinary multiplication with a pair function $f$ and ordinary addition with a rule $\oplus$ that combines terms.

$$
C_{ij}=\mathop{\mathrm{fold}}_{k=0}^{n-1} f(A_{ik},B_{kj}).
$$

A fold starts with the first available term and combines it with each subsequent term. Addition and minimum are two possible rules. With $f(x,y)=x+y$ and minimum as the fold, a candidate route costs the sum of two legs and the best route is the cheapest candidate. This is the GraphBLAS idea behind the layer.

The key extension is to let the row in that formula come from the **current answer in progress**. Earlier results can now change later calculations. That is how a product becomes a graph closure or an elimination.

## 2. What is permanently stored

There are three kinds of information. Mixing them up makes the model seem more magical than it is.

| Location | Contents | Who changes it |
|---|---|---|
| Frozen numerical tensors | Cue keys, program coefficients, projection directions, sigmoid shifts and numerical readouts | The offline builder |
| Fixed network wiring | Matrix arrangement, the order of steps, possible reductions, support logic, validity tests and output formatting | The architecture designer |
| Activations | The cue, input numbers, current working matrix, selected coefficients, intermediate features and result | Each forward pass |

The model is manufactured from mathematical functions. The saved tensors are frozen PyTorch buffers. No training on examples of solved matrices is required. The algorithm comes from both the network topology and the stored coefficients.

### 2.1 The weight budget

| Distinct stored FP64 values | Shape or calculation | Count |
|---|---|---:|
| Program keys | 28 × 64 | 1,792 |
| Program control rows | 28 × 37 | 1,036 |
| Shared slope and shifts | 1 + 32 | 33 |
| Four scalar readouts and biases | 4 × 32 + 4 | 132 |
| Two pair directions | 2 × 2 | 4 |
| Square readout | 32 | 32 |
| Five pair readouts and biases | 5 × 161 + 5 | 810 |
| **Total** | | **3,839** |

Each FP64 number occupies eight bytes. The distinct tensor data therefore occupies **30,712 bytes**. Two modules reference the same slope and shifts. Counting both references gives 3,872 entries. The saved `layer.pt` archive occupies 34,981 bytes including metadata and serialization.

That file needs the architecture to run. The separate `layer4.pt2` export includes the graph expanded for 28 examples of size 4 × 4. It occupies 989,920 bytes. Increasing the size changes the work and the expanded graph. It does not add coefficients to the underlying model.

### 2.2 What one program looks like

These are the actual two program declarations used at construction.

```python
Program("matmul")
Program("solve", geometry="solve")
```

Installation turns declarations into numerical rows. There are 37 entries in every row. The table uses zero-based indices to match Python.

| Entries | Meaning |
|---|---|
| 0–2 | Use an external row, normalize a pivot, transpose the left matrix |
| 3–6 | Replace the right operand with A, identity columns, ones or zeros. All off uses B. |
| 7–9 | Diagonal value of the right identity, add a left identity, scale the left matrix |
| 10–13 | Require nonnegative A or B, check exit probabilities or stochastic rows |
| 14–17 | Return log determinant, return packed LU, output scale, enable final scalar function |
| 18–24 | Use a neural pair function, or use native addition, minimum, maximum, positive AND, constant one or first argument |
| 25–27 | Fold by minimum, maximum or subtraction. All off uses addition. |
| 28–32 | Choose product, log survival, log Cauchy, log Gaussian or Jensen gap |
| 33–36 | Choose reciprocal, exponential, one minus exponential or log pivot as final scalar function |

The nonzero entries in our two stored rows are all ones.

```text
matmul       0    7   9   16   18   28
solve          1  7   9   16   18   28
```

**They differ at only two positions.** Multiplication uses an external row. Solving uses an internal row and pivot normalization. Both use the same product readout and addition rule. Entry 7 is present in both rows but has no effect here because neither selects an identity right operand.

## 3. What enters the network

For a batch of $b$ requests, the cue has shape $b\times64$, the input $A$ has shape $b\times n\times n$, and $B$ has shape $b\times n\times r$. These three tensors use double precision.

Each matrix can also carry a **support** tensor, one bit per entry. A true bit says an entry exists. A missing edge and an existing edge of cost zero must behave differently. If support is omitted, every entry is present. An optional final mask says which output entries may be returned. It does not remove intermediate dependencies.

The numerical checker accepts present data in $[-1,1]$, including supplied entries of an otherwise unused operand. It clears absent values. Numerical support and mask entries within 0.25 of zero or one recover the corresponding bit. An ambiguous bit rejects that example.

The output is an array of values of shape $b\times n\times r$, a matching Boolean support array, and one Boolean `ok` per request. A rejected request returns zero values and empty support. A valid result can itself have missing entries.

### 3.1 How a noisy cue becomes a program

The 28 keys are orthogonal unit vectors from a signed Walsh basis. Each coordinate is $+1/8$ or $-1/8$. Let $K$ contain the keys as rows and $W$ contain the 37 coefficients for each program. For a row vector $q$ the reader computes

$$
s=\frac{qK^\top}{\max(\lVert q\rVert_2,0.25)},
\qquad
g_i=\mathbf{1}\{\lVert q\rVert_2\geq0.25,\ s_i\geq0.8\},
\qquad
c=gW.
$$

The symbol $\mathbf{1}$ means one if the conditions hold and zero otherwise. A legal request has exactly one active entry in $g$. Thus $c$ is one complete row of coefficients. There is no averaging of programs.

```python
gates = layer.reader(cue)
control = gates @ layer.controls
wiring, pair_w, finish_w = control.split((28, 5, 4), dim=1)
```

A normalized cue cannot have cosine 0.8 with two orthogonal keys because their squared projections would sum to at least $2(0.8)^2=1.28$. A perturbation of length $e<1$ around a unit key can reduce the cosine to at worst $\sqrt{1-e^2}$, by the tangent from the origin to the perturbation ball. For $e<0.6$ the cosine stays above 0.8, and the norm is at least $1-e>0.4$.

That gives a real-arithmetic recovery radius. For example, flipping six signs gives cosine $1-12/64=0.8125$. Seven gives $0.78125$. The first passes and the second falls outside the original key's acceptance region.

The cue is a caller-supplied address. A different valid address selects a different program. No language model, learned intent recognition or online Hebbian update is part of this release.

## 4. The small neural networks inside the layer

Before following the matrix updates, we need to know what actually calculates a product or a reciprocal. This is where QUILL enters.

### 4.1 One input, 32 hidden activations

For a scalar $t$, define a vector of features

$$
\phi_j(t)=\sigma(5.6t+b_j),\qquad
\sigma(a)=\frac{1}{1+\exp(-a)},\qquad j=0,\ldots,31.
$$

The 32 shifts $b_j$ are evenly spaced from $-8.96$ to $8.96$. Each hidden neuron turns on at a different position along the number line. A weighted sum of these responses draws a curve. A different output row draws a different curve using the same neurons.

$$
\widehat h(t)=w_h^\top\phi(t)+c_h.
$$

A hat denotes a neural approximation. The four rows of the scalar bank approximate $1/(1+t/2)$, $\exp(t)$, $1-\exp(t)$ and $\log(1+t/2)$. The second and third share an exponential fit with opposite signs and different biases.

```python
def features(t, bank):
    return torch.sigmoid(
        t.unsqueeze(-1) * bank.slope + bank.shifts
    )

def scalar_outputs(t, bank):
    return features(t, bank) @ bank.readout.T + bank.bias
```

Put $t=2(p-1)$ into the first row. Its mathematical target becomes $1/p$. The last row gives $\log p$. The input interval $[-1,1]$ corresponds to pivots $p$ between 0.5 and 1.5.

### 4.2 A product from two evaluations of a square

The elementary identity

$$
xy=\left(\frac{x+y}{2}\right)^2-
   \left(\frac{x-y}{2}\right)^2
$$

lets the layer multiply two changing numbers with fixed affine projections and sigmoids. The two projected coordinates are $m=(x+y)/2$ and $d=(x-y)/2$. Both stay in the unit interval in magnitude when the inputs do.

The same stored vector $w_{\mathrm{sq}}$ approximates a square on both coordinates. Its constant bias cancels.

$$
z=\widehat{\mathrm{mul}}(x,y)
  =w_{\mathrm{sq}}^\top\big(\phi(m)-\phi(d)\big).
$$

```python
def neural_product(x, y, pair):
    m = (x + y) * .5
    d = (x - y) * .5
    return (features(m, pair) - features(d, pair)) @ pair.square
```

The actual implementation stacks the two directions and applies their fixed matrix in one operation. Both signs run together.

### 4.3 Inspect a real neuron

The first multiplication in our example is $0.9$ times $0.3$. Its two coordinates are $0.6$ and $0.3$. In neuron zero the effective input weights are $(2.8,2.8)$ on one branch and $(2.8,-2.8)$ on the other. The stored shift is $-8.96$ and the square readout coefficient is about $2.15562013$.

| Quantity | Mean branch | Difference branch |
|---|---:|---:|
| Coordinate | 0.6 | 0.3 |
| Input to sigmoid | −5.60 | −7.28 |
| Sigmoid output | 0.003684240 | 0.000688711 |

Subtract the two activations, then multiply by $2.15562013$. This neuron's contribution is $+0.006457223$. Neuron 1 contributes $-0.005120610$. Neuron 10 contributes $+0.042491131$. All 32 signed contributions together gave $0.27000000000000246$ in the isolated checkpoint probe. The last digits can vary with batching.

This is the numerical work the layer performs in place of a direct multiply of two operand values. It is much more expensive than the native multiplication instruction. Its value is that the same neural vocabulary also represents other functions.

### 4.4 From a product to a library of pair functions

The mixed layer makes a 161-component representation of a pair.

$$
F(x,y)=[\phi(x),\phi(y),\phi(m),\phi(d),\phi(z),z].
$$

There are five groups of 32 activations and one scalar skip connection. Each $x_i$ supplies features across row $i$ of pairs. Each $y_j$ supplies features down column $j$. Only the $m,d,z$ feature groups must be evaluated at every joint position.

A stored matrix $V$ has five rows of length 161. The cue supplies a five-entry selector $a$. The layer computes the coefficients $aV$ once per example at each pivot step and applies them across the positions. If $a$ selects the product, the coefficient vector has one nonzero entry, a 1 in the last position.

| Selected row | Mathematical target |
|---|---|
| Product | $xy$ |
| Log survival | $\log(1-0.2xy)$ |
| Log Cauchy | $-\log(1+0.16(x-y)^2)$ |
| Log Gaussian | $-0.2(x-y)^2$ |
| Jensen gap | $\tfrac12 h(x)+\tfrac12 h(y)-h(m)$ for $h(t)=(1+t/2)\log(1+t/2)$ |

Implementation detail matters here. The selected coefficients are activations determined entirely by the program cue. A batched matrix multiplication applies them to features determined by the operands. This is explicitly gated neural computation. Evaluating all five fixed output rows first and selecting afterward agreed within $5.33\times10^{-15}$ on the 728 base tests.

### 4.5 How the weights were made

There are two times at which very different computation happens.

**During construction**, Python has access to the target functions. For example, it can evaluate the logarithm accurately at chosen points. The default library decomposes the useful pair laws by hand into scalar profiles on $x,y,m,d$ and $z$. The scalar construction then does the following.

1. Evaluate seven underlying curves at 30 quadrature nodes and the origin. The curves are reciprocal, exponential, log pivot, square, log survival, log Cauchy and the entropy function $h$.
2. Project each curve onto a polynomial of degree at most 28 in the Legendre basis. The quadrature weights approximate the integral that gives each polynomial coefficient.
3. Convert the polynomial into a 153-shift tanh network using the complex-shift quasi-interpolant, or QI. Extra centers beyond the endpoints and corrections at the ends control boundary error.
4. Re-encode that network on a common grid of 32 shifts. This step uses a least-squares fit at 257 cosine-spaced coordinates to reproduce the original QI profile relative to its value at zero. Restore the value at zero in the bias.
5. Use $\tanh(a)=2\sigma(2a)-1$. Double the input slopes, shifts and readout coefficients, and subtract the sum of the old readout coefficients from the bias. This last conversion is an identity.
6. Check the emitted profiles on held-out samples and a 4,097-point grid. These are sample checks. They give no uniform guarantee across all compositions.

For readers interested in the QI formula, let $P$ be the projected polynomial, $h_0=1/56$, $\gamma=14$, $\tau=\pi/28$ and $c_j=jh_0$ for $j=-76,\ldots,76$. Before endpoint corrections, the weight multiplying $\tanh(\gamma(t-c_j))$ is

$$
\frac{h_0}{2}\frac{P(c_j+i\tau)-P(c_j-i\tau)}{2i\tau}.
$$

Here $i$ denotes the imaginary unit. The conjugate evaluations yield a real coefficient. The final compact fit approximates these corrected profiles. **Both analytic QI construction and least squares contributed to the released weights.**

**During inference**, the model has the shift grid and real readout coefficients. It has no function oracle, polynomial projector, complex arithmetic or least-squares fitting loop. The default layer uses the one-dimensional QI construction on structured projections. The separate two-dimensional QI–Radon extension appears in Section 9.

## 5. The one matrix operation

We can now name every part of the recurrent state. At entry, concatenate two blocks horizontally.

$$
Z^{(0)}=[M\mid C].
$$

$M$ has $n$ rows and $n$ columns. It supplies one column per step. $C$ has $n$ rows and $r$ columns. It becomes the answer. The entire matrix has a matching support matrix.

At step $k$, starting at zero, split off the first column.

$$
Z^{(k)}=[x\mid U].
$$

The column $x$ has $n$ entries. The remaining matrix $U$ has $w=n+r-k-1$ columns. Select a row $y$ of length $w$. Combining every entry of $x$ with every entry of $y$ creates a rectangle of $n\times w$ terms. This is an outer product generalized to an arbitrary supported pair law.

$$
Z^{(k+1)}_{ij}=U_{ij}\ \oplus\ f(x_i,y_j).
$$

This equation describes the ordinary update on present entries. Solving first transforms $x$ and clears one row of $U$. Support determines whether to initialize, merge or leave a position absent. All positions for this step can be computed together. The next step consumes the result.

After $n$ steps, the left block is gone. The remaining array has exactly $r$ columns.

### 5.1 Three uses of the same rectangle

| Program family | Initial blocks | Where the row comes from |
|---|---|---|
| Generalized product | $[A\mid\text{empty}]$ | Row $k$ of $B$, padded with absent entries over the unused left block |
| Graph closure | $[A\mid\text{identity seeds}]$ | Row $k$ of $U$, which already contains earlier path updates |
| Numerical elimination | $[A\mid B/4]$ | Row $k$ of $U$, with a normalized column and a cleared pivot row |

The factor of four gives the right side room to grow before reaching the numerical domain limit. The output undoes this scaling. Identity seeds for shortest paths have value zero on the diagonal. For reachability, widest and most reliable paths they have value one. Off-diagonal seeds are absent.

### 5.2 What happens to missing entries

The support of $x_i$ and $y_j$ decides whether a new term exists. The old support decides how to merge it.

| Old entry present | New term present | Next entry |
|---|---|---|
| No | No | Absent, stored value zero |
| No | Yes | New term alone |
| Yes | No | Old value alone |
| Yes | Yes | Combine old value and new term |

This is why an empty accumulator is different from one initialized to the number zero. Seeding minimum with a present zero would incorrectly beat every positive cost.

The essential write logic from the layer is

```python
take = (px | reset) & py
keep = keep & ~reset
present = keep | take
z = torch.where(
    take, torch.where(keep, update, term),
    torch.where(keep, old, 0.0)
)
```

Here `px` and `py` are column and row support. `reset` marks the one row that numerical elimination replaces. `update` is the result of combining the two candidates. In a mixed batch these choices are tensor gates.

### 5.3 Why that same update can solve a system

Let $p=x_k$ be the pivot, the current entry in row $k$ of the column being removed. The desired new pivot row is $y/p$. Every other row should subtract its column coefficient times that normalized row.

The layer sets $\widetilde x_k=-1$ and $\widetilde x_i=x_i$ for all other rows. It clears old row $k$. The reciprocal network supplies an approximation to $1/p$. Then it uses the same neural product twice.

$$
u_i=\widehat{\mathrm{mul}}\left(\widetilde x_i,\frac{\widehat{1/p}}{2}\right),
\qquad
T_{ij}=-2\,\widehat{\mathrm{mul}}(u_i,y_j).
$$

For row $k$, $T_{kj}$ approximates $y_j/p$. This replaces the cleared row. Elsewhere $T_{ij}$ approximates $-x_i y_j/p$. Adding it to $U_{ij}$ eliminates the column. This is Gauss–Jordan elimination. Every row, including rows above the pivot, participates.

The division by two keeps the reciprocal input to the product in range even when $p=0.5$. The factors $1/2$ and $-2$ are fixed affine scales. There is no division of a matrix entry by a varying pivot in the execution graph.

### 5.4 A small but important precision device

If $y$ is very small, the two numbers $u+y$ and $u-y$ can round to nearly the same value. Subtracting their neural squares can destroy the product.

For numerical elimination the layer tests the current magnitude of the row entry against five thresholds in order. Whenever $|y|\leq 2^{-e}$, it multiplies that entry by $2^e$ and records a bit. The exponents are 64, 32, 16, 8 and 4. It undoes each selected scale after multiplication.

```python
for e in (64, 32, 16, 8, 4):
    small = normalize & (y.abs() <= 2.0 ** (-e))
    y = torch.where(small, y * (2.0 ** e), y)
    shifts.append(small)
```

All five tests run in the fixed graph. They are hard, operand-dependent gates. This trick uses linearity of multiplication in $y$. It would change a general nonlinear pair function, so only the numerical pivot rows enable it.

## 6. Two programs, two steps, one forward pass

All numbers in the following matrices are rounded for readability. Rows and columns are indexed from zero. A dash means a structurally absent value.

### 6.1 Initial state

The product starts with an empty accumulator. The solve starts with one quarter of $B$.

$$
Z^{(0)}_{\mathrm{product}}=
\begin{bmatrix}
0.9&0.1&-&-\\
0.2&0.8&-&-
\end{bmatrix},
\qquad
Z^{(0)}_{\mathrm{solve}}=
\begin{bmatrix}
0.9&0.1&0.075&0.025\\
0.2&0.8&0.050&0.100
\end{bmatrix}.
$$

Each member of the batch has a $2\times4$ working matrix. Both first columns are $(0.9,0.2)^\top$.

### 6.2 Step zero, multiplication

The row comes from $B$. There is still one unconsumed column of $A$ after this step. Pad the row with one absent entry to protect that column.

$$
x=\begin{bmatrix}0.9\\0.2\end{bmatrix},
\qquad y=[-,0.3,0.1].
$$

The four useful neural products are $0.27,0.09,0.06,0.02$. None of the corresponding accumulator entries existed, so these values initialize them.

$$
Z^{(1)}_{\mathrm{product}}=
\begin{bmatrix}0.1&0.27&0.09\\0.8&0.06&0.02\end{bmatrix}.
$$

### 6.3 Step zero, solve

The pivot is $p=0.9$. Removing the first column leaves the old matrix

$$
U=\begin{bmatrix}
0.1&0.075&0.025\\
0.8&0.050&0.100
\end{bmatrix}.
$$

Take row zero of $U$ as $y$. The reciprocal input is $2(0.9-1)=-0.2$. Its readout is approximately $10/9$. The reset column is $(-1,0.2)^\top$. Its product with half the reciprocal gives

$$
u=\begin{bmatrix}-5/9\\1/9\end{bmatrix}.
$$

The entry $0.025$ is smaller than $1/16$, so the last precision gate scales it to $0.4$. The network uses $[0.1,0.075,0.4]$ in the pair layer and divides the final column's contribution by 16 using a fixed scale.

The cleared first row becomes $y/0.9$. The second row becomes its old value minus $0.2$ times that normalized row.

$$
Z^{(1)}_{\mathrm{solve}}=
\begin{bmatrix}
1/9&1/12&1/36\\
7/9&1/30&17/180
\end{bmatrix}.
$$

For example, the next pivot is $0.8-0.2(0.1/0.9)=7/9$. The product request carried its next column unchanged. **The solve manufactured its next column from the previous computation.**

### 6.4 Step one, multiplication

Take the remaining column $(0.1,0.8)^\top$ and the second row of $B$, namely $[0.2,0.4]$. All four accumulator entries now exist.

$$
\begin{aligned}
Z^{(2)}_{\mathrm{product}}
&=\begin{bmatrix}0.27&0.09\\0.06&0.02\end{bmatrix}
 +\begin{bmatrix}0.02&0.04\\0.16&0.32\end{bmatrix}\\
&=\begin{bmatrix}0.29&0.13\\0.22&0.34\end{bmatrix}.
\end{aligned}
$$

### 6.5 Step one, solve

The new pivot is $7/9$. Take row one of the remaining right block.

$$
y=[1/30,17/180],\qquad
\widetilde x=[1/9,-1]^\top,\qquad
u=[1/14,-9/14]^\top.
$$

This time the first coordinate of $y$ is scaled by 16 to $8/15$ and its contribution subsequently scaled back. Row one becomes $y/(7/9)$. Row zero subtracts $1/9$ times the normalized row one. This eliminates the entry **above** the pivot.

$$
Z^{(2)}_{\mathrm{solve}}
=\frac1{140}\begin{bmatrix}11&2\\6&17\end{bmatrix}.
$$

Multiply by four to undo the input scaling.

$$
X=\begin{bmatrix}
0.3142857143&0.0571428571\\
0.1714285714&0.4857142857
\end{bmatrix}.
$$

The actual checkpoint returned $0.29000000000000226$ for the first product entry and $0.31428571428569585$ for the first solve entry. Both statuses were true and all eight output entries were present.

### 6.6 Other answers from the same steps

The solve computes the original upper pivot rows and the ratios below the pivots along the way. The LU program captures them. $L$ is lower triangular with an implicit diagonal of ones. $U$ is upper triangular. Their product is $A$.

$$
L=\begin{bmatrix}1&0\\2/9&1\end{bmatrix},
\quad U=\begin{bmatrix}0.9&0.1\\0&7/9\end{bmatrix},
\quad \text{packed}=\begin{bmatrix}0.9&0.1\\2/9&7/9\end{bmatrix}.
$$

The determinant is the product of the pivots, $0.9(7/9)=0.7$. The installed `logdet` program adds their logarithms and returns $\log(0.7)\approx-0.35667494$ at position $(0,0)$. Only that entry is marked present. Recovering the determinant itself requires another exponential. That operation is outside this program.

## 7. Where graph algorithms enter

### 7.1 An actual shortest path

Consider three directed edges. Vertex 0 goes directly to vertex 2 at cost 0.9. It can also reach vertex 1 at cost 0.2, followed by an edge from 1 to 2 at cost 0.3.

For all-pairs shortest paths, an absent edge is missing support. The right block starts with zero-cost diagonal entries and nothing elsewhere. At step $k$ the pair function adds costs and the combination takes the minimum.

$$
D_{ij}\leftarrow \min(D_{ij},D_{ik}+D_{kj}).
$$

This is the familiar Floyd–Warshall update expressed in the shrinking state. The right block keeps the destination columns after the corresponding source columns have been discarded. At $k=1$, the candidate for $0\to2$ is $0.2+0.3=0.5$, which replaces $0.9$. At $k=2$ the improved cost propagates to the output column for vertex 2.

This example needs addition and minimum. It illustrates the global wiring. The compiled numerical profiles make no essential contribution to this result.

### 7.2 A graph question that does use QUILL

Return to the original $A,B$. Suppose paths through distinct intermediates succeed independently. Path $k$ has success probability $0.2A_{ik}B_{kj}$. For the first entry the two probabilities are $0.054$ and $0.004$.

The probability that at least one succeeds is

$$
1-(1-0.054)(1-0.004)=0.057784.
$$

The `two_hop` program uses the product geometry. Its pair row computes $\log(1-0.2xy)$, the fold adds these log probabilities, and the last scalar row computes $1-\exp(s)$.

$$
Y_{ij}=1-\exp\left(\sum_k\log(1-0.2A_{ik}B_{kj})\right).
$$

This is the same row–column arrangement used for ordinary multiplication. In the saved example the network produced

$$
Y=\begin{bmatrix}0.057784&0.025856\\0.043616&0.067744\end{bmatrix}.
$$

The independence assumption belongs to the mathematical model of the problem. The network checks the numerical ranges. It cannot check whether real-world events are independent.

### 7.3 A graph question that uses the solve

Let $Q$ contain probabilities of moving between transient vertices, and let $B$ give immediate probabilities of leaving through each exit. An eventual exit probability is either an immediate exit or a transition followed by a later exit.

$$
X=B+QX,\qquad (I-Q)X=B.
$$

The `absorption` program forms $I-Q$ inside the layer and runs the elimination we just followed. The `expected_time` cue still checks that $Q$ and $B$ are nonnegative with combined row mass one, then replaces $B$ with ones. The `discounted` cue uses a stochastic transition matrix $P$ and rewards $B$ to solve $(I-0.4P)X=B$.

The graph interpretation changes the initial system. All three use the same pivot arithmetic.

## 8. All 28 installed programs

The names below identify stored rows. They are not runtime function callbacks. Formulas describe full support unless noted. Pair reductions use only jointly present terms.

| Cue index and name | Output |
|---|---|
| 0 matmul | $AB$ |
| 1 transpose_matmul | $A^\top B$ |
| 2 gram | $A^\top A$ |
| 3 min_plus | Minimum of $x+y$ across intermediates |
| 4 max_plus | Maximum of $x+y$ |
| 5 max_min | Maximum of $\min(x,y)$ |
| 6 max_times | Maximum of $xy$ |
| 7 boolean | Any pair with both values positive |
| 8 two_hop | Independent path success probability |
| 9 product_cauchy | Product of $1/(1+0.16(x-y)^2)$ |
| 10 gaussian | $\exp(-0.2\sum_k(x-y)^2)$ |
| 11 exponential_dot | $\exp(\sum_k xy)$ |
| 12 js | Sum of the Jensen gaps in Section 4 |
| 13 ordered_difference | First present product minus each later product |
| 14 row_max | Row maximum broadcast to output columns |
| 15 apsp | Reflexive all-pairs shortest distances |
| 16 widest | Largest achievable minimum edge capacity |
| 17 reachability | Reflexive structural reachability |
| 18 reliable | Maximum product of edge probabilities along a path |
| 19 solve | Solution of $AX=B$ |
| 20 transpose_solve | Solution of $A^\top X=B$ |
| 21 inverse | Requested columns of $A^{-1}$ |
| 22 absorption | Eventual exit probabilities |
| 23 expected_time | Expected exit times, repeated across supplied columns |
| 24 discounted | Discounted reward values |
| 25 logdet | Sum of log pivots, one present entry |
| 26 lu | Lower multipliers and upper triangular factor packed together |
| 27 terminal_kernel | Exponential of the negated minimum total path and terminal cost |

For the last row, if $D$ is the shortest-distance matrix, the formula is $\exp(-\min_k(D_{ik}+B_{kj}))$. The `js` row gives an unnormalized sum. Interpreting it as a divergence requires the appropriate histogram encoding.

LU and Gram require $r=n$. Identity-based outputs expose the first $r$ columns with excess columns absent. Probability rows are checked to a mass tolerance of $10^{-12}$ where required. A final scalar map such as the exponential requires its input in $[-1,1]$ up to boundary slack. Valid input entries alone therefore do not guarantee acceptance.

## 9. How a new mathematical function gets installed

There are three levels of change.

**Recombine existing operations.** At construction, specify a new program row and key. For example, choosing maximum as the pair law and minimum as the fold gives minimax paths with appropriate closure seeds. The network already contains both operations.

**Add a scalar profile on existing coordinates.** A periodic similarity can use the existing difference coordinate $d=(x-y)/2$. A new row approximates $-0.1(1-\cos(2\pi d))$. The usual sum and exponential yield a periodic kernel.

```python
from src.quill_layer import Program, build_layer
from src.quill_layer.primitives import build_banks, periodic_law

scalar, pair = build_banks()
extended = build_layer(
    extra=[Program("periodic_kernel",
                   pair="periodic", finish="exp")],
    banks=(scalar, pair.append(periodic_law())),
)
```

This adds a row without adding hidden directions. The callable is used at installation.

**Add a genuinely two-dimensional law.** The base coordinates are a limited family. For a sufficiently smooth function on the enclosing disk of radius $\sqrt 2$, `append_radon` can add directions. In the tested extension the builder uses a degree-24 disk projection, 651 construction samples and 25 directions. Each direction receives the 32-shift grid. The first such addition creates 800 extra features per joint site. A pair readout grows from 161 to 961 entries. Old rows receive zeros in the added columns. Further compatible laws reuse these directions.

The worked extension uses the joint cumulative probability $\Phi_{0.5}(x,y)$ of two standard Gaussian variables with correlation 0.5. Its local function is

$$
f(x,y)=\log\left(1-0.2\,\Phi_{0.5}(x,y)\right).
$$

An independent switch enables each path with probability 0.2. Within a path the two threshold events are correlated. Different paths are treated as independent. The same sum and failure-complement readout now answer this new probability question.

A six-request mixed export included that program alongside five existing tasks. Its maximum error on the new program was $7.66\times10^{-15}$. Zeroing just the added numerical row raised the discrepancy to 0.396. The prior 28 programs retained their outputs on a separate check.

On 651 identical construction labels and the same 800 features, the QI construction gave a sampled local error of $8.04\times10^{-15}$ versus $5.73\times10^{-12}$ for a direct least-squares fit. A direct fit with 2,057 labels reached $1.06\times10^{-13}$. All passed the sampled target. This demonstrates a useful construction, without establishing uniqueness or an arbitrary-function accuracy guarantee. The correlated export is a separate extension of the base checkpoint.

## 10. How the checkpoint composes

The caller can use the full mixed layer or choose a narrower schedule for an entire batch. All schedules share the weight tensors.

| Entry point | What changes |
|---|---|
| `layer(...)` | Handles arbitrary mixtures of installed programs through the shrinking matrix. |
| `layer.products(...)` | Computes independent pair terms in parallel tiles. It rejects requests that require evolving pivot rows. |
| `layer.pivots(...)` | Uses internal rows and the smaller product calculation. It rejects external-row tasks and unsupported pair laws. |
| `layer.compact(...)` | Skips optional two-dimensional directions. It rejects requests whose readout needs them. |

For additive products the tiled schedule can sum across the inner dimension. For minimum and maximum it uses reductions over that dimension. Ordered difference has a special property. The first present term has a positive sign and every subsequent term has a negative sign. A cumulative count can locate that first term even across tiles. There is no corresponding general trick implemented for an arbitrary nonlinear fold.

These entry points permit a trade. The mixed call can take a solve and a matrix product together. A narrower call does less work when the caller already knows the type of batch. The caller also chooses the following two wrappers. Both add wiring and **zero new stored tensors**.

### 10.1 A sequence of observations

The `Temporal` wrapper holds a state $H_t$ and takes an event matrix $E_t$ at each of $T$ steps. The same cue applies throughout. Its five keys are negatives of the corresponding parent keys. The wrapper negates the cue before consulting the ordinary reader. That convention keeps the two interfaces distinct.

| Mode | Rule at one time step |
|---|---|
| Forward scores | Multiply $AH_t$ elementwise by the observation likelihoods $E_t$. |
| Viterbi scores | Replace the sum across previous states by a maximum of products, then multiply by $E_t$. |
| Affine iteration | $H_{t+1}=A^\top H_t+E_t$. Scaled transition probabilities and teleportation give finite-step PageRank. |
| Distance relaxation | Keep the lesser of the current distance and a new min-plus message. |
| Exposure | Combine a two-hop risk $M_t$ with an independent external event as $M_t+E_t-M_t E_t$. |

The pointwise products use the same neural square readout. The loop length comes from the number of supplied observations. These are finite-horizon results. Viterbi returns scores without predecessor paths. The wrapper adds no convergence detector.

### 10.2 A nonlinear function feeding a linear solve

The `KernelSystem` wrapper gives a reason to want both kinds of computation together. Let $X$ contain training examples, $Y$ their target values and $Q$ new queries. Choose Gaussian or product-Cauchy similarity by cue. Let $K$ be training-to-training similarities and $G$ training-to-query similarities.

The desired predictions with ridge penalty one are

$$
\widehat Y=G^\top(K+I)^{-1}Y.
$$

There are three calls to the same layer.

1. Pad feature vectors with zeros and form $[K\mid G]$ in one products call using the selected nonlinear law.
2. Solve $((K+I)/2)\alpha=Y/(2n)$ with the stored solve cue. Thus $\alpha=(K+I)^{-1}Y/n$.
3. Use the matrix-product cue to form $G^\top\alpha$, then multiply by $n$ and keep the query rows.

The rescaling keeps intermediates bounded. There can be at most $n$ features and $n$ queries per request in this wrapper. The log kernel sums must stay in $[-1,0]$. The wrapper supplies the two fixed internal cues. The caller supplies the kernel cue, examples, targets and queries.

On four Airfoil splits with 16 training rows and eight query rows each, both kernels agreed with direct numerical predictions within $1.54\times10^{-12}$. Training-only scaling, centering and clipping of query features were external preprocessing. Query labels played no part. This checks numerical agreement with a reference algorithm. It does not establish predictive quality.

## 11. What the computation costs

### 11.1 Work at one matrix step

At step $k$ there are $n$ rows and $w=n+r-k-1$ remaining columns. The full mixed schedule visits $nw$ candidate pairs. Summed over $n$ steps this is

$$
N_{\mathrm{pairs}}=n^2r+\frac{n^2(n-1)}{2}.
$$

The $n^2r$ term is the work on the right block. The other term is work on the shrinking left block. Ordinary multiplication needs only the first term. With $r=n$, the full schedule approaches 1.5 times as many candidate pairs as a product alone.

For one example at one step, the default bank evaluates 32 sigmoids for the pivot and $64n$ for the column scaling product. The main pair calculation needs

$$
32(n+w)+96nw
$$

sigmoids. The first term covers separate column and row features. The second covers mean, difference and neural-product features at every pair. The final scalar readout costs another $32nr$ sigmoids once after the loop.

Even when a program ignores the normalized column or final map, the full schedule computes them. A selector can discard the result after the work has already happened.

### 11.2 Measured accounting for the two-example batch

The recorded trace observes the eager FP64 forward call with dense inputs and no explicit masks. The 16 × 16 case repeats the same 2 × 2 inputs along the diagonal, keeping off-block zeros present. Both columns below include the product and solve together.

One multiplication, addition or subtraction counts as one arithmetic operation. A length-$d$ dot product counts $d$ multiplications and $d-1$ additions. The cue norm includes its squares and additions here. Square roots, divisions, nonlinearities, comparisons, reductions over logical values and data movement are separated.

| Block | 2 × 2 | 16 × 16 |
|---|---:|---:|
| Cue normalization and matching, arithmetic portion | 7,366 | 7,366 |
| Controls and input preparation | 4,176 | 7,228 |
| Step wiring and combination | 76 | 36,224 |
| Pivot profiles | 1,156 | 9,248 |
| Column scaling product | 1,336 | 85,504 |
| Power-of-two scales and undo | 150 | 63,920 |
| Pair profiles | 15,480 | 4,932,672 |
| Output wiring | 24 | 1,536 |
| Final scalar profiles | 1,238 | 50,126 |
| **Arithmetic total** | **31,002** | **5,193,824** |

| Operation category | 2 × 2 | 16 × 16 |
|---|---:|---:|
| Multiplications included above | 13,912 | 1,829,600 |
| Additions included above | 16,182 | 2,962,720 |
| Subtractions included above | 908 | 401,504 |
| Cue square roots | 2 | 2 |
| Cue divisions | 128 | 128 |
| Sigmoid evaluations | 3,392 | 1,245,696 |
| Sigmoid tensor calls | 13 | 97 |
| Scalar comparisons | 446 | 7,530 |
| Numeric conditional selections | 560 | 229,824 |
| Boolean conditional selections | 58 | 3,824 |

For $n=2$, the main pair calculation uses $32(2+3)+96(2)(3)=736$ sigmoids at the first step and $32(2+2)+96(2)(2)=512$ at the second. Together for both requests that gives 2,496. Add 128 for pivot profiles, 512 for column products and 256 for the final scalar map. This recovers 3,392.

The companion trace records clamps, extrema, negations, absolute values and Boolean work as well. Explicit all-one floating support tensors and a mask add 24 subtractions in the small batch and 1,536 in the larger one. These are logical counts. They cannot predict latency by themselves.

### 11.3 What is actually neural

Inside the scalar and pair banks the compiled numerical operations are fixed affine projections, sigmoid activations and linear readouts. In a size-4 capture with all 28 programs, there were 25 sigmoid tensor calls and 17 dependent sigmoid stages. Thirteen batched readouts used coefficients derived from the cue. Two other operand scalings used cue-derived constants. The audit found no direct tensor product between two changing operand values and no native solver.

The full apparatus also uses normalization, hard thresholds, Boolean support, comparisons, minimum, maximum, summation, clipping, permutations, padding and the power-of-two gates. A Python loop describes the $n$ repetitions. For a fixed shape the exported graph unrolls them. No operand or cue chooses a Python algorithm inside that graph. The architecture is a **gated recurrent neural layer with structured wiring**. Its hard decisions are discrete.

### 11.4 Actual timings

These are milliseconds for each whole workload on one arm64 CPU thread in FP64. They exclude fitting, packing, compilation and warmup. Size-64 measurements are medians of three timed runs. The previous specializations used optimized C++ evaluation of tanh profiles where relevant.

| Size 64 workload | Mixed | Narrower | Prior specialized | Conventional |
|---|---:|---:|---:|---:|
| One matrix product | 104.02 | 65.95 | 78.67 | 0.0033 |
| All-pairs distances | 107.51 | 68.19 | 4.90 | 0.227 |
| Packed LU | 105.13 | 67.95 | 52.94 | 0.0124 |
| One solve, 64 right sides | 104.73 | 67.83 | 203.24 | 0.0249 |
| Four nonlinear kernels | 407.06 | 269.98 | 421.28 | 0.385 |
| Six solve and graph tasks | 607.76 | 373.62 | 1,235.79 | 0.105 |

The previous pivot specialization also produced determinants. Conventional solves received prepared systems. Conventional routines generally omit the cue and validity checks. Small timing differences should be interpreted cautiously.

The most direct comparison against the v0 general processor is the same nine tasks together at size 16. V1 took 17.31 ms and routed v0 took 49.86 ms. This is useful progress over the previous interpreter. Optimized native numerical routines remain much faster. CUDA performance was not measured.

## 12. How far the evidence goes

**Correctness.** All 728 mixed cases across sizes 1, 2, 4, 7, 8, 16 and 32 passed with exact support and maximum numerical error $6.74\times10^{-13}$. A reloaded fixed export passed 140 fresh masked cases. Its maximum error was $2.03\times10^{-13}$.

**Contribution of the weights.** Turning off every numerical readout left eight of the 28 probes correct. They were min-plus, max-plus, max-min, Boolean product, row maximum, shortest paths, widest paths and reachability. Those use native arithmetic and gates. Removing the square readout alone broke 16 probes. Removing the reciprocal broke eight numerical elimination probes. These groups overlap.

**Control robustness.** The reader recovered 1,792 tested six-sign bursts, rejected 1,792 seven-sign bursts, rejected all 378 equal two-key mixtures and rejected 100,000 sampled unrelated directions. This is robustness of engineered addresses. Real changes to numerical operands change the mathematical problem.

**Numerical failures.** Consider $A=0.75(I-L)$ where $L$ has ones strictly below the diagonal and zeros elsewhere. Every pivot is 0.75. At size 48, small-row scaling reduced the error in one tiny-right-side experiment from 0.0327 to about $4.22\times10^{-14}$. For the same matrix and a different right side alternating 0.1875 and −0.375, the correct solution alternates 0.25 and −0.25. The last answer was −0.09177. The status was true and the maximum residual was below $10^{-14}$. The condition number was approximately $2.79\times10^{15}$. A tiny residual can coexist with a large solution error.

There is no row pivot search. A perfectly invertible permutation matrix can be rejected because its first pivot is zero. Extremely small products can lose relative accuracy. **The status bit certifies the implemented checks only.**

**Coverage.** Nine v0 outputs were compared directly on compatible domains and five more through temporal composition. There is no verified replacement for all 41 original programs. V1 omits arbitrary register tapes, general nonlinear ordered folds, sparse neighbor indexing, arbitrary intermediate masked writes and several dynamics and iterative workloads. Presence is stored densely. No transformer integration is included.

## 13. What to remember

The reusable object is the **column–row update**. Give it an external row and it builds a generalized matrix product. Give it a row of its evolving state and it propagates graph paths. Normalize that update around a pivot and it eliminates variables. The QUILL weights provide local numerical laws, the wiring supplies the global mathematical structure, and the cue chooses how they cooperate.

For the exact implementation, `programs.py` defines the coefficient rows, `primitives.py` constructs and evaluates the laws, and `layer.py` contains the recurrence. All three live in `src/quill_layer`. The checkpoint, fixed exports, experiments and measured traces are indexed in the release README beside this explanation.
