# The programmable QUILL processor

We are going to follow **one computation from beginning to end**, using the actual compact model, its actual stored weights, and an actual numerical example.

The objective is to understand exactly how the processor works, where the information lives, and what arithmetic is performed.

# 0. The map of everything

At the highest level, we have built a processor with three permanent components.

1. **Program memory** — stores sequences of mathematical instructions.
2. **A mathematical function bank** — stores mathematical functions in neural network weights using QUILL.
3. **A controller** — interprets instructions, moves numerical information between registers, and determines which mathematical operations contribute to the answer.

These three components operate on a changing working memory.

```text
                         INPUT
                           │
              Program key + numerical data
                           │
                           ▼
               ┌───────────────────────┐
               │    PROGRAM MEMORY     │
               │                       │
               │  41 stored programs   │
               │  94 instructions      │
               └───────────┬───────────┘
                           │
                    Selected program
                           │
                           ▼
               ┌───────────────────────┐
         ┌────►│    WORKING MEMORY     │
         │     │                       │
         │     │  Six matrix registers │
         │     │  Current instructions │
         │     │  Intermediate results │
         │     │  Execution position   │
         │     └───────────┬───────────┘
         │                 │
         │                 ▼
         │     ┌───────────────────────┐
         │     │      CONTROLLER       │
         │     │                       │
         │     │  Decode instruction   │
         │     │  Read operands        │
         │     │  Arrange operands     │
         │     └───────────┬───────────┘
         │                 │
         │          ┌──────┴──────┐
         │          ▼             ▼
         │   ┌────────────┐ ┌────────────┐
         │   │ Elementary │ │   QUILL    │
         │   │ functions  │ │ functions  │
         │   │            │ │            │
         │   │ Affine     │ │ 800 tanh   │
         │   │ ReLU       │ │ neurons    │
         │   └──────┬─────┘ └──────┬─────┘
         │          └──────┬───────┘
         │                 ▼
         │     ┌───────────────────────┐
         │     │   RESULT PROCESSING   │
         │     │                       │
         │     │  Combine results      │
         │     │  Apply masks          │
         │     │  Write registers      │
         │     │  Advance instruction  │
         │     └───────────┬───────────┘
         │                 │
         └─────────────────┤
             Continue      │ Finished
                           ▼
                         OUTPUT
```

Everything in the following explanation fits somewhere inside this diagram.

## How this explanation is organized

| Part | What we establish |
|---|---|
| **I. The problem** | What calculation we want the processor to perform |
| **II. Permanent memory** | How programs and mathematical functions are stored |
| **III. Working memory** | How the input and intermediate numerical data are represented |
| **IV. Program retrieval** | How a numerical key retrieves executable instructions |
| **V. Execution** | How the processor executes one instruction, block by block |
| **VI. Numerical walkthrough** | How the complete example progresses through successive iterations |
| **VII. Computational accounting** | Exactly how many operations each component performs |

Parts I–III describe what exists **before computation begins**.

Parts IV–VI describe what happens **during computation**.

Part VII accounts for the cost.

All Python functions below belong to the same single-example implementation. I've separated them into named blocks so that the code follows the architecture. I verified this version against the saved model using all 41 program keys and an invalid key at both 2×2 and 16×16.

---

# Part I. The problem we want to solve

## 1.1 The underlying mathematical abstraction

Suppose we have two matrices \(A\) and \(B\).

Ordinary matrix multiplication computes

\[
C_{ij}=\sum_{k=0}^{n-1}A_{ik}B_{kj}
\]

There are three distinct operations hidden inside this expression.

**First, arrange the operands.**

Select corresponding elements from a row of \(A\) and a column of \(B\).

**Second, apply a pair function.**

Take two numbers and combine them.

For ordinary matrix multiplication,

\[
f(x,y)=xy
\]

**Third, reduce the resulting numbers.**

A reduction is an operation that combines multiple values into a single value.

For ordinary matrix multiplication, this is addition:

\[
g(x,y)=x+y
\]

We can generalize this.

\[
\boxed{
C_{ij}=
\underset{k}{\operatorname{Reduce}_g}
\ f(A_{ik},B_{kj})
}
\]

Here, \(f\) and \(g\) are mathematical functions of two variables.

Changing those functions changes the computation.

| Algorithm | Pair function \(f\) | Reduction \(g\) |
|---|---|---|
| Matrix multiplication | \(xy\) | \(x+y\) |
| Shortest paths | \(x+y\) | \(\min(x,y)\) |
| Reachability | \(x\land y\) | \(x\lor y\) |
| Widest paths | \(\min(x,y)\) | \(\max(x,y)\) |
| Maximum probability | \(xy\) | \(\max(x,y)\) |
| Nonlinear matrix computation | Compiled function | Another compiled function |

This general idea comes from GraphBLAS, a framework for expressing algorithms using generalized matrix operations.

Our processor extends that idea by allowing the mathematical operations themselves to be constructed using QUILL.

For arbitrary nonlinear functions, the order in which numbers are combined can matter. The processor therefore supports an explicitly ordered reduction.

## 1.2 Our running example

Let's choose two nonlinear functions.

The first is

\[
\boxed{
H(x,y)=e^{-0.6(x^2+y^2)+0.32xy}
}
\]

We call this the **heat function**.

The second is

\[
\boxed{
G(x,y)=
\cos(1.2xy+0.25y)
e^{-0.35(x^2+y^2)}
}
\]

We call this the **wave function**.

These names are simply labels for the mathematical expressions above.

We will replace multiplication with heat, and addition with wave.

For two 2×2 matrices, our desired calculation is therefore

\[
\boxed{
C_{ij}
=
G\left(
H(A_{i0},B_{0j}),
H(A_{i1},B_{1j})
\right)
}
\]

Our actual input matrices are

\[
A=
\begin{bmatrix}
0.460804&-0.532346\\
-0.849108&-0.406389
\end{bmatrix}
\]

\[
B=
\begin{bmatrix}
0.191189&0.091713\\
-0.228880&-0.250586
\end{bmatrix}
\]

I've rounded the displayed numbers. The computation uses full double precision.

## 1.3 What the answer should be

Let's manually calculate the first output entry.

First pair:

\[
u=H(0.460804,0.191189)
\]

\[
u=0.88590646
\]

Second pair:

\[
v=H(-0.532346,-0.228880)
\]

\[
v=0.85003568
\]

Combine the two results:

\[
C_{00}=G(u,v)
\]

\[
\boxed{C_{00}=0.25909585}
\]

We want to perform this computation for all four output entries simultaneously.

The straightforward mathematical reference implementation would be:

```python
def heat(x, y):
    return np.exp(
        -.6 * (x*x + y*y) + .32*x*y
    )

def wave(x, y):
    return (
        np.cos(1.2*x*y + .25*y)
        * np.exp(-.35*(x*x + y*y))
    )

def reference(A, B):

    C = np.zeros_like(A)

    for i in range(2):
        for j in range(2):

            u = heat(A[i,0], B[0,j])
            v = heat(A[i,1], B[1,j])

            C[i,j] = wave(u, v)

    return C
```

**Our objective is to produce the same answer through the programmable neural processor.**

During inference, we do not call these Python implementations of `heat` or `wave`.

Instead, the instruction specifying this computation is stored in program memory, and the two mathematical functions are stored in the QUILL weights.

---

# Part II. Permanent memory

We now know what we want to compute.

Before executing it, we need to understand what the processor permanently remembers.

The complete compact model occupies **190,199 bytes on disk**.

It contains 18,471 double-precision numerical entries.

| Permanent component | Numerical entries | Purpose |
|---|---:|---|
| Program catalog | 2,464 | Stores the 41 programs |
| QUILL function bank | 12,898 | Stores the 16 mathematical functions |
| Original controller and program memory | 3,109 | Supports instruction decoding and execution |
| **Total** | **18,471** | |

The numerical tensors themselves occupy 147,768 bytes. The remainder is serialized execution code and archive overhead.

These numerical values are stored as frozen PyTorch buffers. The current model has zero registered trainable parameters.

We'll examine each of the three components separately.

---

## 2.1 Permanent component A — program memory

### What is a program?

A program is an ordered sequence of instructions.

An instruction describes a single mathematical operation, including:

- Which registers to read.
- Which mathematical functions to apply.
- How to combine intermediate results.
- Where to write the answer.
- Whether additional execution steps are required.

The current processor supports up to 12 instructions per program.

Each instruction contains exactly 13 numerical fields.

### The instruction format

Our entire heat-wave example can be represented using a single instruction.

Its actual stored numerical representation is

```text
[3, 2, 0, 1, 14, 15, 0, 0, 0, 0, 0, 0, 1]
```

Every number has a defined meaning.

| Position | Field | Value | Meaning in our program |
|---:|---|---:|---|
| 0 | Layout | 3 | Generalized matrix multiplication |
| 1 | Destination | 2 | Write to register 2 |
| 2 | First source | 0 | Read register 0 |
| 3 | Second source | 1 | Read register 1 |
| 4 | Pair function | 14 | Heat |
| 5 | Reduction function | 15 | Wave |
| 6 | Accumulation | 0 | Set destination directly |
| 7 | Mask | 0 | No mask |
| 8 | Valued mask | 0 | Disabled |
| 9 | Complement | 0 | Do not invert mask |
| 10 | Replace | 0 | Preserve unselected entries |
| 11 | Transposition | 0 | Neither matrix is transposed |
| 12 | Sweep | 1 | Process every inner matrix index |

In human-readable form:

```python
Instruction(
    layout="mxm",
    dst=2,
    a=0,
    b=1,
    fn="heat",
    reduce="wave"
)
```

The numerical instruction above is what the model actually receives after program retrieval.

### The available computation layouts

The first instruction field selects one of eight layouts.

A layout determines how numerical operands are arranged.

| Code | Layout | Meaning |
|---:|---|---|
| 0 | Stop | Finish execution |
| 1 | Zip | Combine corresponding matrix entries |
| 2 | Union | Combine matching entries and retain unmatched entries |
| 3 | Matrix–matrix | Combine matrix rows with matrix columns |
| 4 | Via | Update entries through successive intermediate vertices |
| 5 | Matrix–vector | Combine each row with a vector |
| 6 | Rows | Reduce each row to one value |
| 7 | LU | Perform a matrix factorization step |

Our instruction uses layout 3.

### The available mathematical functions

Fields 4 and 5 select mathematical functions from a common list.

| Code | Function | Implementation |
|---:|---|---|
| 0 | First operand | Affine/ReLU |
| 1 | Second operand | Affine/ReLU |
| 2 | Addition | Affine/ReLU |
| 3 | Subtraction | Affine/ReLU |
| 4 | Minimum | Affine/ReLU |
| 5 | Maximum | Affine/ReLU |
| 6 | AND | Affine/ReLU |
| 7 | OR | Affine/ReLU |
| 8 | Constant one | Affine/ReLU |
| 9 | Greater than | Affine/ReLU |
| 10 | Multiplication | QUILL |
| 11 | Schur function for LU | QUILL |
| 12 | Diffusion | QUILL |
| 13 | Phase interaction | QUILL |
| **14** | **Heat** | **QUILL** |
| **15** | **Wave** | **QUILL** |
| 16 | Log survival | QUILL |
| 17 | Flux | QUILL |
| 18–25 | Eight pendulum evolution outputs | QUILL |

The first ten functions are constructed using elementary neural circuits.

The remaining sixteen are represented by the shared QUILL function bank.

### How the programs are stored efficiently

The program catalog uses four tensors.

| Stored tensor | Shape | Contents |
|---|---:|---|
| `net.signs` | \(41\times16\) | Program addresses |
| `net.words` | \(41\times12\) | Instruction identifiers |
| `net.dictionary` | \(94\times13\) | Instruction definitions |
| `net.levels` | \(94\) | Possible instruction identifiers |

The total is

\[
41(16)+41(12)+94(13)+94
=
2464
\]

Why do we need both `words` and `dictionary`?

Because different programs can share identical instructions.

We store each distinct instruction once, then refer to it by number.

Our example is program 13.

```text
net.words[13]

[53, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  │
  └─── Instruction identifier 53
```

The actual instruction is stored at position 53 of the dictionary.

```text
net.dictionary[53]

[3, 2, 0, 1, 14, 15, 0, 0, 0, 0, 0, 0, 1]
```

Dictionary entry zero contains thirteen zeros. It represents an empty instruction, or stop.

The relationship is therefore:

```text
Program address
      │
      ▼
Program 13
      │
      ▼
[53, 0, 0, 0, ...]
      │
      ▼
Dictionary entry 53
      │
      ▼
[3, 2, 0, 1, 14, 15, 0, 0, 0, 0, 0, 0, 1]
      │
      ▼
R2 = generalized_product(R0, R1, heat, wave)
```

A more complicated example is program 10, which constructs a Gram matrix and then performs LU factorization.

```python
net.words[10]
```

contains

```python
[49, 93, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

Those two instruction definitions are:

```python
# Instruction 49
# R2 = transpose(R0) @ R0

[3, 2, 0, 0, 10, 2, 0, 0, 0, 0, 0, 1, 1]

# Instruction 93
# Perform LU factorization in R2

[7, 2, 2, 2, 11, 2, 0, 0, 0, 0, 0, 0, 1]
```

### How the program memory was constructed

This happens offline, before inference.

Each human-readable program is first assembled into a \(12\times13\) matrix, padded with stop instructions.

```python
pages = torch.stack([
    assemble(program, registers=6, capacity=12)
    for program in programs
])
```

`pages` now has shape

\[
41\times12\times13
\]

The repeated instructions are deduplicated.

```python
dictionary, ids = torch.unique(
    pages.reshape(-1, 13),
    dim=0,
    return_inverse=True
)

words = ids.reshape(41, 12)
```

For this particular catalog, the zero instruction sorts into dictionary position zero.

The program addresses are generated from different signed binary vectors.

These numerical tensors become permanent memory.

**At this point, our processor remembers what computations it can execute.**

It still needs to remember the mathematical functions themselves.

---

## 2.2 Permanent component B — the QUILL mathematical function bank

This is the part of the architecture that actually depends on our QUILL machinery.

The program instructions contain numerical identifiers such as 14 and 15.

Those numbers specify which mathematical function to use. They contain no information about how to compute the function.

That information lives here.

### The mathematical architecture

The function bank is a neural network with:

- Two scalar inputs.
- 800 hidden tanh neurons.
- Sixteen scalar outputs.

Its mathematical form is

\[
\boxed{
f_r(x,y)
\approx
c_r+
\sum_{d=1}^{25}
\sum_{j=1}^{32}
W_{dj,r}
\tanh\left(
\theta_{d1}x+\theta_{d2}y+b_j
\right)
}
\]

Let's define every variable.

| Symbol | Meaning |
|---|---|
| \(x,y\) | The two numerical inputs |
| \(d\) | Which of 25 projection directions we are using |
| \(j\) | Which of 32 shifts along that direction |
| \(r\) | Which of the sixteen output functions |
| \(\theta_d\) | A two-dimensional projection direction |
| \(b_j\) | A hidden neuron bias |
| \(W_{dj,r}\) | Contribution of that hidden neuron to function \(r\) |
| \(c_r\) | Constant output bias |

The hidden layer contains

\[
25\times32=800
\]

neurons.

All sixteen mathematical functions share these same hidden neurons.

Their readout coefficients differ.

### How QUILL constructs these weights

The original QUILL/QI–Radon compilation happens offline.

It starts with a desired function of two variables.

For example,

\[
H(x,y)=e^{-0.6(x^2+y^2)+0.32xy}
\]

The compiler approximates that function as a sum of one-dimensional functions along different projection directions.

\[
H(x,y)
\approx
c+
\sum_{d=1}^{25}
p_d(\theta_{d1}x+\theta_{d2}y)
\]

A projection takes a two-dimensional point and maps it onto a one-dimensional coordinate.

For example,

\[
t=0.8x+0.6y
\]

The function \(p_d\) determines how much the projection along direction \(d\) contributes to the final answer.

The original construction uses degree-24 polynomial projection and directional quasi-interpolation to construct these profiles.

Each one-dimensional profile is then represented using shifted tanh functions.

\[
p_d(t)\approx
\sum_j w_{dj}\tanh(t+b_j)
\]

The original QUILL construction used 153 centers per direction.

The compact model subsequently compressed those profiles to 32 centers per direction using a shared least-squares change of basis.

This gives us the final 800-neuron mathematical bank.

The consequences are important:

- The mathematical functions are constructed before inference.
- The original functions are no longer needed during inference.
- The approximation quality depends on the compilation and compression.
- New mathematical primitives require new readout coefficients and potentially a larger hidden layer.

### The four stored tensors

| Tensor | Shape | Numerical entries |
|---|---:|---:|
| `F.directions` | \(25\times2\) | 50 |
| `F.shifts` | \(32\) | 32 |
| `F.readout` | \(800\times16\) | 12,800 |
| `F.bias` | \(16\) | 16 |
| **Total** | | **12,898** |

The first-layer weights are stored efficiently because the 32 neurons associated with each direction reuse the same projection.

The complete bank evaluation is only:

```python
def bank(xy):

    z = (
        (xy @ F.directions.T).unsqueeze(-1)
        + F.shifts
    )

    return (
        torch.tanh(z).flatten(1)
        @ F.readout
        + F.bias
    )
```

We'll evaluate this numerically when our running example reaches the function bank.

---

## 2.3 Permanent component C — the controller

The controller is responsible for executing the general mathematical structure.

Its fixed constants include:

- Register identifiers.
- Function identifiers.
- Layout identifiers.
- Accumulation identifiers.
- Instruction-field limits.
- The original 16-address program decoder.
- The original program table.

The expanded 41-program catalog wraps the original processor, which is why some redundant program memory remains.

The controller also contains a collection of fixed neural circuits.

These circuits implement selection, comparisons, Boolean operations and conditional movement of numerical values.

We need to establish how these circuits work before using them.

### ReLU

The basic activation is

\[
R(x)=\max(0,x)
\]

We'll use `R` throughout the code.

### The neural gate

Suppose we have a numerical value \(x\) and an enable signal \(b\), where \(b\in\{0,1\}\).

We want to selectively pass or suppress the numerical value.

\[
\operatorname{gate}(x,b)=
\begin{cases}
x&b=1\\
0&b=0
\end{cases}
\]

For bounded \(x\), this can be implemented using two ReLU neurons.

\[
\boxed{
\operatorname{gate}(x,b)=
R(x+K(b-1))-R(-x+K(b-1))
}
\]

Here \(K\) is a sufficiently large positive constant.

When \(b=1\), the result becomes

\[
R(x)-R(-x)=x
\]

When \(b=0\), the two neurons receive negative inputs, provided \(|x|\le K\), and the result becomes zero.

```python
def gate(x, b, bound=2**30):
    d = (b-1.) * bound
    return R(x+d) - R(-x+d)
```

This is the fundamental mechanism the processor uses to make numerical decisions.

### The remaining elementary circuits

```python
def both(x, y):
    return R(x+y-1.)

def either(x, y):
    return x + R(y-x)

def eq(x, k):
    return R(1. - R(x-k) - R(k-x))

def clip(x, r):
    return x - R(x-r) + R(-x-r)

def pos(x):
    t = (R(x) - R(x-1.)) * 2**32
    return R(t-1.) - R(t-2.)

def bit(x):
    return pos(R(x) + R(-x))

def select(x, codes):
    d = x - codes
    return R(1. - R(d) - R(-d))

def sharpen(t):
    for g in (131072., 262144., 262144.):
        a = t * g
        t = R(a) - R(a-1.)
    return t
```

| Circuit | Mathematical purpose |
|---|---|
| `both` | Logical AND for binary values |
| `either` | Maximum, equivalent to OR for binary values |
| `eq` | Detect equality between integer codes |
| `clip` | Restrict a value to a specified interval |
| `pos` | Detect whether a number is positive |
| `bit` | Detect whether a number is nonzero |
| `select` | Compare a number to all possible identifiers |
| `sharpen` | Amplify a positive signal and saturate at one |

Two of these are particularly important.

**Equality detection**

\[
\operatorname{eq}(x,k)=R(1-|x-k|)
\]

For integer inputs, this returns exactly one when \(x=k\) and zero otherwise.

**Selection**

Given

\[
x=2
\]

and

\[
\text{codes}=[0,1,2,3,4,5]
\]

the operation

```python
select(x, codes)
```

produces

\[
[0,0,1,0,0,0]
\]

This is called a **one-hot vector**. Exactly one position is enabled.

The processor uses this representation to select registers and mathematical functions.

There is an approximation limitation here. The positive and nonzero detectors have a transition region between \(2^{-32}\) and \(2^{-31}\). Extremely small nonzero numbers may be treated as zero.

---

**Checkpoint**

We have now completely specified the permanent components.

The processor possesses:

- A numerical representation of 41 programs.
- A shared neural network representing sixteen mathematical functions.
- Fixed circuitry capable of interpreting the programs and moving numerical values.

None of our input matrices have been processed yet.

---

# Part III. Working memory and input construction

## 3.1 Registers

A register is a named storage location for an intermediate numerical result.

Our processor has six registers:

\[
R_0,R_1,R_2,R_3,R_4,R_5
\]

Each register stores a matrix.

For our running example, the initial assignment is:

| Register | Initial contents | Purpose |
|---|---|---|
| \(R_0\) | Matrix \(A\) | First input |
| \(R_1\) | Matrix \(B\) | Second input |
| \(R_2\) | Empty | Destination |
| \(R_3\) | Empty | Available |
| \(R_4\) | Empty | Available |
| \(R_5\) | Empty | Available |

## 3.2 Presence matrices

Every register actually contains two matrices.

The first contains numerical values.

The second contains binary flags indicating which numerical entries exist.

We call the second matrix the **presence pattern**, or support.

For example, we might have

\[
D=
\begin{bmatrix}
3&0\\
0&7
\end{bmatrix}
\]

and

\[
P=
\begin{bmatrix}
1&1\\
0&1
\end{bmatrix}
\]

This means:

- The top-right entry exists and has numerical value zero.
- The bottom-left entry is absent.

That distinction is particularly important for graph algorithms, where an edge with cost zero is different from an absent edge.

For our example, both input matrices have every entry present.

## 3.3 The complete input activation

For an \(n\times n\) problem, we package everything into one activation vector of length

\[
\underbrace{16}_{\text{program key}}
+
\underbrace{1}_{\text{status}}
+
\underbrace{156}_{\text{instruction space}}
+
\underbrace{6n^2}_{\text{register values}}
+
\underbrace{6n^2}_{\text{presence}}
\]

Therefore

\[
\boxed{\operatorname{width}(h)=173+12n^2}
\]

For our 2×2 example, the input contains 221 numbers.

```text
Input activation h

  0 ┌──────────────────────────────┐
    │ Program selection key        │  16
 16 ├──────────────────────────────┤
    │ Status                       │   1
 17 ├──────────────────────────────┤
    │ Reserved instruction space   │ 156
173 ├──────────────────────────────┤
    │ R0 = A                       │   4
    │ R1 = B                       │   4
    │ R2                           │   4
    │ R3                           │   4
    │ R4                           │   4
    │ R5                           │   4
197 ├──────────────────────────────┤
    │ Six presence matrices        │  24
221 └──────────────────────────────┘
```

The instruction space initially contains zeros because we're selecting a stored program.

## 3.4 Actual input construction

```python
import numpy as np
import torch
from torch import relu as R

net = torch.jit.load(
    "results/quill_machine/stress/workloads.pt"
).eval()

M = net.machine
F = M.bank

n = 2

a, b = np.random.default_rng(20261218).uniform(
    -.95, .95, (2, 16, 16)
)

A = torch.tensor(a[:n, :n])
B = torch.tensor(b[:n, :n])

planes = torch.zeros(
    2, 6, n, n,
    dtype=torch.float64
)

planes[0, 0] = A
planes[0, 1] = B

planes[1, :2] = 1

q = net.signs[13] / 4

h = torch.cat([
    q,
    q.new_zeros(157),
    planes.flatten()
])
```

The names `net`, `M` and `F` refer to groups of permanent weights.

```text
net     Complete model and expanded catalog
M       Original processor and controller
F       QUILL mathematical function bank
```

The caller supplies the numerical matrices and the program key.

In this experiment, we already know which program we want, so the caller obtains its key directly from the stored address matrix.

The neural model does not independently infer the user's intended algorithm.

---

# Part IV. Program retrieval and execution initialization

We now have a fully specified processor and a fully specified input.

**Inference begins here.**

The first job is to retrieve the correct program from permanent memory.

## 4.1 Convert the program key into a selector

The actual key for our running program is

\[
q=\frac14[
-1,1,-1,1,1,1,1,-1,
1,1,1,-1,-1,-1,-1,-1
]
\]

Every coordinate has magnitude 0.25.

The first operation restores the positive and negative signs.

```python
x = R(8*q + 1.) - R(8*q - 1.) - 1.
```

For a positive coordinate,

\[
R(3)-R(1)-1=1
\]

For a negative coordinate,

\[
R(-1)-R(-3)-1=-1
\]

We now have a vector of sixteen positive and negative ones.

The network multiplies that vector by its stored address matrix.

\[
s=xK^\top
\]

where

\[
K\in\mathbb R^{41\times16}
\]

is `net.signs`.

```python
scores = x @ net.signs.T
```

The result contains 41 dot products.

The actual scores include:

```text
Program 0     -4
Program 1     -2
Program 2      4
Program 3      2
...
Program 12    -4
Program 13    16
Program 14     6
Program 15     8
...
```

A perfect match produces 16.

A single sign mismatch reduces the score to 14.

Consequently, a threshold of 15.5 separates a clean match from all other clean addresses.

```python
hit = sharpen(scores - 15.5)
```

The resulting vector is

\[
\text{hit}=[0,\ldots,0,1,0,\ldots,0]
\]

with the one at position 13.

## 4.2 Retrieve the instruction identifiers

Multiply the selector by the stored program matrix.

\[
\text{ids}=\text{hit}\cdot\text{words}
\]

The dimensions are

\[
(1\times41)(41\times12)
=
1\times12
\]

```python
ids = hit @ net.words
```

The result is

```python
[53, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

## 4.3 Expand the identifiers into complete instructions

Each identifier is compared with the 94 possible dictionary identifiers.

```python
one_hot = select(
    ids[:, None],
    net.levels
)
```

This produces a \(12\times94\) one-hot matrix.

We multiply it by the instruction dictionary.

\[
(12\times94)(94\times13)
=
12\times13
\]

```python
instructions = one_hot @ net.dictionary
```

The result is

```text
[3, 2, 0, 1, 14, 15, 0, 0, 0, 0, 0, 0, 1]
[0, 0, 0, 0,  0,  0, 0, 0, 0, 0, 0, 0, 0]
[0, 0, 0, 0,  0,  0, 0, 0, 0, 0, 0, 0, 0]
...
```

Here is the complete function implementing Sections 4.1–4.3.

```python
def enter(h):

    q = h[:16]

    x = R(8*q+1.) - R(8*q-1.) - 1.

    hit = sharpen(
        x @ net.signs.T - 15.5
    )

    ids = hit @ net.words

    row = (
        select(ids[:, None], net.levels)
        @ net.dictionary
    )

    return torch.cat([
        F.keys[15],
        h[16:17],
        row.flatten(),
        h[173:]
    ])
```

The program has now moved from permanent memory into working memory using matrix multiplication and ReLU.

## 4.4 Validate the instructions

There is an additional decoder because of how the expanded catalog was implemented.

The original processor has sixteen addresses.

- Addresses 0–14 retrieve its original programs.
- Address 15 reads instructions directly from the activation.

The preceding function inserts the retrieved 41-program catalog instructions into the activation and selects original address 15.

The original decoder then runs.

```python
def decode(h):

    s = h[:16] @ F.keys.T

    z = R(8*s-5) - R(8*s-6)

    keys = sharpen(
        z @ F.competition - .75
    ) * F.occupied

    tape = (
        keys @ M.memory
        + gate(h[17:173], keys[15])
    )

    d = tape.reshape(12, 13, 1) - M.levels

    dist = R(d) + R(-d)

    hats = (
        R(2.-4.*dist)
        - R(1.-4.*dist)
    )

    flags = (
        R(4.*hats-2.)
        - R(4.*hats-3.)
    )

    nearest = flags @ M.levels

    damage = (
        R(1.-hats.sum(-1))
        + R(nearest-M.limits)
    ).sum()

    return gate(
        nearest,
        sharpen((1.-damage)-.875)
    )
```

This function performs two jobs.

### Original address decoding

`F.keys` contains sixteen mutually orthogonal unit vectors. Orthogonal means the dot product of different keys is zero.

Our direct-input address produces

\[
s=[0,0,\ldots,0,1]
\]

`F.competition` has positive ones on its diagonal and negative ones everywhere else. It suppresses competing address activations.

`F.occupied` indicates which addresses are available.

`M.memory` is the original \(16\times156\) program matrix. Its last row is zero.

Therefore, for this example,

```python
keys @ M.memory
```

produces zeros, while

```python
gate(h[17:173], keys[15])
```

passes the retrieved program through unchanged.

### Instruction validation

Every instruction field is supposed to be a small integer.

`M.levels` contains the integers 0–25.

For every field, the processor computes its distance from each possible integer.

`hats` and `flags` construct a rounded integer representation with a tolerance around the correct values.

`M.limits` contains

```python
[7, 5, 5, 5, 25, 25, 5, 6, 1, 1, 1, 3, 1]
```

These are the maximum permissible values for the thirteen fields.

`damage` accumulates evidence of malformed instructions. If enough damage is detected, the retrieved program is suppressed.

Our program is clean. Its `damage` is zero.

The repeated address decoding and instruction validation consume a meaningful amount of computation, especially for small matrices.

---

## 4.5 Initialize the changing processor state

The original working memory now gets supplemented with intermediate execution variables.

| Variable | Shape for 2×2 | Meaning |
|---|---|---|
| `D` | \(6\times2\times2\) | Register values |
| `P` | \(6\times2\times2\) | Register presence |
| `W` | \(12\times13\) | Remaining instructions |
| `k` | Scalar | Current inner matrix index |
| `S` | \(2\times2\) | Partial answer |
| `E` | \(2\times2\) | Whether a partial answer exists |
| `axis` | \(1\times2\) | Coordinate labels `[0,1]` |
| `valid` | Scalar | Whether execution remains valid |

The initialization is:

```python
h = enter(h)

W = decode(h)

D, P = h[173:].reshape(2, 6, n, n)

axis = torch.arange(
    n, dtype=h.dtype
)[None, :]

S = torch.zeros_like(D[0])
E = torch.zeros_like(S)

k = h.new_zeros(())

valid = bit(W[0, 0])
```

At this point:

```text
Current instruction    Matrix product
Pair function          Heat
Reduction function     Wave

R0                     A
R1                     B
R2                     Empty

k                      0
Partial answer S       All zeros
Partial presence E     All zeros
Valid                  1
```

We are ready to execute the computation.

---

# Part V. Executing the program

This is the central part of the architecture.

The processor repeatedly applies the same state transformation.

Each application is called a **processor step**.

A single instruction may require several processor steps. Our example requires two because our matrices have two inner coordinates.

## 5.0 The map of a single processor step

Every step executes the following stages in order.

```text
Current instruction and working memory
                 │
                 ▼
      5.1 Decode instruction
                 │
                 ▼
      5.2 Read selected registers
                 │
                 ▼
      5.3 Arrange operand pairs
                 │
                 ▼
      5.4 Evaluate pair function
                 │
                 ▼
      5.5 Combine intermediate results
                 │
                 ▼
      5.6 Apply accumulation and masks
                 │
                 ▼
      5.7 Write, validate and advance
                 │
                 ▼
          Updated working memory
```

Here is the complete top-level function for that process.

Every individual function it calls is explained in the corresponding section below.

```python
def step(D, P, W, k, S, E, axis):

    # 5.1 Decode the instruction

    cmd = W[0]

    m, dst, ra, rb, f, g, acc, mask, ta, tb = (
        controls(cmd)
    )

    # 5.2 Read registers

    a, pa = read(D, ra, ta), read(P, ra, ta)
    b, pb = read(D, rb, tb), read(P, rb, tb)

    zero = torch.zeros_like(k)

    old, po = (
        read(D, dst, zero),
        read(P, dst, zero)
    )

    # 5.3 Arrange operands
    # 5.4 Compute mathematical terms

    col = R(1. - R(axis-k) - R(k-axis))

    below = (
        R(axis-k) - R(axis-k-1.)
    ).T

    term, pt, risk = terms(
        a, pa, b, pb, m, f, col, below
    )

    # 5.5 Combine intermediate results

    value, pv, partial, have, bad = combine(
        term, pt, S, E, m, g
    )

    # 5.6 Accumulate and mask

    result, pattern = destination(
        D, P, old, po, value, pv,
        acc, mask, cmd, zero
    )

    # 5.7 Write, validate and advance

    return commit(
        D, P, W, k, m, dst, cmd[12],
        result, pattern, partial, have,
        risk, bad
    )
```

Let's now follow those seven stages in order.

---

## 5.1 Decode the current instruction

The current instruction is always the first row of `W`.

```python
cmd = W[0]
```

For us,

```python
cmd = [3, 2, 0, 1, 14, 15, 0, 0, 0, 0, 0, 0, 1]
```

We need to convert each numerical identifier into an enable signal.

```python
def controls(cmd):

    m = select(cmd[0], M.modes)

    dst, ra, rb = [
        select(i, M.addresses)
        for i in cmd[1:4]
    ]

    f, g = [
        select(i, M.functions)
        for i in cmd[4:6]
    ]

    acc = select(
        cmd[6], M.accumulators
    )

    mask = select(
        cmd[7]-1., M.addresses
    )

    tr = cmd[11]

    ta = eq(tr, 1.) + eq(tr, 3.)
    tb = eq(tr, 2.) + eq(tr, 3.)

    return m, dst, ra, rb, f, g, acc, mask, ta, tb
```

Every output is defined below.

| Variable | Meaning | Value in our example |
|---|---|---|
| `m` | Layout selector | Position 3 enabled |
| `dst` | Destination register selector | Position 2 enabled |
| `ra` | First source register selector | Position 0 enabled |
| `rb` | Second source register selector | Position 1 enabled |
| `f` | Pair-function selector | Position 14 enabled |
| `g` | Reduction-function selector | Position 15 enabled |
| `acc` | Accumulation selector | Position 0 enabled |
| `mask` | Mask register selector | All zeros |
| `ta` | Transpose first input | 0 |
| `tb` | Transpose second input | 0 |

For example, the register selectors are

```python
ra  = [1, 0, 0, 0, 0, 0]
rb  = [0, 1, 0, 0, 0, 0]
dst = [0, 0, 1, 0, 0, 0]
```

The layout selector is

```python
m = [0, 0, 0, 1, 0, 0, 0, 0]
```

These signals determine which parts of the processor contribute to the result.

---

## 5.2 Read the selected registers

The processor needs the selected input matrices, their presence patterns and the previous contents of the destination register.

The mathematical operation for reading a register is

\[
X_{\text{selected}}
=
\sum_{r=0}^{5}
\operatorname{gate}(X_r,s_r)
\]

where \(s\) is the one-hot register selector.

```python
def read(X, r, t):

    x = gate(
        X, r[:, None, None]
    ).sum(0)

    return (
        gate(x, 1.-t)
        + gate(x.T, t)
    )
```

The expression `r[:, None, None]` gives each register selector a shape compatible with a full matrix.

The first gate suppresses the five unwanted registers.

The summation combines the six resulting matrices.

The final two gates select either the original or transposed matrix.

For our example,

\[
a=A,\qquad b=B
\]

and

\[
p_a=p_b=
\begin{bmatrix}
1&1\\
1&1
\end{bmatrix}
\]

The previous destination `old` and its presence `po` are both zero matrices.

---

## 5.3 Arrange the operand pairs

We now have the two input matrices.

The next question is which individual numbers should be paired together.

For our matrix product, at iteration \(k\), we want

\[
L_{ij}=A_{ik}
\]

\[
U_{ij}=B_{kj}
\]

This means selecting column \(k\) of \(A\) and row \(k\) of \(B\).

### Construct a coordinate selector

We start with

\[
\text{axis}=[0,1]
\]

At the first iteration,

\[
k=0
\]

The neural equality circuit produces

```python
col = R(1. - R(axis-k) - R(k-axis))
```

giving

\[
\text{col}=[1,0]
\]

Its transpose is

\[
\text{row}=
\begin{bmatrix}
1\\0
\end{bmatrix}
\]

The code also constructs

```python
below = (
    R(axis-k) - R(axis-k-1.)
).T
```

which identifies coordinates greater than \(k\). This is used by LU factorization.

### Extract the desired column and row

```python
c = gate(a, col).sum(1, True)
r = gate(b, row).sum(0, True)
```

The resulting shapes are \(2\times1\) and \(1\times2\).

\[
c=
\begin{bmatrix}
0.460804\\
-0.849108
\end{bmatrix}
\]

\[
r=
\begin{bmatrix}
0.191189&0.091713
\end{bmatrix}
\]

### Broadcast the operands

Broadcasting is the tensor operation of logically expanding dimensions of size one so that two arrays can participate in elementwise computation.

The left operand becomes

\[
L=
\begin{bmatrix}
0.460804&0.460804\\
-0.849108&-0.849108
\end{bmatrix}
\]

The right operand becomes

\[
U=
\begin{bmatrix}
0.191189&0.091713\\
0.191189&0.091713
\end{bmatrix}
\]

We now have four mathematical input pairs.

```text
Position (0,0)    ( 0.460804, 0.191189)
Position (0,1)    ( 0.460804, 0.091713)
Position (1,0)    (-0.849108, 0.191189)
Position (1,1)    (-0.849108, 0.091713)
```

The processor is ready to evaluate the mathematical function.

### How the other layouts fit into the same machinery

The controller supports alternative operand arrangements using the same gates.

| Selector | Operand arrangement |
|---|---|
| `local` | Corresponding entries of two matrices |
| `outer` | A selected column paired with a selected row |
| `mv` | Matrix entries paired with a vector |
| `rows` | Entries of the original matrix |
| `lu` | Special operands for matrix factorization |

In our case,

```python
mm    = 1
outer = 1
local = 0
union = 0
mv    = 0
rows  = 0
lu    = 0
```

The full code covering all layouts appears at the end of the next section, once we've defined the mathematical operations it invokes.

---

## 5.4 Evaluate the selected mathematical function

This stage contains three nested operations.

```text
binary(x, y, presence, function)
    │
    ├── Elementary mathematical circuitry
    │
    └── quill(x, y, enable, selected_outputs)
            │
            ├── Domain validation
            ├── bank(xy)
            └── Select requested output
```

We'll examine them from the innermost mathematical operation outward.

### 5.4.1 Evaluate the QUILL bank

Recall our four permanent mathematical tensors from Section 2.2.

The processor packs our four input pairs into a matrix

\[
X\in\mathbb R^{4\times2}
\]

Then it performs the following operations.

**Projection**

\[
P=X\Theta^\top
\]

Dimensions:

\[
(4\times2)(2\times25)
=
4\times25
\]

Each pair has now been projected along 25 directions.

**Add the shifts**

\[
Z_{i,d,j}=P_{i,d}+b_j
\]

Dimensions:

\[
4\times25\times32
\]

**Apply tanh**

\[
U_{i,d,j}=\tanh(Z_{i,d,j})
\]

**Flatten the hidden layer**

\[
U\in\mathbb R^{4\times800}
\]

**Compute the outputs**

\[
Y=UW+c
\]

Dimensions:

\[
(4\times800)(800\times16)
=
4\times16
\]

The actual code is:

```python
def bank(xy):

    z = (
        (xy @ F.directions.T).unsqueeze(-1)
        + F.shifts
    )

    return (
        torch.tanh(z).flatten(1)
        @ F.readout
        + F.bias
    )
```

All four positions and all sixteen output functions are evaluated together.

### 5.4.2 An actual numerical neuron evaluation

Let's follow the first input pair through the stored weights.

\[
x=0.4608039841,\qquad
y=0.1911889399
\]

The first actual stored direction is

\[
\theta_0=(1.9798989873,0)
\]

Its projection is

\[
p_0=1.9798989873x+0y
\]

\[
p_0=0.9123453415
\]

The first stored shift is

\[
b_0=-4.48
\]

Therefore the first hidden neuron receives

\[
z_0=0.9123453415-4.48
\]

\[
z_0=-3.5676546585
\]

The hidden activation is

\[
u_0=\tanh(-3.5676546585)
\]

\[
u_0=-0.9984083090
\]

The stored weight connecting that neuron to the heat output is

\[
W_{0,4}=0.00404963555
\]

Its contribution is

\[
u_0W_{0,4}
=
-0.00404318978
\]

Summing the contributions from all 800 neurons produces

\[
1.07928958257211
\]

The stored heat output bias is

\[
-0.19338312599866
\]

The final neural output is therefore

\[
\boxed{
H_{\text{MLP}}(x,y)
=
0.88590645657346
}
\]

That is the actual numerical result from the model.

The same hidden activations simultaneously generated all sixteen function outputs.

| Function | Actual output for this input pair |
|---|---:|
| Product | 0.0881006252 |
| Schur | 0.2045199223 |
| Diffusion | 0.4369325693 |
| Phase | 0.6186610554 |
| **Heat** | **0.8859064566** |
| Wave | 0.9057941571 |
| Log survival | -0.0177772074 |
| Flux | 0.4759502855 |
| Forward pendulum position | 0.4983346331 |
| Forward pendulum velocity | -0.0438426421 |
| Damped position | 0.4943798540 |
| Damped velocity | -0.0532172740 |
| Reverse position | 0.3142540813 |
| Reverse velocity | 0.3836887721 |
| Longer-step position | 0.4185631526 |
| Longer-step velocity | -0.2692775955 |

We only want the heat output.

### 5.4.3 Select the requested QUILL output

Our function identifier is 14.

The first ten function identifiers belong to elementary operations, so the corresponding QUILL output index is

\[
14-10=4
\]

The final sixteen entries of our selector `f` contain the QUILL selection signals.

```python
heads = f[10:]
```

A head here simply means one output of the function bank.

```text
Output index   0  1  2  3  4  5  6  7 ...
Enable         0  0  0  0  1  0  0  0 ...
                           ↑
                          Heat
```

The complete evaluation function is:

```python
def quill(x, y, use, heads):

    u = gate(x, use)
    v = gate(y, use)

    bad = pos(
        R(u-1.) + R(-1.-u)
        + R(v-1.) + R(-1.-v)
    )

    xy = torch.stack([
        clip(u, 1.),
        clip(v, 1.)
    ], -1).reshape(-1, 2)

    Y = bank(xy).reshape(*use.shape, 16)

    chosen = gate(Y, heads, 8.).sum(-1)

    return gate(chosen, use), bad
```

The arguments are:

- `x`, `y` — numerical operand matrices.
- `use` — which positions require a QUILL evaluation.
- `heads` — which function output is selected.

The `bad` signal detects inputs outside the supported box \([-1,1]^2\), subject to the numerical comparison tolerance.

The clipping operation keeps evaluations within the compiled domain. A range violation on an enabled operand causes the final result to be rejected.

The output-selection gate uses a bound of eight.

### 5.4.4 Combine elementary and QUILL functions

The encompassing function `binary` supports all 26 possible operations.

```python
def binary(x, y, p, f):

    d = R(x-y)

    u = bit(x)
    v = bit(y)

    basic = (
        gate(x, f[0])
        + gate(y, f[1])
        + gate(x+y, f[2])
        + gate(x-y, f[3])
        + gate(x-d, f[4])
        + gate(y+d, f[5])
        + both(both(u,v), f[6])
        + both(either(u,v), f[7])
        + f[8]
        + both(pos(x-y), f[9])
    )

    use = both(p, f[10:].sum())

    val, bad = quill(
        x, y, use, f[10:]
    )

    return gate(basic, p) + val, bad
```

The variable `p` indicates which operand pairs exist.

The elementary minimum and maximum are constructed using

\[
\min(x,y)=x-R(x-y)
\]

\[
\max(x,y)=y+R(x-y)
\]

All ten elementary candidates are computed and gated.

For heat, the elementary gates are all disabled.

Only the selected QUILL result contributes.

### 5.4.5 The complete term-generation function

We've now defined everything needed to implement the operand formation from Section 5.3 and the mathematical evaluation from Section 5.4.

There is one additional helper for combining matrices with different presence patterns.

```python
def merge(x, px, y, py, z):

    return (
        gate(z, both(px, py))
        + gate(x, 1.-py)
        + gate(y, 1.-px)
    )
```

Here `z` is the candidate result when both inputs exist.

| \(x\) present | \(y\) present | Returned value |
|---|---|---|
| No | No | Zero |
| Yes | No | \(x\) |
| No | Yes | \(y\) |
| Yes | Yes | \(z\) |

Missing entries must contain zero numerical payloads.

The complete `terms` function is:

```python
def terms(a, pa, b, pb, m, f, col, below):

    # Determine operand layout.

    union, mm, via, mv, rows, lu = m[2:]

    outer = mm + via
    local = m[1] + union + rows

    row = col.T

    # Extract current column and row.

    c = gate(a, col).sum(1, True)
    r = gate(b, row).sum(0, True)

    pc = both(pa, col).sum(1, True)
    pr = both(pb, row).sum(0, True)

    # Construct numerical operands.

    left = (
        gate(a, local+mv)
        + gate(c, outer)
    )

    right = (
        gate(b, local)
        + gate(r, outer)
        + gate(b[:, :1].T, mv)
    )

    # Construct operand presence.

    lp = (
        both(pa, local+mv)
        + both(pc, outer)
    )

    rp = (
        both(pb, local)
        + both(pr, outer)
        + both(pb[:, :1].T, mv)
    )

    ok = both(lp, rp)
    ok = ok + both(pa, rows) - both(ok, rows)

    # Additional LU operands.

    active = both(
        lu,
        both(below, below.T+col)
    )

    pivot = gate(c, row).sum(0, True)

    norm = (pivot-1.) * 5.

    rb = gate(r, 1.-col) + col

    left = left + gate(.5*(c+rb), active)
    right = right + gate(norm, active)

    # Main mathematical evaluation.

    val, bad = binary(
        left, right, ok+active, f
    )

    # Additional LU evaluation.

    neg, risk = quill(
        .5*(c-rb),
        norm.expand_as(a),
        active,
        f[10:]
    )

    update = val - neg

    mult = both(active, col)

    luval = (
        gate(a, 1.-mult)
        + gate(update, mult)
        - gate(update, both(active, 1.-col))
    )

    bad = either(
        bad, either(risk, both(1.-pa, lu))
    )

    # Choose the appropriate layout result.

    val = (
        gate(val, 1.-lu-union)
        + gate(luval, lu)
        + gate(merge(a, pa, b, pb, val), union)
    )

    present = (
        gate(ok, 1.-union)
        + both(either(pa, pb), union)
        + lu
    )

    return val, present, bad
```

### Why is there an additional QUILL evaluation for LU?

LU factorization is a method of decomposing a matrix into lower- and upper-triangular matrices.

Its elimination step requires calculations involving

\[
\frac{ab}{p}
\]

where \(p\) is the current diagonal pivot.

The processor uses the stored Schur function

\[
F(x,y)=\frac{x^2}{1+0.2y}
\]

and the identity

\[
\boxed{
\frac{ab}{p}
=
F\left(\frac{a+b}{2},5(p-1)\right)
-
F\left(\frac{a-b}{2},5(p-1)\right)
}
\]

This follows from

\[
\left(\frac{a+b}{2}\right)^2
-
\left(\frac{a-b}{2}\right)^2
=ab
\]

The two QUILL calls implement the two terms of that identity.

`active` identifies the matrix entries that need elimination. `mult` identifies entries where the elimination multipliers should be stored.

This mechanism requires bounded operands and used pivots in the range \([0.8,1.2]\).

For our heat-wave program, `lu=0`.

The LU-specific contributions disappear through the gates, although the default forward implementation still performs the extra function-bank evaluation.

### Result of Section 5.4

On the first iteration, we have now produced

\[
\boxed{
T^{(0)}=
\begin{bmatrix}
0.88590646&0.88787243\\
0.60261816&0.62967133
\end{bmatrix}
}
\]

`term` contains that matrix.

`pt` indicates that all four entries exist.

`risk` is zero.

We are ready to combine this with the partial answer.

---

## 5.5 Combine intermediate results

There are three possible ways the processor can use the newly computed terms.

1. Use the terms directly.
2. Combine them with the previous partial answer.
3. Reduce each row independently.

The instruction determines which result survives.

### Matrix-matrix reduction

For our program, the desired sequence is

\[
S_0=T^{(0)}
\]

and subsequently

\[
S_k=G(S_{k-1},T^{(k)})
\]

This is called a **fold**.

A fold takes an existing partial answer and combines it with the next term.

The code is

```python
comb, bad = binary(
    S,
    term,
    both(mm, both(E, pt)),
    g
)

partial = merge(
    S, E, term, pt, comb
)

have = either(E, pt)
```

The variable `E` indicates whether an earlier partial answer exists.

This matters because zero is not necessarily an identity element of the chosen mathematical function.

In particular,

\[
G(0,x)\ne x
\]

in general.

We must therefore initialize the partial answer with the first term, rather than combining it with an arbitrary numerical zero.

On the first iteration, `E=0`, so `merge` returns the new term.

On subsequent iterations, `E=1`, so `merge` returns the combined result.

### Alternative row reduction

Other layouts, such as matrix-vector multiplication, need to reduce an entire row.

Suppose we want the maximum of

\[
[4,2,7,3]
\]

The processor uses a reduction tree.

```text
4       2       7       3
 \     /         \     /
  max             max
   4               7
    \             /
          max
           7
```

The mathematical identity is

\[
\max(a,b)=b+R(a-b)
\]

The implementation also accounts for missing entries.

```python
def maximum(x, p):

    while x.shape[1] > 1:

        end = x.shape[1] // 2 * 2

        a = x[:, :end:2]
        b = x[:, 1:end:2]

        u = p[:, :end:2]
        v = p[:, 1:end:2]

        z = (
            gate(b+R(a-b), both(u,v))
            + gate(a, 1.-v)
            + gate(b, 1.-u)
        )

        x = torch.cat([
            z, x[:, end:]
        ], 1)

        p = torch.cat([
            either(u,v), p[:, end:]
        ], 1)

    return x
```

If there is an odd number of entries, the final entry is carried into the next reduction level.

The loop length depends on the matrix dimension.

The minimum is obtained using

\[
\min(x)=-\max(-x)
\]

This allows the same reduction tree to calculate both simultaneously.

```python
def reduce_rows(x, p, f):

    count = p.sum(1, True)

    ok = pos(count)

    hi, lo = maximum(
        torch.cat([x, -x]),
        torch.cat([p, p])
    ).chunk(2)

    nz = bit(x).sum(1, True)

    y = (
        gate(x.sum(1, True), f[2])
        - gate(lo, f[4])
        + gate(hi, f[5])
        + both(
            1.-pos(count-nz), f[6]
        )
        + both(pos(nz), f[7])
    )

    return (
        gate(y, ok).expand_as(x),
        ok.expand_as(p)
    )
```

`count` measures how many entries exist in each row.

`nz` measures how many entries are numerically nonzero.

Those two counts support logical AND and OR reductions.

This circuit implements five reduction choices:

- Sum
- Minimum
- Maximum
- AND
- OR

### Select the correct combination mechanism

The complete function is:

```python
def combine(term, pt, S, E, m, g):

    mm = m[3]

    # Matrix-matrix fold.

    comb, bad = binary(
        S,
        term,
        both(mm, both(E, pt)),
        g
    )

    partial = merge(
        S, E, term, pt, comb
    )

    have = either(E, pt)

    # Alternative row reduction.

    red = m[5] + m[6]

    reduced, exists = reduce_rows(
        term, pt, g
    )

    # Select the requested result.

    value = (
        gate(term, 1.-mm-red)
        + gate(partial, mm)
        + gate(reduced, red)
    )

    pv = (
        both(pt, 1.-mm-red)
        + both(have, mm)
        + both(exists, red)
    )

    return value, pv, partial, have, bad
```

In our running example,

```python
mm = 1
red = 0
```

Therefore,

```python
value = partial
```

The row reduction circuitry is evaluated, but its result is discarded.

---

## 5.6 Apply accumulation and masking

We now have a candidate numerical result.

Before writing it into a register, we need to answer two questions.

1. Should the result replace the previous destination or combine with it?
2. Which entries are allowed to change?

These are called accumulation and masking.

### Accumulation

The accumulation field supports six operations.

| Code | Operation |
|---:|---|
| 0 | Set |
| 1 | Add |
| 2 | Minimum |
| 3 | Maximum |
| 4 | AND |
| 5 | OR |

For example, the addition setting means

\[
R_{\text{destination}}
\leftarrow
R_{\text{destination}}+\text{value}
\]

Our example uses set.

### Masking

A mask is another matrix that determines which destination entries may be modified.

For example, the following numerical mask could restrict writes to the diagonal:

\[
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
\]

The instruction fields determine whether to use:

- The mask register's presence pattern.
- Its numerical truth values.
- The complement of the mask.
- Replacement or preservation of unselected entries.

The controller represents no mask using field value zero. Other values represent the register number plus one.

### Complete destination processing

```python
def destination(
    D, P, old, po, value, pv,
    acc, mask, cmd, zero
):

    valued, comp, replace = cmd[8:11]

    # Candidate accumulation results.

    common = (
        gate(old+value, acc[1])
        + gate(old-R(old-value), acc[2])
        + gate(value+R(old-value), acc[3])
        + both(
            both(bit(old), bit(value)),
            acc[4]
        )
        + both(
            either(bit(old), bit(value)),
            acc[5]
        )
    )

    merged = merge(
        old, po, value, pv, common
    )

    result = (
        gate(value, acc[0])
        + gate(merged, 1.-acc[0])
    )

    pattern = pv + both(
        R(po-pv), 1.-acc[0]
    )

    # Read the optional mask.

    mp = read(P, mask, zero)
    mv = read(D, mask, zero)

    keep = (
        both(mp, 1.-valued)
        + both(bit(mv), valued)
        + eq(cmd[7], 0.)
    )

    # Optional complement.

    keep = R(keep-comp) + R(comp-keep)

    # Preserve or erase unselected entries.

    preserve = both(
        1.-keep, 1.-replace
    )

    result = (
        gate(result, keep)
        + gate(old, preserve)
    )

    pattern = (
        both(pattern, keep)
        + both(po, preserve)
    )

    return result, pattern
```

For our program:

```python
acc[0] = 1
keep = 1
```

Every destination entry is allowed to receive the newly calculated answer.

The result still hasn't been written.

The controller must first determine whether the current instruction is complete.

---

## 5.7 Write, validate and advance

This is the final stage of each processor step.

It is responsible for:

- Determining whether the current instruction needs another iteration.
- Updating the appropriate registers.
- Preserving temporary results.
- Checking numerical bounds.
- Advancing the instruction sequence.

### Determine whether to continue

The current instruction has `sweep=1`.

That means it must process all \(n\) inner indices.

The continuation signal is

\[
\operatorname{cont}
=
\operatorname{AND}
\left(
\text{sweep},
1-\operatorname{eq}(k,n-1)
\right)
\]

For our 2×2 problem:

| Signal | First iteration | Second iteration |
|---|---:|---:|
| \(k\) | 0 | 1 |
| `sweep` | 1 | 1 |
| `cont` | 1 | 0 |
| `write` | 0 | 1 |
| `store` | 1 | 0 |

A matrix-matrix instruction only writes its destination when its entire reduction is complete.

Until then, it stores the partial result in `S`.

### The complete commit function

```python
def commit(
    D, P, W, k, m, dst, sweep,
    result, pattern, partial, have,
    risk, bad
):

    mm = m[3]

    # Continue the current instruction?

    cont = both(
        sweep,
        1.-eq(k, float(D.shape[1]-1))
    )

    # Determine which register may be written.

    write = both(
        1.-m[0],
        1.-both(mm, cont)
    )

    targets = both(
        dst[:, None, None],
        write
    )

    # Update value and presence registers.

    D = (
        gate(D, 1.-targets)
        + gate(clip(result, 65536.), targets)
    )

    P = (
        both(P, 1.-targets)
        + both(pattern, targets)
    )

    # Keep the partial answer if needed.

    store = both(mm, cont)

    S = gate(partial, store)
    E = both(have, store)

    # Combine numerical error signals.

    risk = either(risk, bad)

    risk = either(
        risk,
        both(
            write,
            pos(
                R(result-65536.)
                + R(-result-65536.)
            )
        )
    )

    risk = either(
        risk,
        both(
            store,
            pos(
                R(S-65536.)
                + R(-S-65536.)
            )
        )
    )

    S = clip(S, 65536.)

    # Prepare the next instruction sequence.

    shifted = torch.cat([
        W[1:],
        torch.zeros_like(W[:1])
    ])

    # Select retained or advanced instructions.

    W = (
        gate(W, cont)
        + gate(shifted, 1.-cont)
    )

    # Increment or reset the inner index.

    k = gate(k+1., cont)

    return D, P, W, k, S, E, risk
```

There are two distinct numerical bounds in this implementation.

| Bound | Applies to |
|---|---|
| \([-1,1]\) | Inputs to the compiled QUILL functions |
| \([-65536,65536]\) | Numerical working registers and partial results |

The neural gates check for violations and propagate error signals.

These checks establish compliance with the implemented numerical ranges. They do not establish that an arbitrary algorithm is mathematically stable or has converged.

### How the instruction sequence advances

The particularly important operation is

```python
W = (
    gate(W, cont)
    + gate(shifted, 1.-cont)
)
```

If `cont=1`, the current instruction remains at the front.

If `cont=0`, the instructions shift forward one position.

This is how a sequence of stored instructions gets executed through the same recurrent computational structure.

---

# Part VI. The complete numerical walkthrough

We have now defined every component used by the processor.

Let's execute the example from beginning to end without interrupting the explanation to introduce any more components.

## 6.1 The complete outer algorithm

```python
def run(h, n):

    # Retrieve the stored program.

    h = enter(h)

    # Decode and validate instructions.

    W = decode(h)

    # Unpack registers.

    D, P = h[173:].reshape(
        2, 6, n, n
    )

    # Initialize working memory.

    axis = torch.arange(
        n, dtype=h.dtype
    )[None, :]

    S = torch.zeros_like(D[0])
    E = torch.zeros_like(S)

    k = h.new_zeros(())

    valid = bit(W[0, 0])

    # Execute processor steps.

    for _ in range(12*n):

        if not bool(torch.any(W[0, 0])):
            break

        D, P, W, k, S, E, risk = step(
            D, P, W, k, S, E, axis
        )

        valid = both(
            valid,
            1.-pos(risk.sum())
        )

    # Package the result.

    out = torch.stack([D, P]).flatten()

    # Restore original data if execution failed.

    out = (
        gate(out, valid)
        + gate(h[173:], 1.-valid)
    )

    return torch.cat([
        h[:16],
        valid[None],
        h[17:173],
        out
    ])
```

The maximum execution budget is \(12n\) processor steps.

Each of the twelve instructions can require up to \(n\) iterations.

The `if` statement checks whether the remaining program has finished. This is an actual external stopping condition in the compact implementation.

---

## 6.2 Initial state

The requested program is 13.

The address decoder retrieves:

```python
[53, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

The dictionary expands this into:

```python
[3, 2, 0, 1, 14, 15, 0, 0, 0, 0, 0, 0, 1]
```

The controller interprets that as:

```text
Read R0 and R1.

Perform a generalized matrix product.

Use heat to combine individual operand pairs.

Use wave to combine successive terms.

Write the final result to R2.
```

The initial temporary memory is

\[
S=
\begin{bmatrix}
0&0\\0&0
\end{bmatrix},
\qquad
E=
\begin{bmatrix}
0&0\\0&0
\end{bmatrix}
\]

and

\[
k=0
\]

---

## 6.3 First processor step

### Read operands

\[
R_0=A,\qquad R_1=B
\]

### Select coordinates

\[
A_{:,0}=
\begin{bmatrix}
0.460804\\
-0.849108
\end{bmatrix}
\]

\[
B_{0,:}=
\begin{bmatrix}
0.191189&0.091713
\end{bmatrix}
\]

### Compute the four heat functions

\[
T^{(0)}_{ij}
=
H(A_{i0},B_{0j})
\]

The actual neural results are

\[
T^{(0)}=
\begin{bmatrix}
0.88590646&0.88787243\\
0.60261816&0.62967133
\end{bmatrix}
\]

### Initialize the reduction

There is no existing partial result.

The merge circuit therefore produces

\[
S=T^{(0)}
\]

and

\[
E=
\begin{bmatrix}
1&1\\
1&1
\end{bmatrix}
\]

### Update working memory

Because another inner coordinate remains,

```text
cont  = 1
write = 0
store = 1
```

The state becomes:

```text
R0                     A
R1                     B
R2                     Empty

S                      First heat matrix
E                      All ones
k                      1

Current instruction    Unchanged
Valid                  1
```

---

## 6.4 Second processor step

### Read operands

The same registers are selected because the current instruction has been retained.

### Select coordinates

This time \(k=1\).

\[
A_{:,1}=
\begin{bmatrix}
-0.532346\\
-0.406389
\end{bmatrix}
\]

\[
B_{1,:}=
\begin{bmatrix}
-0.228880&-0.250586
\end{bmatrix}
\]

### Compute the four new heat functions

\[
T^{(1)}_{ij}
=
H(A_{i1},B_{1j})
\]

The actual neural results are

\[
T^{(1)}=
\begin{bmatrix}
0.85003568&0.84787358\\
0.90415157&0.90106314
\end{bmatrix}
\]

### Combine them with the existing partial answer

Now every entry in `E` is one.

Therefore the wave reduction is enabled.

\[
C_{ij}
=
G(S_{ij},T^{(1)}_{ij})
\]

Explicitly,

\[
C=
\begin{bmatrix}
G(.885906,.850036)&G(.887872,.847874)\\
G(.602618,.904152)&G(.629671,.901063)
\end{bmatrix}
\]

The neural network produces

\[
\boxed{
C=
\begin{bmatrix}
0.25909585&0.25955707\\
0.42155211&0.40408253
\end{bmatrix}
}
\]

### Update working memory

The matrix product is complete.

```text
cont  = 0
write = 1
store = 0
```

The controller writes the result to \(R_2\).

It clears the temporary memory, resets \(k\), and advances the instruction sequence.

```text
R0                     A
R1                     B
R2                     Completed answer

S                      All zeros
E                      All zeros
k                      0

Current instruction    Stop
Valid                  1
```

---

## 6.5 Return the answer

The outer loop encounters the stop instruction.

The status is valid, so the result is returned.

```python
output = run(h, n)

status = output[16]

registers = output[173:].reshape(
    2, 6, n, n
)

C = registers[0, 2]
```

The exact numerical output I obtained was:

```text
status = 1

C =
[[0.25909584983805, 0.25955707049068],
 [0.42155211134861, 0.40408253424784]]
```

I independently evaluated the original exponential and cosine expressions to check the answer.

The maximum absolute error was

\[
\boxed{2.34\times10^{-14}}
\]

The readable Python implementation and the saved model returned identical outputs for this example.

For the corresponding full 16×16 calculation, the maximum absolute error was \(2.74\times10^{-13}\).

---

# Part VII. Complete computational accounting

We now understand the algorithm. We can account for what it actually costs.

## 7.1 Counting convention

I instrumented the individual PyTorch operations that actually executed.

The accounting convention is:

- One floating-point multiplication counts as one FLOP.
- One addition or subtraction counts as one FLOP.
- A dot product of length \(d\) costs \(d\) multiplications and \(d-1\) additions.
- Negation, ReLU and tanh are reported separately.
- Data movement, memory allocation, indexing and reshaping are excluded from the FLOP count.

These are logical arithmetic operations. Physical hardware instructions and execution time depend on kernel implementations, vectorization and fusion.

## 7.2 The cost of evaluating QUILL once

Let's start with one numerical input pair.

### Projection

25 projection directions, each receiving two input numbers.

\[
25\times2=50
\]

multiplications.

\[
25\times1=25
\]

additions.

### Hidden shifts

\[
25\times32=800
\]

additions.

### Hidden nonlinearities

\[
800
\]

tanh evaluations.

### Output readout

Sixteen output functions, each receiving 800 hidden activations.

\[
800\times16=12,800
\]

multiplications.

\[
799\times16=12,784
\]

additions.

Finally, add sixteen output biases.

### Total cost per input pair

| Component | Multiplications | Additions |
|---|---:|---:|
| Directional projection | 50 | 25 |
| Hidden shifts | 0 | 800 |
| Output readout | 12,800 | 12,784 |
| Output biases | 0 | 16 |
| **Total** | **12,850** | **13,625** |

Therefore,

\[
\boxed{26,475\text{ arithmetic FLOPs}}
\]

plus

\[
\boxed{800\text{ tanh evaluations}}
\]

This is the cost of evaluating the shared function bank on one pair, before selection and domain-checking overhead.

---

## 7.3 How often does the processor actually evaluate QUILL?

Each processor step contains three possible bank evaluations.

These correspond to specific lines of our code.

| Evaluation | Location | Purpose |
|---|---|---|
| 1 | `terms → binary → quill` | Main mathematical term |
| 2 | `terms → quill` | Additional LU correction |
| 3 | `combine → binary → quill` | Fold function |

The default forward implementation evaluates all three.

Let's account for both steps of our example.

| Evaluation | Step 1 | Step 2 |
|---|---|---|
| Heat terms | 4 useful pairs | 4 useful pairs |
| LU correction | 4 discarded pairs | 4 discarded pairs |
| Wave reduction | 4 discarded pairs | 4 useful pairs |
| **Total evaluated** | **12** | **12** |
| **Total useful** | **4** | **8** |

Across the whole computation, the bank evaluates 24 pairs.

Only 12 mathematically contribute to the answer.

The default function-bank arithmetic cost is therefore

\[
24\times26,475
=
\boxed{635,400\text{ FLOPs}}
\]

plus

\[
24\times800
=
\boxed{19,200\text{ tanh evaluations}}
\]

There's another layer of redundancy inside each of these evaluations. The function bank calculates all sixteen mathematical outputs even though the instruction selects only one.

---

## 7.4 Every arithmetic operation in the Python implementation

The following table uses the exact function names from this explanation.

The counts cover the complete 2×2 heat-wave program, including both processor steps.

I've separated `bank()` from the functions that call it so its cost is counted exactly once.

| Code block | Multiplications | Additions | Subtractions | Total FLOPs |
|---|---:|---:|---:|---:|
| `enter` | 15,967 | 15,619 | 3,719 | 35,305 |
| `decode` | 23,389 | 15,767 | 29,186 | 68,342 |
| Initialize validity | 1 | 1 | 5 | 7 |
| `step` — control, reads and coordinates | 96 | 1,060 | 1,098 | 2,254 |
| `terms` — excluding bank | 288 | 1,854 | 1,406 | 3,548 |
| `combine` — excluding bank | 192 | 1,128 | 996 | 2,316 |
| `destination` | 122 | 760 | 670 | 1,552 |
| `commit` | 48 | 2,066 | 1,126 | 3,240 |
| Update validity | 2 | 8 | 14 | 24 |
| `bank` — all calls | 308,400 | 327,000 | 0 | 635,400 |
| Assemble output | 2 | 240 | 99 | 341 |
| **Total** | **348,507** | **365,503** | **38,319** | **752,329** |

The additional operations are:

| Code block | Negations | ReLUs | Tanh |
|---|---:|---:|---:|
| `enter` | 1,128 | 3,662 | 0 |
| `decode` | 4,368 | 25,406 | 0 |
| Initialize validity | 1 | 6 | 0 |
| `step` | 564 | 1,352 | 0 |
| `terms` | 550 | 1,540 | 0 |
| `combine` | 344 | 1,056 | 0 |
| `destination` | 248 | 790 | 0 |
| `commit` | 722 | 1,758 | 0 |
| Update validity | 0 | 10 | 0 |
| `bank` | 0 | 0 | 19,200 |
| Assemble output | 96 | 192 | 0 |
| **Total** | **8,021** | **35,772** | **19,200** |

The function bank accounts for approximately **84.5% of the arithmetic** in this small example.

The saved TorchScript model performs slightly less arithmetic because its execution graph eliminates or rewrites some repeated operations.

---

## 7.5 The optimized routed implementation

There are two ways to execute the compact processor.

The standard forward path evaluates every mathematical candidate and gates the outputs afterward.

The routed path first identifies which numerical positions actually require a QUILL evaluation.

Its central modification to `quill()` is:

```python
idx = torch.nonzero(
    use.reshape(-1)
).flatten()

if idx.numel() == 0:
    return torch.zeros_like(x), bad

active_pairs = xy.index_select(0, idx)

Y = bank(active_pairs)

values = gate(Y, heads, 8.).sum(-1)

result = torch.zeros_like(x).flatten()

result = result.index_copy(
    0, idx, values
)

return result.reshape_as(x), bad
```

There are four additional concepts here.

**`nonzero`** finds the enabled positions.

**`index_select`** gathers their operand pairs into a smaller batch.

**`bank`** evaluates the same learned or compiled numerical coefficients.

**`index_copy`** scatters those answers back to their original positions.

This skips the unnecessary LU evaluations and the first empty fold in our example.

The routed implementation also checks for unchanged register values during eligible repeated local operations so that it can terminate those repetitions early.

These optimizations introduce explicit indexing and data-dependent control flow.

### Measured comparison

| Implementation | Arithmetic FLOPs | Tanh evaluations |
|---|---:|---:|
| Readable Python implementation above | 752,329 | 19,200 |
| Saved compact forward | 743,557 | 19,200 |
| Saved compact routed forward | 425,267 | 9,600 |

All three returned identical results for the running example.

---

## 7.6 How the computation scales

We can now derive the scaling directly from the algorithm.

For an \(n\times n\) generalized matrix product:

- There are \(n^2\) output entries.
- Each entry processes \(n\) successive pairs.
- Each processor step evaluates up to three function-bank calls per position.

The default function-bank cost is therefore

\[
3n^3\times26,475
\]

or

\[
\boxed{
79,425n^3\text{ arithmetic FLOPs}
}
\]

plus

\[
\boxed{
2,400n^3\text{ tanh evaluations}
}
\]

For our particular heat-wave program with fully present inputs, the routed version requires \(n\) heat evaluations and \(n-1\) wave evaluations per output entry.

Its function-bank cost is

\[
\boxed{
(2n-1)n^2\times26,475
}
\]

plus

\[
800(2n-1)n^2
\]

tanh evaluations.

I measured the following for both matrix sizes.

| Measurement | 2×2 | 16×16 |
|---|---:|---:|
| Stored model size | 190 KB | 190 KB |
| Input activation length | 221 | 3,245 |
| Processor steps | 2 | 16 |
| Positions per step | 4 | 256 |
| Default bank pair evaluations | 24 | 12,288 |
| Required bank pair evaluations | 12 | 7,936 |
| Saved forward FLOPs | 743,557 | 329,960,235 |
| Routed forward FLOPs | 425,267 | 214,682,779 |
| Default tanh evaluations | 19,200 | 9,830,400 |
| Routed tanh evaluations | 9,600 | 6,348,800 |

The stored mathematical knowledge remains constant.

The computational cost grows with the number of mathematical evaluations requested by the program.

---

# 8. The complete architecture, summarized

We can now return to the initial diagram with a precise understanding of every component.

| Component | What it contains | Where it exists |
|---|---|---|
| Program addresses | 41 signed 16-dimensional keys | Permanent weights |
| Program definitions | Twelve instruction identifiers per program | Permanent weights |
| Instruction dictionary | 94 rows of thirteen fields | Permanent weights |
| Mathematical primitives | Sixteen compiled two-variable functions | QUILL weights |
| Elementary primitives | Addition, comparisons, Boolean operations | Fixed affine/ReLU circuits |
| Input matrices | Numerical problem data | Activations |
| Register memory | Six value matrices and six presence matrices | Activations |
| Current program | Retrieved instruction sequence | Activations |
| Intermediate computation | Partial results and presence | Activations |
| Execution position | Current inner index and remaining commands | Activations |
| Register selection | One-hot selectors and numerical gates | Neural circuitry |
| Function selection | One-hot selectors and numerical gates | Neural circuitry |
| Conditional writes | Neural gates | Neural circuitry |
| Matrix organization | Broadcasting, reshaping, reduction wiring | Tensor execution code |
| Repetition | Recurrent invocation of the processor | Execution loop |
| Termination | Empty instruction check | External control flow |
| Optional routing | Gather and scatter active mathematical evaluations | External indexing |

## What we have actually achieved

The processor separates three independently programmable things.

**First, the mathematical functions.**

QUILL lets us construct neural weights representing complicated low-dimensional mathematics.

**Second, the algorithms.**

Program memory determines how those mathematical functions are connected, sequenced and applied to numerical data.

**Third, the problem instance.**

Working memory supplies the actual matrices, graphs, initial conditions and intermediate results.

The same permanent processor can therefore execute different programs on different problem sizes while reusing its mathematical knowledge.

The current implementation establishes that this architecture works numerically across a fairly broad collection of algorithms. It also exposes considerable opportunities for reducing redundant mathematical evaluations, simplifying the controller and improving execution efficiency.

The central architectural idea is that **the mathematical knowledge is stored once, the program specifies how to compose it, and the activations carry the evolving computation.**