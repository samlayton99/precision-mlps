# Does fitting a sine favor steeper slopes?

The “target-sine contribution” of **+0.12769** tells us how fast the
loss from a wrong sine amplitude would fall if we made every neuron
slightly steeper. At this checkpoint, steepening also made the rest of
the prediction worse. These two effects nearly canceled.

**Three quantities at the same checkpoint. Ordinary Adam, seed 0, after
100 updates. RMS means root mean square.**

| Quantity                 |    Value | What it measures                           |
|:-------------------------|---------:|:-------------------------------------------|
| RMS slope                |  0.10437 | Steepness across 559 neurons               |
| RMS error along the sine |  0.84846 | Amplitude error across 8,193 inputs        |
| Target-sine contribution | +0.12769 | Local drop in sine loss per unit steepening |

The first row is `s = sqrt(mean_over_neurons(gamma^2))`, where
`gamma` is the slope multiplying the input offset inside each tanh.

## What is the remaining residual?

The target is a single wave, `y = sqrt(2) * sin(2*pi*x)`. Imagine drawing
the network prediction `q` and asking how much of that exact wave is
already present. Fit one number, the amplitude `b`, so that `b*y` is as
close to `q` as possible. Each mean below gives equal weight to the
8,193 training inputs, equally spaced from -1 to 1 including both ends.

```text
b      = mean(q*y) / mean(y^2)
r_sine = (b - 1)*y                error in the target amplitude
r_rest = q - b*y                  shape left after fitting the sine
r      = q - y = r_sine + r_rest  full prediction error
```

For seed 0, `b = 0.15149`. The prediction contains about 15% of the
target amplitude in the correct phase. Its remaining shape has RMS
**0.35865**. Because `mean(y*r_rest) = 0`, the squared errors add.
Here `0.84846^2 + 0.35865^2 = 0.92115^2` to rounding. For example,
if a network predicted `0.9*y + 0.02*cos(2*pi*x)`, its sine residual
would be `-0.1*y` and its remaining residual would be the cosine term.
Even an error at the same frequency can belong to the remaining shape.

## What does the plus sign mean?

Freeze the readout and centers. Multiply every slope by `1 + t`, so
`t = 0.01` would make every neuron 1% steeper in magnitude. Let `v(x)`
be the derivative of the prediction with respect to `t` at zero. For
the training loss `L = mean(r^2)/2` (half the mean squared error),
define the outward signal as the predicted **decrease** in loss per
unit of fractional steepening. The
sine and remaining half-MSEs use `r_sine` and `r_rest` in place of
`r`. Each has its own outward signal.

```text
F_sine  = -mean(r_sine*v)          = -d(sine half-MSE)/dt
F_rest  = -mean(r_rest*v)
F_total = F_sine + F_rest = -mean(r*v)
```

As the slopes change, the fitted amplitude changes at rate
`db/dt = mean(y*v)/mean(y^2)`. At this checkpoint that rate is
**+0.15050**, so steepening moves the amplitude toward its target of 1.
The sine signal can now be worked out by hand.

```text
F_sine = (1 - b) * mean(y^2) * db/dt
       = (1 - 0.15149) * 0.99988 * 0.15050 = +0.12769  (rounded)
```

A small positive `t` therefore changes the sine half-MSE by
approximately `-0.12769*t`.

## Does the whole loss favor steeper slopes?

For ordinary Adam, seed 0, the remaining shape contributes **-0.12832**.
Its RMS error is less than half the sine RMS error, yet it costs slightly
more to distort that shape than we gain by correcting the sine amplitude.
We checked this by increasing every slope by 0.01%
at the frozen checkpoint and evaluating the network again. The sine
half-MSE fell by **0.000012769**, the remaining half-MSE rose by
**0.000012832**, and total half-MSE rose by **0.000000064** (rounded).

**Four checkpoints after 100 updates. Positive signals mean uniform
steepening locally reduces that part of the loss. The last column uses
Adam's recorded next update to compute the change in physical RMS slope.**

| Adam     | Seed |     Sine |     Rest |    Total | RMS slope change |
|:---------|-----:|---------:|---------:|---------:|-----------------:|
| Ordinary |    0 | +0.12769 | -0.12832 | -0.00063 |       -0.0000271 |
| Ordinary |    1 | +0.12573 | -0.12667 | -0.00094 |       -0.0000178 |
| Scaled   |    0 | +0.09028 | -0.06464 | +0.02563 |       +0.0111018 |
| Scaled   |    1 | +0.01718 | +0.01461 | +0.03179 |       +0.0165146 |

Both Adam variants started from identical physical networks within each
seed and used a base learning rate of 0.001. Scaled Adam trains the
bandwidth `h*gamma` with `h = 1/256` and rescales the readout
coordinates. By update 100, the variants have reached different states.

There is a direct link to ordinary gradient descent (GD). Let `g_j` be
the loss gradient for slope `gamma_j` and `eta` the learning rate. Then
`F_total = -sum_j (gamma_j * g_j)`. Expanding the GD update
`gamma_j - eta*g_j` gives the exact change in squared RMS slope.

```text
s_next^2 - s^2 = (2*eta*F_total + eta^2*sum_j(g_j^2)) / 559
```

This makes `F_total` the first-order incentive for RMS slope growth
under GD. Adam uses stored moments and a separate multiplier for each
coordinate. Its measured RMS changes appear in the last column.

## What does this say about scale acquisition?

Even this low-frequency target supplies a gradient signal for steeper
slopes. Whether it survives depends on how steepening changes everything
else the network predicts. For this fixed-center tanh network the change
in prediction is a sum over neurons.

```text
z_j(x) = gamma_j * (x - center_j)
v(x)   = sum_j readout_j * z_j(x) * (1 - tanh(z_j(x))^2)
```

The readout shapes today's error through the prediction. It also weights
how much each steepening neuron can change that prediction. A large RMS
error can have little effect on the slopes if that error has little
overlap with `v`. Suppression of high-frequency gradients alone leaves
the sign of this overlap open.

After 320,000 updates the physical RMS slopes were **0.267 and 0.405**
for ordinary Adam and **30.685 and 36.531** for scaled Adam, in seed
order. The checkpoint split shows one way the outward incentive can
cancel. Explaining how much that cancellation contributed to the
eventual gap requires evidence along the trajectories.

**Source and check.** All numbers use training data and saved parameters
from the [fixed-center sine study][study]. The [run archive][runs] supplies
the slopes, readouts, training residuals, slope gradients and next Adam
increments. At the four tabulated states, the total signal agrees with
the archived slope-gradient calculation to within `4e-16`. Symmetric
fractional slope changes of `+/-1e-5` reproduce the three loss
sensitivities to within `1e-11`. [Checkpoint diagnostics][diagnostics]

[study]: scale_learning_consolidation.md
[runs]: stall_analysis/
[diagnostics]: ../../../experiments/expD06_fixed_center_scales/diagnostics.py
