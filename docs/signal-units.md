# Signal Unit Conventions

> Scope: [`SignalProfile`](../src/modulators.rs) and `NeuroModulators::from_signals`.
> Tracked by [neuromod #75](https://github.com/Limen-Neural/neuromod/issues/75).

`neuromod` is a pure neuron-dynamics library. It has no opinion about what a
caller's signals measure, and it cannot validate them. This page states the one
contract it *does* enforce, and how a downstream crate is expected to declare its
own units.

## The contract

| Side | Rule |
|------|------|
| **Outputs** | Every `NeuroModulators` field (`dopamine`, `serotonin`, `acetylcholine`, `norepinephrine`) is a **dimensionless level**, with `0.0..=1.0` as the intended range. `from_signals` and `decay()` keep levels inside it for finite inputs. See [Range caveats](#range-caveats) for the two ways a level leaves it. |
| **Inputs** | The four channels passed to `from_signals` (thermal, power, throughput, timing) are **bare `f32`s with no unit**. |
| **Profiles** | Each `SignalProfile` field is expressed in the **same unit as the channel it pairs with**, so every ratio inside `from_signals` cancels to a dimensionless number. |

Consequence: units are declared exactly once per consumer, in the profile. There
is no conversion layer, no unit tag on the wire, and no runtime check. Feeding a
threshold in °C against a signal in °F is a caller bug this crate cannot detect.

## Channels

| Channel | Profile field(s) | Field unit | Drives |
|---------|------------------|-----------|--------|
| thermal | `thermal_threshold` | thermal units | norepinephrine (max with power) |
| power | `power_baseline`, `power_scale` | power units | norepinephrine (max with thermal) |
| throughput | `throughput_scale`, `stability_target` | throughput units | dopamine, serotonin |
| timing | `timing_scale` | timing units | acetylcholine |

## Mapping

```text
dopamine       = clamp(throughput / throughput_scale)
acetylcholine  = clamp(timing / timing_scale)
serotonin      = clamp(1 - 2 * |throughput - stability_target|)
norepinephrine = max(thermal_stress, power_stress)
  thermal_stress = clamp((thermal - thermal_threshold) / thermal_threshold)  [0 at or below threshold]
  power_stress   = clamp((power - power_baseline) / power_scale)
```

`clamp(x)` is `x.clamp(0.0, 1.0)`. Negative signals read as `0.0`; over-range
signals saturate instead of wrapping. A divisor within `f32::EPSILON` of zero —
or a `NaN` profile field, which fails the same `abs() > f32::EPSILON` guard —
yields `0.0` for that term rather than an infinity or `NaN`.

Reference points worth remembering:

- `throughput_scale` is the throughput that maps to dopamine `1.0`.
- `timing_scale` is the timing value that maps to acetylcholine `1.0`.
- Thermal stress starts at `thermal_threshold` and saturates at `2 x thermal_threshold`.
- Power stress starts at `power_baseline` and saturates at `power_baseline + power_scale`.

## Range caveats

`0.0..=1.0` is the intended range, not an invariant the type enforces. Two
documented ways out of it:

- **Negative amounts.** `add_reward`, `add_serotonin`, `boost_focus`, and
  `add_norepinephrine` cap the upper bound with `.min(1.0)` and do **not** clamp
  the lower one, so `add_reward(-0.5)` on a level of `0.0` yields `-0.5`. Keeping
  those amounts non-negative is the caller's job. (`decay()` does clamp low, so a
  negative level recovers to `0.0` on the next decay.)
- **`NaN` signals.** `f32::clamp` returns `NaN` for a `NaN` input, so
  `from_signals` propagates a `NaN` throughput into `dopamine` and `serotonin`,
  and a `NaN` timing into `acetylcholine`. `norepinephrine` never propagates
  `NaN` — but it does not always read `0.0`. `f32::max` discards a `NaN` operand,
  so the *surviving* stress term wins: `from_signals(&default, NaN, 5.0, 0.0,
  0.0)` gives `norepinephrine` `1.0`. It reads `0.0` only when neither term
  contributes.

`NaN` in a **profile** field is not one behavior but four, depending on where the
field is used:

| Field | Effect of `NaN` |
|-------|-----------------|
| `throughput_scale`, `power_scale`, `timing_scale` | divisors — fail the `abs() > f32::EPSILON` guard, so that term is `0.0` |
| `thermal_threshold` | the `>` comparison is false, so thermal stress is `0.0` |
| `power_baseline` | `power_stress` becomes `NaN`, which `f32::max` then discards |
| `stability_target` | the only one that reaches an output — `serotonin` becomes `NaN` |

Validate signals *and* profiles upstream if either can be `NaN`.

Both are preserved behavior, documented rather than changed — tightening either
would move existing callers' trajectories.

## Serotonin stability half-width

Serotonin measures the deviation from `stability_target` in the supplied
throughput units. It peaks at `1.0` at the target and falls linearly to `0.0`
at a deviation of `0.5` in either direction. Converting the signal, target, and
dopamine scale to another unit preserves the dopamine ratio while leaving the
numeric serotonin half-width at `0.5`.

| Throughput | Target and scale | Dopamine (approx.) | Serotonin (approx.) |
|---|---|---|---|
| `0.9 kitems/s` | `1.0 kitems/s` | `0.9` | `0.8` |
| `900 items/s` | `1000 items/s` | `0.9` | `0.0` |
| `0.9` (unitless) | `1.0` (unitless) | `0.9` | `0.8` |

The last row divides the signal, target, and scale by `1000 items/s`.

### Normalizing throughput at the call site

Choose a finite, positive reference equal to twice the desired half-width in
raw throughput units. Divide the signal, `stability_target`, and
`throughput_scale` by that same reference before calling `from_signals`.
Use the quotient directly, since clipping the signal first can hide deviations
above the target. Leave thermal, power, and timing in their respective units.

Choose a reference that keeps the quotients finite and representable as
`f32`. Preserving dopamine also requires the magnitude of both the original
and normalized `throughput_scale` to exceed `f32::EPSILON`. Changing a
previously raw caller to use this conversion can intentionally change its
serotonin levels.

[spike-viz's fixture recorder](https://github.com/rmems/spike-viz/blob/f25fbb57001bdb8abe6738c69f4260ad9d4de6c7/scripts/trace-fixtures/src/bin/neuromod.rs#L34-L52)
already constructs throughput as the dimensionless fraction `tick / 16.0`.
It uses `SignalProfile::default()`, so the scale and target are both `1.0`
in the same units, and records the returned serotonin directly. That path
already expresses the half-width in normalized units.

### Deprecated hardware profile

In the deprecated `SignalProfile::hardware_calibrated()`,
`throughput_scale` is `0.0105` while `stability_target` is `1.05`, two orders of
magnitude apart, so the two throughput-derived channels are never informative at
the same time.

| throughput | dopamine | serotonin |
|-----------|----------|-----------|
| `0.005` | `0.48` | `0.0` |
| `0.0105` | `1.0` | `0.0` |
| `0.55` | `1.0` | `0.0` |
| `1.0` | `1.0` | `0.9` |
| `1.05` | `1.0` | `1.0` |
| `1.55` | `1.0` | `0.0` |

Dopamine saturates at any throughput at or above `0.0105`; serotonin is non-zero
only within `0.5` of `1.05`. Across the range where dopamine still varies,
serotonin is pinned at `0.0`; across the range where serotonin varies, dopamine
is already pinned at `1.0`.

## Choosing a profile

### Pre-normalized signals — `SignalProfile::default()`

For callers that already map their signals into `0.0..=1.0`. "Neutral" means the
scales are `1.0`, not that each channel is copied to an output — only `dopamine`
(throughput) and `acetylcholine` (timing) pass through. The other two are still
derived:

- `norepinephrine` is `max(thermal_stress, power_stress)`. Power passes through,
  but thermal is measured against `thermal_threshold` (`0.5`), so a thermal
  signal of `0.5` reads as `0.0` and `1.0` saturates.
- `serotonin` is `clamp(1 - 2 * |throughput - 1.0|)` — distance from the
  `stability_target` of `1.0`, so a throughput of `0.5` gives `0.0`, not `0.5`.

Use this starting point when both the stability target and dopamine scale
are `1.0` in the normalized throughput units.

```rust
use neuromod::{NeuroModulators, SignalProfile};

let mods = NeuroModulators::from_signals(&SignalProfile::default(), 0.75, 0.4, 1.0, 0.6);
// dopamine 1.0, serotonin 1.0, acetylcholine 0.6, norepinephrine 0.5
```

### Physical units — construct the struct

All fields are public. Declare your own reference values:

```rust
use neuromod::SignalProfile;

// thermal °C, power W, throughput items/s, timing samples
let profile = SignalProfile {
    throughput_scale: 500.0,
    thermal_threshold: 80.0,
    power_baseline: 120.0,
    power_scale: 40.0,
    timing_scale: 1024.0,
    stability_target: 400.0,
};
```

Note that `stability_target: 400.0` with a raw-unit throughput channel puts
serotonin at `0.0` unless throughput sits within `0.5 items/s` of the target —
another reason to normalize upstream when serotonin matters.

## Status of `hardware_calibrated()`

`SignalProfile::hardware_calibrated()` is **deprecated since 0.6.0** and still
returns the values it always has. Nothing is removed and nothing is renamed; the
constructor stays compiling so downstream crates migrate on their own schedule.

Calibration constants describe a *deployment*, not neuron dynamics, so per
[docs/neuromod-boundary-matrix.md](neuromod-boundary-matrix.md) they belong to
the consuming crate. To migrate, copy the literal into your own code:

```rust
use neuromod::SignalProfile;

let profile = SignalProfile {
    throughput_scale: 0.0105,
    thermal_threshold: 83.0,
    power_baseline: 400.0,
    power_scale: 50.0,
    timing_scale: 2640.0,
    stability_target: 1.05,
};
```

A unit test asserts this literal stays equal to what the deprecated constructor
returns, so the two cannot drift while it remains in the crate. Removal, if it
happens, is a separate breaking change and gets its own issue, CHANGELOG entry,
and minor version bump.
