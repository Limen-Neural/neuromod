# neuromod 0.7.0 checkpoint fixture

`./neuromod_0_7_checkpoint.json` was generated with the published crates.io
release `neuromod = "=0.7.0"`; it is not a v0.8.0 checkpoint with fields removed.

Generation commands from the repository root:

```bash
cd tests/reference/neuromod_0_7_checkpoint
cargo run --locked
```

The generator has no command-line inputs. It deterministically writes both JSON files beside its directory.

The generator constructs `SpikingNetwork::with_dimensions(3, 2, 4)`, assigns
`[0.25; 4]` LIF weights, runs two deterministic saturated-input steps, and
serializes the full network as pretty JSON. The starting fixture therefore
contains both LIF and Izhikevich neuron banks and predates the 0.8.0 `pinned`,
refractory, `stimulus_mode`, `inhibition_strength`, and `renormalize_weights`
fields.

The replay oracle is also generated entirely by published 0.7.0: it reloads the
starting fixture, runs four steps with stimuli `[0.75, 0.0, 0.5, 0.0]` and
caller-owned `StdRng::seed_from_u64(0xC0FF_EE07)`, then serializes the complete
network state. The integration test compares that oracle with the 0.8.0 replay
across both neuron banks and reports the first semantic f32/bitwise divergence
rather than deriving the expectation from 0.8.0.

SHA-256:

```text
neuromod_0_7_checkpoint.json       1ac337fad58bc251dcc2687387dbb247c87e2ebbbf17a3175f4477b82bcfa7fd
neuromod_0_7_replay_oracle.json    683afdafa00a61805d4660104eec3b1a2c6d3c322579662b671e18a8571bf6a0
```

Positional binary checkpoint caveat: old `bincode`/`postcard` payloads cannot be
rescued by serde field defaults because added fields are positional trailing
data. Use the matching old crate to decode them, then re-encode through a
supported format before loading them in 0.8.0.
