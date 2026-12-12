# neuromod 0.7.0 checkpoint fixture

`../neuromod_0_7_checkpoint.json` was generated with the published crates.io
release `neuromod = "=0.7.0"`; it is not a v0.8.0 checkpoint with fields removed.

Generation command from the repository root:

```bash
cd tests/reference/neuromod_0_7_checkpoint
cargo run --locked -- ../neuromod_0_7_checkpoint.json
```

The generator constructs `SpikingNetwork::with_dimensions(3, 2, 4)`, assigns
`[0.25; 4]` LIF weights, runs two deterministic saturated-input steps, and
serializes the full network as pretty JSON. The fixture therefore contains both
LIF and Izhikevich neuron banks and predates the 0.8.0 `pinned`, refractory,
`stimulus_mode`, `inhibition_strength`, and `renormalize_weights` fields.

SHA-256:

```text
1ac337fad58bc251dcc2687387dbb247c87e2ebbbf17a3175f4477b82bcfa7fd
```

Positional binary checkpoint caveat: old `bincode`/`postcard` payloads cannot be
rescued by serde field defaults because added fields are positional trailing
data. Use the matching old crate to decode them, then re-encode through a
supported format before loading them in 0.8.0.
