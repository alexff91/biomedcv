# biomedcv (Rust)

Computer vision for biomedical images. Where a result can be wrong, the library says how sure it is. The only dependency is `rayon`.

```rust
use biomedcv::{motion, approach};

let found = motion::track(&first, &second, height, width, motion::Options::default())?;
let area = approach::Area { top: 40.0, left: 60.0, height: 80.0, width: 120.0 };
let growth = approach::growth(&found, area, 0.6)?;
if let Some((earliest, likely, latest)) = growth.frames_to_contact(1.0) {
    println!("contact in {likely:.0} frames ({earliest:.0} to {latest:.0})");
}
```

Images are 8-bit grey, stored row by row.

Tests: `cargo test --release`

Research code, not a medical device and not a safety system.
