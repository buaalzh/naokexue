# Native clock convention

Verified deployed Auryn System.cpp lines597-613: a floating run duration is
converted to AurynTime by truncation, not rounding. AurynFloat is float32;
auryn_timestep is a double. The feedback window therefore must use the same
cast as System::run, not a nominal wall-duration or rounded tick count.

At durex8, prediction float32 is7.199999809... and teaching.8000001907...;
their integer tick counts are71999 and8000 at dt.0001. A training example
advances79999 ticks. Thus the completed continuous-grid experiment's true grid
start is16069.8s, not nominal16070s. The previously used nine interior monitor
samples remain inside the same input's final four seconds (true offsets4.6
through7.8s). No input assignment, predicted label, CE or weight snapshot is
affected. Analysis source now computes actual start explicitly and retains
those same nine samples. The old archived wording is superseded by this note.
This is an analysis-timestamp clarification, not an experimental rerun.
