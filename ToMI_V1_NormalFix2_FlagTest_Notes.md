# ToMI Version 1 normal decoder — flag test

This is an experimental alternate importer based on the uploaded `TelltaleGames_D3DMesh_ToMI_V1_NormalFix.ms`.

## What changed

Only the per-vertex flag handling inside `V1DecodeNormalStream` changed.

The previous decoder always consumed phi/theta delta bits after reading the per-vertex flag. The TelltaleToolKit position decoder uses the analogous flag differently:

- flag 0: read and apply the encoded delta values
- flag 1: no delta values follow; retain the previous value

This candidate tests that same convention for spherical normal angles. When the normal flag is 1, it now emits the previous normal without consuming angular delta bits. When the flag is 0, it reads and applies both angular deltas.

The existing run-bound interpolation and radians-to-degrees conversion are preserved.

## Important caveat

This is a hypothesis, not a confirmed specification. The reference normal decoder currently available in TelltaleToolKit reads angular deltas unconditionally, unlike its position decoder. The code comments in that implementation also acknowledge uncertainty around parts of the codec. This candidate is therefore intended as a controlled A/B test, not a claim that the format has been fully solved.

## Test

1. Download `TelltaleGames_D3DMesh_ToMI_V1_NormalFix2_FlagTest.ms`.
2. Import the same Guybrush mesh.
3. Compare the shading against the previous `NormalFix.ms` and the generated-normal diagnostic.
4. If this version fails to decode the expected number of normals, note the exact importer message. If it imports, check whether the dark streaks disappear and whether the surface shading looks coherent.

Elaine should remain unchanged because her normal buffer is raw XYZ rather than compressed type-2 data.

No geometry, face-index, UV, or skinning logic was intentionally changed.
