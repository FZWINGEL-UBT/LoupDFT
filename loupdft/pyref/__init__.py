"""NumPy reference implementation (the per-operator oracle of the gates).

Written for clarity, not speed: explicit loops over small systems, explicit dense plane-wave matrices,
NumPy FFTs. It shares no code with the engine. Units: Hartree atomic units.
"""
