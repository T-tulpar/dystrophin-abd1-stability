import pyrosetta
pyrosetta.init(extra_options="-mute all")
import pyrosetta.rosetta.protocols.ddg as ddgmod

C = ddgmod.CartesianddG
print("is class:", isinstance(C, type), "| type:", type(C))
print("doc:", (C.__doc__ or "")[:400])
try:
    m = C()
    print("constructed OK")
    print("mro:", [c.__name__ for c in type(m).__mro__][:6])
    print("has:", {k: hasattr(m, k) for k in
          ("cartesian", "num_iterations", "residues_to_mutate",
           "score_function", "set_minimization_score_function", "apply", "ddG")})
except Exception as e:
    print("CONSTRUCTION FAILED:", e)

# the overload documentation we never saw in full
print("\n--- residues_to_mutate overloads ---")
print((ddgmod.ddGMover().residues_to_mutate.__doc__ or "")[:1500])
