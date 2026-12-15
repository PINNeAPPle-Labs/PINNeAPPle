from pinneapple_veriphysics.stage_gates import PROGRAM_VOCABULARY, coverage, ungated

print(len(coverage()), "stages, ungated:", ungated())
for row in coverage():
    print(f"  {row['stage']:<13} {row['gate']}")
print("ERROR ->", PROGRAM_VOCABULARY["ERROR"])
print("NOT RUN ->", PROGRAM_VOCABULARY["NOT RUN"])
