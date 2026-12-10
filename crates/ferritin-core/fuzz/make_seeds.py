"""Write trimmed seed inputs for the parse_cif and parse_pdb fuzz targets.

Usage: python3 make_seeds.py <dir with .cif/.pdb files> corpus/parse_cif corpus/parse_pdb
Keeps small CIF sections plus 45 atom_site rows, and the first 30 atoms of up
to two PDB models, so each seed is a few KB to ~30 KB.
"""
import sys, os, glob, re
src, out_cif, out_pdb = sys.argv[1:4]
os.makedirs(out_cif, exist_ok=True); os.makedirs(out_pdb, exist_ok=True)
for path in sorted(glob.glob(os.path.join(src, "*.cif"))):
    text = open(path).read()
    sections = re.split(r"\n#[ \t]*\n", text)
    keep = [sections[0]]
    for sec in sections[1:]:
        if "_atom_site." in sec:
            lines = sec.split("\n")
            head = [l for l in lines if l.startswith(("loop_", "_atom_site."))]
            rows = [l for l in lines if l.startswith(("ATOM", "HETATM"))]
            keep.append("\n".join(head + rows[:40] + rows[-5:]))
        elif len(sec) < 1500:
            keep.append(sec)
    name = os.path.basename(path)[:-4]
    open(os.path.join(out_cif, name), "w").write("\n#\n".join(keep) + "\n#\n")
for path in sorted(glob.glob(os.path.join(src, "*.pdb"))):
    lines = open(path).read().splitlines()
    out, atoms, models = [], 0, 0
    for l in lines:
        if l.startswith(("CRYST1", "END")):
            out.append(l)
        elif l.startswith("MODEL"):
            models += 1; atoms = 0
            if models <= 2: out.append(l)
        elif l.startswith(("ATOM", "HETATM", "TER")) and atoms < 30 and models <= 2:
            out.append(l); atoms += 1
        elif l.startswith("ENDMDL") and models <= 2:
            out.append(l)
    hets = [l for l in lines if l.startswith("HETATM")][:10]
    conect = [l for l in lines if l.startswith("CONECT")][:10]
    name = os.path.basename(path)[:-4]
    open(os.path.join(out_pdb, name), "w").write("\n".join(out + hets + conect) + "\n")
