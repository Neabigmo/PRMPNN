PROTEIN_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
RNA_ALPHABET = "ACGU"
PROTEIN_BACKBONE_NAMES = {"N", "CA", "C", "O"}
RNA_SAFE_NAMES = {"P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'"}
RNA_SLOTS = tuple(range(4, 16))


def protein_atom_physics(aa: str, nm: str) -> tuple[float, float, float, float, float]:
    """Return (formal_q, esp_dipole_q, donor, acceptor, aromatic)."""
    fq, eq, d, a, ar = 0.0, 0.0, 0.0, 0.0, 0.0
    if nm == "N" and aa != "P":
        eq, d = 0.28, 1.0
    elif nm == "O":
        eq, a = -0.50, 1.0
    elif aa == "R":
        if nm in {"NH1", "NH2"}:
            fq, eq, d = 0.5, 0.55, 1.0
        elif nm == "NE":
            fq, eq, d = 0.25, 0.35, 1.0
    elif aa == "K" and nm == "NZ":
        fq, eq, d = 1.0, 0.85, 1.0
    elif aa == "H":
        if nm in {"CG", "ND1", "CD2", "CE1", "NE2"}:
            ar = 1.0
        if nm in {"ND1", "NE2"}:
            fq, eq, d, a = 0.20, 0.15, 1.0, 1.0
    elif aa == "D" and nm in {"OD1", "OD2"}:
        fq, eq, a = -0.5, -0.60, 1.0
    elif aa == "E" and nm in {"OE1", "OE2"}:
        fq, eq, a = -0.5, -0.60, 1.0
    elif aa == "N":
        if nm == "OD1":
            eq, a = -0.50, 1.0
        elif nm == "ND2":
            eq, d = 0.35, 1.0
    elif aa == "Q":
        if nm == "OE1":
            eq, a = -0.50, 1.0
        elif nm == "NE2":
            eq, d = 0.35, 1.0
    elif aa == "S" and nm == "OG":
        d, a = 1.0, 1.0
    elif aa == "T" and nm == "OG1":
        d, a = 1.0, 1.0
    elif aa == "Y":
        if nm in {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}:
            ar = 1.0
        elif nm == "OH":
            d, a = 1.0, 1.0
    elif aa == "F" and nm in {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"}:
        ar = 1.0
    elif aa == "W":
        if nm not in PROTEIN_BACKBONE_NAMES and nm != "CB":
            ar = 1.0
        if nm == "NE1":
            eq, d = 0.25, 1.0
    elif aa == "C" and nm == "SG":
        eq, d = -0.15, 0.5
    elif aa == "M" and nm == "SD":
        eq, a = -0.20, 0.5
    return fq, eq, d, a, ar


def rna_atom_physics(base: str, nm: str) -> tuple[float, float, float, float, float]:
    """Return (formal_q, esp_dipole_q, donor, acceptor, aromatic)."""
    if nm in {"OP1", "OP2", "OP3"}:
        return -0.5, -0.65, 0.0, 1.0, 0.0
    if nm == "P":
        return -0.2, 0.0, 0.0, 0.0, 0.0
    if nm == "O2'":
        return 0.0, -0.15, 1.0, 1.0, 0.0
    if nm in {"O4'", "O5'", "O3'"}:
        return 0.0, -0.35, 0.0, 0.7, 0.0
    if nm in RNA_SAFE_NAMES:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    fq, eq, d, a, ar = 0.0, 0.0, 0.0, 0.0, 1.0
    if base == "A":
        if nm == "N6":
            eq, d, ar = 0.38, 1.0, 0.0
        elif nm in {"N1", "N3", "N7"}:
            eq, a = -0.52, 1.0
    elif base == "C":
        if nm == "N4":
            eq, d, ar = 0.38, 1.0, 0.0
        elif nm == "O2":
            eq, a, ar = -0.56, 1.0, 0.0
        elif nm == "N3":
            eq, a = -0.56, 1.0
    elif base == "G":
        if nm == "N1":
            eq, d = 0.28, 1.0
        elif nm == "N2":
            eq, d, ar = 0.38, 1.0, 0.0
        elif nm == "O6":
            eq, a, ar = -0.58, 1.0, 0.0
        elif nm in {"N3", "N7"}:
            eq, a = -0.54, 1.0
    elif base == "U":
        if nm == "N3":
            eq, d = 0.30, 1.0
        elif nm in {"O2", "O4"}:
            eq, a, ar = -0.57, 1.0, 0.0
    return fq, eq, d, a, ar


