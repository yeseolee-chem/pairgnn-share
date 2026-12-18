"""chem.py: reactant assembly and regio products for make_ts_rows.py.

The two public functions (assemble, enumerate_products) have the call signatures and return shapes that
make_ts_rows.run() uses, and their output was matched against the committed d1_manifest.csv
(dataset_generation/design/jobs/regenerate_manifest.slurm).
The chemistry helpers (dipole_roles, dpl_atoms, lower, build_product, ring_system, candidate_centers, canon, mirror,
orientation, mapped_reaction) are self-contained copies of the same functions in the interior-reaction enumeration
(enumerate_interior.py), not imports. Differences from those copies: dipole_roles takes the backbone SMARTS (triad) in
place of the dipole number; build_product keeps the reactant chiral tags (dimethylcyclooctyne centres are inherited)
and clears bond directions (the 2-butene E/Z is applied by enumerate_ts); orientation keeps only the plain enumeration
(the regio test needs the mirror-folded sets, not the norbornene frame).
"""
import itertools

from rdkit import Chem

CW, CCW, UNSPEC = Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW, Chem.ChiralType.CHI_UNSPECIFIED
SINGLE, DOUBLE, TRIPLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE
_DPL = Chem.MolFromSmarts("[#6;!a]=,#[#6;!a]")


def assemble(template, fragment):
    """RDKit canonical SMILES of template with its [*] bonded to fragment at the fragment's [*]; None = template."""
    t = Chem.MolFromSmiles(template)
    if fragment is not None:
        f = Chem.MolFromSmiles(fragment)
        for m in (t, f):
            for a in m.GetAtoms():
                if a.GetAtomicNum() == 0:
                    a.SetAtomMapNum(1)
        t = Chem.RemoveHs(Chem.molzip(t, f))
    return Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(t)))


def dipole_roles(dmol, triad):
    hits = dmol.GetSubstructMatches(Chem.MolFromSmarts(triad), uniquify=True)
    if len(hits) != 1:
        raise ValueError(f"dipole pattern {triad}: {len(hits)} hits")
    return hits[0]                                        # (t_other, c, t_anion)


def dpl_atoms(pmol):
    hits = pmol.GetSubstructMatches(_DPL, uniquify=True)
    if len(hits) != 1:
        raise ValueError(f"dipolarophile reacting bond: {len(hits)} hits")
    return tuple(sorted(hits[0]))


def lower(bt):
    return DOUBLE if bt == TRIPLE else SINGLE


def build_product(dmol, pmol, roles, pa, orient):
    """Product mol (atoms: dipole then dipolarophile, input order), new-ring atoms, formed bonds (product indices)."""
    nd = dmol.GetNumAtoms()
    t_other, c, t_anion = roles
    p1, p2 = pa
    a, b = (p1, p2) if orient == 0 else (p2, p1)
    rw = Chem.RWMol(Chem.CombineMols(dmol, pmol))
    for i in (t_anion, c):
        rw.GetAtomWithIdx(i).SetFormalCharge(0)
    for u, v in ((c, t_other), (p1 + nd, p2 + nd)):
        bd = rw.GetBondBetweenAtoms(u, v)
        bd.SetBondType(lower(bd.GetBondType()))
        bd.SetStereo(Chem.BondStereo.STEREONONE)
    rw.AddBond(t_anion, a + nd, SINGLE)
    rw.AddBond(t_other, b + nd, SINGLE)
    m = rw.GetMol()
    for bd in m.GetBonds():
        bd.SetBondDir(Chem.BondDir.NONE)
    Chem.SanitizeMol(m)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    ring = (t_other, c, t_anion, a + nd, b + nd)
    return m, ring, ((t_anion, a + nd), (t_other, b + nd))


def ring_system(m, ring):
    S = set(ring)
    rings = [set(r) for r in m.GetRingInfo().AtomRings()]
    changed = True
    while changed:
        changed = False
        for r in rings:
            if len(r & S) >= 2 and not r <= S:
                S |= r
                changed = True
    return S


def candidate_centers(m, system):
    si = Chem.FindPotentialStereo(Chem.Mol(m), cleanIt=True, flagPossible=True)
    return sorted(x.centeredOn for x in si if x.type == Chem.StereoType.Atom_Tetrahedral
                  and m.GetAtomWithIdx(x.centeredOn).GetAtomicNum() == 6 and x.centeredOn in system)


def canon(mm):
    m2 = Chem.Mol(mm)
    Chem.AssignStereochemistry(m2, cleanIt=True, force=True)
    return Chem.MolToSmiles(m2)


def mirror(mm):
    m2 = Chem.Mol(mm)
    for a in m2.GetAtoms():
        t = a.GetChiralTag()
        if t == CW:
            a.SetChiralTag(CCW)
        elif t == CCW:
            a.SetChiralTag(CW)
    return m2


def orientation(dmol, pmol, roles, pa, orient):
    prod, ring, formed = build_product(dmol, pmol, roles, pa, orient)
    cands = candidate_centers(prod, ring_system(prod, ring))
    classes = set()
    for bits in itertools.product((0, 1), repeat=len(cands)):
        mm = Chem.Mol(prod)
        for i, bt in zip(cands, bits):
            mm.GetAtomWithIdx(i).SetChiralTag(CW if bt else CCW)
        s = canon(mm)
        classes.add(min(s, canon(mirror(mm))))
    return dict(prod=prod, ring=ring, formed=formed, classes=classes)


def mapped_reaction(dmol, pmol):
    """Mapped reactants: map = position + 1, dipole atoms then dipolarophile atoms (the product side is enumerate_ts's)."""
    nd = dmol.GetNumAtoms()
    dm, pm = Chem.Mol(dmol), Chem.Mol(pmol)
    for i, a in enumerate(dm.GetAtoms()):
        a.SetAtomMapNum(i + 1)
    for i, a in enumerate(pm.GetAtoms()):
        a.SetAtomMapNum(nd + i + 1)
    return Chem.MolToSmiles(dm, canonical=False) + "." + Chem.MolToSmiles(pm, canonical=False)


def enumerate_products(dipole, dipolarophile, typ, bond, triad):
    """One dict per regio: tmpl {1..5: map number} (1-3 = t_other, c, t_anion; 4 = bonded to t_anion, 5 = to t_other),
    product_mapped (canonical, maps of mapped_reaction), react_mapped. r1 = t_anion on the reacting atom written first
    in the dipolarophile; the second orientation is a regio of its own unless its mirror-folded stereo set is the same."""
    dmol, pmol = Chem.MolFromSmiles(dipole), Chem.MolFromSmiles(dipolarophile)
    roles, pa = dipole_roles(dmol, triad), dpl_atoms(pmol)
    want = TRIPLE if bond == "triple" else DOUBLE
    if pmol.GetBondBetweenAtoms(*pa).GetBondType() != want:
        raise ValueError(f"reacting bond is not {bond}: {dipolarophile}")
    o = [orientation(dmol, pmol, roles, pa, k) for k in (0, 1)]
    react = mapped_reaction(dmol, pmol)
    out = []
    for r in (o[:1] if o[0]["classes"] == o[1]["classes"] else o):
        pm = Chem.Mol(r["prod"])
        for a in pm.GetAtoms():
            a.SetAtomMapNum(a.GetIdx() + 1)
        out.append(dict(tmpl={k + 1: i + 1 for k, i in enumerate(r["ring"])}, product_mapped=Chem.MolToSmiles(pm),
                        react_mapped=react))
    return out
