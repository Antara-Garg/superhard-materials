from mp_api.client import MPRester
import pandas as pd
import numpy as np
from pymatgen.core import Element, Composition

def is_valid_composition(formula_str):
    try:
        comp = Composition(formula_str)
        for el in comp.elements:
            if el.Z in ALL_EXCLUDED:
                return False
        return True
    except:
        return False

API_KEY = "sjwvcm439XM2HDX3u3OehuPOJwqWAiGu"

# Elements to exclude
NOBLE_GASES = {2, 10, 18, 36, 54, 86}
EXCLUDED_Z = {1, 43}
HIGH_Z_EXCLUDED = {z for z in range(84, 119) if z not in {90, 92}}
ALL_EXCLUDED = NOBLE_GASES | EXCLUDED_Z | HIGH_Z_EXCLUDED

# FETCHING THE DATA FROM MATERIALS PROJECT
with MPRester(API_KEY) as mpr:
    docs = mpr.materials.elasticity.search(
        fields=[
            "material_id",
            "formula_pretty",
            "bulk_modulus",       # dict with "vrh", "reuss", "voigt"
            "shear_modulus",      # dict with "vrh", "reuss", "voigt"
            "youngs_modulus",
            "homogeneous_poisson",
        ]
    )

print(f"Raw elasticity entries fetched: {len(docs)}")

# EXTRACTING VRH (Voigt-Reuss-Hill) average values for B and G 
# Calculates Elasticity
elasticity_map = {}
for doc in docs:
    try:
        B = doc.bulk_modulus.get("vrh")  if isinstance(doc.bulk_modulus,  dict) \
            else getattr(doc.bulk_modulus,  "vrh", None)
        G = doc.shear_modulus.get("vrh") if isinstance(doc.shear_modulus, dict) \
            else getattr(doc.shear_modulus, "vrh", None)

        if B is None or G is None:
            continue
        B, G = float(B), float(G)
        if B <= 0 or G <= 0:
            continue

        Y  = (9 * B * G) / (3 * B + G)
        nu = (3 * B - 2 * G) / (2 * (3 * B + G))

        elasticity_map[doc.material_id] = {
            "B_GPa"  : B,
            "G_GPa"  : G,
            "Y_GPA"  : Y,
            "poisson": nu,
        }
    except Exception as ex:
        continue

print(f"Entries with valid moduli: {len(elasticity_map)}")

# FETCH STRUCTURE OF COMPOUNDS
BATCH_SIZE = 1000
material_ids = list(elasticity_map.keys())
batches = [material_ids[i:i+BATCH_SIZE]
           for i in range(0, len(material_ids), BATCH_SIZE)]

structure_docs = []
with MPRester(API_KEY) as mpr:
    for i, batch in enumerate(batches):
        try:
            batch_docs = mpr.materials.search(
                material_ids=batch,
                fields=[
                    "material_id",
                    "formula_pretty",
                    "symmetry",
                    "density",
                    "density_atomic", 
                    "volume",
                    "nsites",
                    "structure",
                    "nelements",
                ]
            )
            structure_docs.extend(batch_docs)
        except Exception as ex:
            continue

print(f"Structure docs fetched: {len(structure_docs)}")

# FILTERING THE DATA
records = []
for doc in structure_docs:
    formula = doc.formula_pretty

    # nelements filter (2-4)
    if doc.nelements < 2 or doc.nelements > 4:
        continue

    # composition filter
    if not is_valid_composition(formula):
        continue

    mid = doc.material_id
    if mid not in elasticity_map:
        continue

    # symmetry object changed in new API → use doc.symmetry
    try:
        sg_num         = doc.symmetry.number
        sg_symbol      = doc.symmetry.symbol
        crystal_system = str(doc.symmetry.crystal_system)
        point_group    = doc.symmetry.point_group
    except Exception:
        sg_num = sg_symbol = crystal_system = point_group = None

    volume       = doc.volume
    nsites       = doc.nsites
    vol_per_atom = doc.density_atomic   # Å³/atom directly from API
    density      = doc.density

    records.append({
        "material_id"    : mid,
        "formula"        : formula,
        "spacegroup_num" : sg_num,
        "spacegroup_sym" : sg_symbol,
        "crystal_system" : crystal_system,
        "point_group"    : point_group,
        "volume_A3"      : volume,
        "nsites"         : nsites,
        "vol_per_atom"   : vol_per_atom,
        "density_gcm3"   : density,
        "B_GPa"          : elasticity_map[mid]["B_GPa"],
        "G_GPa"          : elasticity_map[mid]["G_GPa"],
        "Y_GPA"          : elasticity_map[mid]["Y_GPA"],
        "poisson"        : elasticity_map[mid]["poisson"],
        "structure"      : doc.structure,
    })

df = pd.DataFrame(records)
print(f"After merging and filtering: {len(df)} entries")

# ELEMENTAL PROPERTIES
# gets the properties of the elemental constituents
# saves them as sum, difference, largest and smallest
# gives 20 x 4 = 80 features

def safe_get(el, prop):
    try:
        val = getattr(el, prop)
        return float(val) if val is not None else np.nan
    except Exception:
        return np.nan

ELEMENTAL_PROPS = {
    "atomic_number"          : lambda e: safe_get(e, "Z"),
    "atomic_mass"            : lambda e: safe_get(e, "atomic_mass"),
    "period"                 : lambda e: safe_get(e, "row"),
    "group"                  : lambda e: safe_get(e, "group"),
    "mendeleev_number"       : lambda e: safe_get(e, "mendeleev_no"),
    "atomic_radius"          : lambda e: safe_get(e, "atomic_radius"),
    "covalent_radius"        : lambda e: safe_get(e, "atomic_radius_calculated"),
    "ionic_radius"           : lambda e: safe_get(e, "average_ionic_radius"),
    "pauling_en"             : lambda e: safe_get(e, "X"),
    "n_valence_electrons"    : lambda e: safe_get(e, "nvalence"),
    "melting_point"          : lambda e: safe_get(e, "melting_point"),
    "boiling_point"          : lambda e: safe_get(e, "boiling_point"),
    "density_element"        : lambda e: safe_get(e, "density_of_solid"),
    "specific_heat"          : lambda e: safe_get(e, "specific_heat_capacity"),
    "heat_of_fusion"         : lambda e: safe_get(e, "heat_of_fusion"),
    "heat_of_vaporization"   : lambda e: safe_get(e, "heat_of_vaporization"),
    "thermal_conductivity"   : lambda e: safe_get(e, "thermal_conductivity"),
    "cohesive_energy"        : lambda e: safe_get(e, "cohesive_energy"),
    "polarizability"         : lambda e: safe_get(e, "dipole_polarizability"),
    "first_ionization_energy": lambda e: float(e.ionization_energies[0])
                                          if hasattr(e, "ionization_energies")
                                          and len(e.ionization_energies) > 0
                                          else np.nan,
}

def get_el_props(element_symbol):
    el = Element(element_symbol)
    return {prop: func(el) for prop, func in ELEMENTAL_PROPS.items()}


def compute_sdls_features(composition_obj):
    if not isinstance(composition_obj, Composition):
        composition_obj = Composition(composition_obj)

    elements = [str(el) for el in composition_obj.elements]
    amounts  = [composition_obj.get_atomic_fraction(el)
                for el in composition_obj.elements]

    prop_matrix = {}
    for el_sym in elements:
        props = get_el_props(el_sym)
        for prop_name, val in props.items():
            prop_matrix.setdefault(prop_name, []).append(val)

    features = {}
    for prop_name, values in prop_matrix.items():
        vals    = np.array(values, dtype=float)
        fracs   = np.array(amounts, dtype=float)
        all_nan = np.all(np.isnan(vals))

        features[f"{prop_name}_sum"]      = float(np.nansum(fracs * vals)) \
                                             if not all_nan else np.nan
        features[f"{prop_name}_diff"]     = float(np.nanmax(vals) - np.nanmin(vals)) \
                                             if not all_nan else np.nan
        features[f"{prop_name}_largest"]  = float(np.nanmax(vals)) \
                                             if not all_nan else np.nan
        features[f"{prop_name}_smallest"] = float(np.nanmin(vals)) \
                                             if not all_nan else np.nan
    return features

# STRUCTURAL FEATURES
CRYSTAL_SYS_MAP = {
    "triclinic": 0, "monoclinic": 1, "orthorhombic": 2,
    "tetragonal": 3, "trigonal": 4, "hexagonal": 5, "cubic": 6,
}

def compute_structural_features(row):
    struct = row["structure"]
    sg_num = row["spacegroup_num"]
    cs     = str(row["crystal_system"]).lower().replace("crystalsystem.", "") \
              if row["crystal_system"] else ""
    pg     = row["point_group"] if row["point_group"] else ""

    has_inversion = int(any(c in pg for c in
                        ["-1", "i", "m-3", "m-3m", "4/m", "4/mmm",
                         "6/m", "6/mmm", "mmm", "2/m", "-3", "-3m"]))
    polar_pgs = {"1","2","m","mm2","4","4mm","3","3m","6","6mm"}
    has_polar = int(pg in polar_pgs)

    try:
        Z = struct.composition.num_atoms / \
            struct.composition.reduced_composition.num_atoms
        reduced_vol = struct.volume / Z
    except Exception:
        reduced_vol = row["vol_per_atom"]

    try:
        abc        = [struct.lattice.a, struct.lattice.b, struct.lattice.c]
        anisotropy = max(abc) / min(abc)
    except Exception:
        anisotropy = np.nan

    try:
        total_Z    = sum(el.Z * struct.composition[el]
                         for el in struct.composition.elements)
        el_density = total_Z / struct.volume
    except Exception:
        el_density = np.nan

    vol_per_atom = row["vol_per_atom"]

    try:
        gilman_el_density = sum(
            el.nvalence * struct.composition.get_atomic_fraction(el)
            for el in struct.composition.elements
        ) / vol_per_atom if vol_per_atom else np.nan
    except Exception:
        gilman_el_density = np.nan

    try:
        outer_el_density = sum(
            el.nvalence * struct.composition.get_atomic_fraction(el)
            for el in struct.composition.elements
        ) / vol_per_atom if vol_per_atom else np.nan
    except Exception:
        outer_el_density = np.nan

    return {
        "sg_number"          : sg_num,
        "crystal_system_enc" : CRYSTAL_SYS_MAP.get(cs, -1),
        "has_inversion"      : has_inversion,
        "has_polar_axis"     : has_polar,
        "reduced_volume"     : reduced_vol,
        "density_struct"     : row["density_gcm3"],
        "anisotropy"         : anisotropy,
        "electron_density"   : el_density,
        "vol_per_atom"       : vol_per_atom,
        "gilman_el_density"  : gilman_el_density,
        "outer_shell_el_den" : outer_el_density,
    }

# FEATURE MATRIX 
all_features = []
for idx, row in df.iterrows():
    try:
        comp_obj    = Composition(row["formula"])
        comp_feat   = compute_sdls_features(comp_obj)
        struct_feat = compute_structural_features(row)

        combined = {
            "material_id"    : row["material_id"],
            "formula"        : row["formula"],
            "spacegroup_num" : row["spacegroup_num"],
            "spacegroup_sym" : row["spacegroup_sym"],
            "crystal_system" : row["crystal_system"],
            "point_group"    : row["point_group"],
            "B_GPa"          : row["B_GPa"],
            "G_GPa"          : row["G_GPa"],
            "Y_GPA"          : row["Y_GPA"],
            "poisson"        : row["poisson"],
            **comp_feat,
            **struct_feat,
        }
        all_features.append(combined)

    except Exception as ex:
        print(f"Skipping {row['material_id']} ({row['formula']}): {ex}")
        continue

feature_df = pd.DataFrame(all_features)
feature_df.dropna(axis=1, how="all", inplace=True)

# SAVING THE DATA IN A CSV FILE
output_path = "superhard_training_set.csv"
feature_df.to_csv(output_path, index=False)

print(f"\nFinal dataset shape : {feature_df.shape}")
print(f"Saved {output_path}")
print(feature_df[["formula", "B_GPa", "G_GPa", "Y_GPA", "poisson"]].head())