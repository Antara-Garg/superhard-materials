from mp_api.client import MPRester
import pandas as pd
import numpy as np
from pymatgen.core import Element, Composition

API_KEY = "sjwvcm439XM2HDX3u3OehuPOJwqWAiGu"

# TAKING ALL THE COMPOUNDS AS THE PAPER'S OUTPUT MANUALLY
# the paper has taken the data for screening from pcd which is a paid database
# thus we have taken the compounds manually from materials project
# some of these compounds' data is not available in MP, which are thus discarded
TABLE_S1_COMPOUNDS = [
    ("BN", 216), ("BN", 160), ("BN", 186), ("B1.1N0.9", 216),
    ("B2W", 191), ("B4W", 194), ("B2W", 194), ("B5W2", 194),
    ("B2Mo", 191), ("B2.33Nb", 191), ("B2.4Nb", 191), ("B2Ta", 191),
    ("B4.3W2", 194), ("B5W2", 166), ("CW", 187), ("B2Mo0.909", 191),
    ("CTa", 225), ("B4Mo", 194), ("C0.98W", 187), ("C0.997Ta", 225),
    ("C0.99Ta", 225), ("C0.984Ta", 225), ("C0.98Ta", 225), ("C0.97Ta", 225),
    ("C0.958Ta", 225), ("C0.95Ta", 225), ("C0.94Ta", 225), ("B3Re", 194),
    ("B4Mo1.05Nb1.95", 71), ("B2Mo", 166), ("CMo", 187), ("B5Mo2", 166),
    ("CMo", 225), ("B2Ta1.5W1.5", 127), ("C0.9Ta", 225), ("C0.90Ta", 225),
    ("NNb", 187), ("C0.87Ta", 225), ("CV", 225), ("C0.887Ta", 225),
    ("C0.82W", 225), ("CNb0.2Ta0.8", 225), ("NNb", 194), ("CRe", 194),
    ("C0.97V", 225), ("CMo", 194), ("N0.98Nb", 194), ("C0.96V", 225),
    ("C0.81Ta", 225), ("N0.9Nb", 187), ("BMo", 63), ("N0.95Nb", 194),
    ("B4.03Mo2", 166), ("C0.90V", 225), ("CRe", 225), ("CHf0.5Ta0.5", 225),
    ("BW", 63), ("BCMo0.9W1.1", 63), ("BN", 42), ("C0.765Ta", 225),
    ("CMo", 194), ("B2Tc", 194), ("C0.76Ta", 225), ("NTa", 186),
    ("B2Re", 194), ("N0.975Nb", 225), ("N0.98Nb", 225), ("BTa0.2W0.8", 63),
    ("N0.968Nb", 225), ("B2Os", 59), ("BCMo1.2Nb0.8", 63), ("N0.95Nb", 225),
    ("CNb0.5Ta0.5", 225), ("C0.93Hf0.5Ta0.5", 225), ("B2Os1.15W1.85", 58),
    ("NNb0.98", 225), ("NNb", 225), ("N0.93Nb", 225), ("N0.9Nb", 225),
    ("N0.89Nb", 225), ("NTa", 187), ("CHf0.2Ta0.8", 225), ("NTa", 225),
    ("BHf0.2W0.8", 63), ("BTa", 63), ("B4Cr2.67V0.33", 71), ("B2OsW2", 58),
    ("C0.96Nb0.57Ta0.43", 225), ("CNb0.6Ta0.4", 225), ("BW", 141),
    ("B4MoRu2", 71), ("NNb", 194), ("CSi", 225), ("CMo0.5Ta0.5", 225),
    ("BCMo2", 63), ("CRe0.5W0.5", 225), ("B2FeW2", 127), ("B2Ru1.25W1.75", 58),
    ("B4Cr1.88Mo1.12", 71), ("B2Ru", 59), ("CMo0.5W0.5", 187), ("BMo", 141),
    ("N0.9Ta", 187), ("NNb0.84", 166), ("B2Mo0.6V0.4", 191), ("C0.75Ta", 166),
    ("N0.96Ta", 225), ("B4Fe2Mo", 71), ("N0.80Nb", 139), ("NV", 111),
    ("B2Re1.5Ta1.5", 127), ("C0.67Ta0.67V0.33", 166), ("B2FeW2", 71),
    ("N0.77Nb", 119), ("CTa0.7W0.3", 225), ("C0.82Mo0.5Nb0.5", 225),
    ("B2Re0.85Ta0.15", 194), ("BReW", 140), ("CTa0.53V0.47", 225),
    ("B3.65Pd1.82W1.33", 166), ("N0.80Ta", 187), ("CNb0.8Ta0.2", 225),
    ("C0.72Mo", 225), ("B2Mo1.75Ru1.25", 58), ("N0.83Ta", 187),
    ("C0.64Mo", 194), ("C0.75Mo", 225), ("B2Os1.2V1.8", 58),
    ("B4Co2Mo", 71), ("B2Fe1.25W1.75", 127), ("CTa0.5V0.5", 225),
    ("C0.82Mo0.6Nb0.4", 225), ("B3Os2", 194), ("B3CoW3", 63), ("C0.7Mo", 225),
    ("CTa0.8Zr0.2", 225), ("BTaW", 140), ("B2CrMo2", 127), ("C0.681Mo", 225),
    ("MoN", 225), ("CW2", 164), ("B2Re0.91V0.09", 194), ("B3Cr1.8W3.2", 140),
    ("BTa0.75W1.25", 140), ("CTa0.82W0.18", 225), ("NTa0.83", 225),
    ("CRu2", 164), ("C0.67Mo", 225), ("B2Mo2Os", 58), ("COs", 187),
    ("C0.83Mo0.5Nb0.5", 225), ("B3Ru2", 194), ("CNb0.54V0.46", 225),
    ("CW2", 162), ("MoN", 187), ("CW2", 162), ("B1.98N0.33Ti", 191),
    ("B2CoW2", 71), ("CNb0.5V0.5", 225), ("B3NiW3", 63), ("B2CoMo2", 71),
    ("C0.5Ta", 194), ("B2Nb1.5Re1.5", 127), ("NTa", 189), ("B5Ir2.5Mo2.5", 71),
    ("C0.953W2", 162), ("NTa", 191), ("BV0.6W0.4", 63), ("C0.52W", 194),
    ("BMo1.1W0.9", 140), ("C0.78Mo0.78Nb0.22", 225), ("MoN", 194),
    ("B3CoMo3", 63), ("BMoRe", 140), ("NW", 225), ("BW2", 140),
    ("C0.5N0.5Ta", 225), ("BRe0.6V0.4", 141), ("CMo0.46W0.36", 225),
    ("CW2", 60), ("C0.5W", 194), ("C0.5Ta0.23W0.77", 194),
    ("C0.96Mo0.87Ta0.13", 225), ("C0.46Ta", 194), ("B2Os0.5W0.5", 194),
    ("CV0.5W0.5", 225), ("CHf0.5Mo0.5", 225), ("NV", 225),
    ("BCMo1.7Rh0.3", 63), ("N0.96V", 225), ("N0.996V", 225), ("C0.48W", 194),
    ("N0.99V", 225), ("MoN", 164), ("N0.98V", 225), ("C0.84W2", 162),
    ("C0.67Mo0.67Ta0.33", 225), ("N0.95V", 225), ("N0.91V", 225),
    ("B2NiW2", 71), ("BTi0.4W0.6", 63), ("N0.89V", 225),
    ("C0.78Mo0.73Ta0.27", 225), ("B2CoTa", 62), ("C0.603N0.371Nb", 225),
    ("C0.46W", 194), ("BMo0.9Nb0.1", 141), ("CCr0.1Ta0.9", 225),
    ("C0.63Mo0.75Nb0.25", 225), ("Ir3Nb", 221), ("B2Os0.7W0.3", 194),
    ("C0.5Mo0.60Ta0.40", 194), ("C0.5N0.5Nb", 225), ("BCMo1.65Zr0.35", 63),
    ("BRe1.2V0.8", 140), ("N0.50Ta", 194), ("N0.5Ta", 194), ("NW", 187),
    ("CW0.4Zr0.6", 225), ("MoN", 164), ("C0.83Mo0.5Zr0.5", 225),
    ("B2IrMo2", 58), ("C0.5Mo", 194), ("C0.5Mo0.12Ta0.88", 194),
    ("C0.942Nb0.942Zr0.058", 225), ("CTi0.55W0.45", 225),
    ("CMo0.5Zr0.5", 225), ("C0.82Cr0.18Ta0.82", 225), ("BHf0.06W1.94", 140),
    ("BFe0.66Re1.34", 140), ("BRe2.8Ta0.2", 63), ("Ir3V", 221),
    ("C0.48Mo", 194), ("Ir3Ta", 221), ("C0.3N0.7Nb", 225), ("Mo2N2", 194),
    ("CRe2W3", 213), ("BMo0.5Ru0.5", 62), ("CTi0.49W0.51", 225),
    ("NNb0.77Ti0.23", 225), ("B2Os2.4Ti1.6", 189), ("C0.67Mo", 194),
    ("NNb0.8Ti0.2", 225), ("C0.5Mo0.7Nb0.3", 194), ("MoN", 194),
    ("B2Mo0.3Os0.7", 194), ("C0.67V0.55W0.45", 225), ("B3Re5.8Ta1.2", 186),
    ("C0.46Mo", 194), ("N0.45Ta", 194), ("C0.5Re", 194), ("Ir3W", 194),
    ("BMo0.86V0.14", 141), ("MoN", 186), ("Ir3Mo", 194), ("C0.654Mo", 194),
    ("BCMo1.65Ta0.35", 63), ("N0.75Tc", 225),
]

# FETCHING ELEMENTAL VALUES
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

# SUM DIFFERENCE LARGEST SMALLEST 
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

# FETCHING STRUCTURAL FEATURES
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

# SEARCHING THE DATA IN MP AND DESCARDING THE NOT AVAILABLE COMPOUNDS
records = []

with MPRester(API_KEY) as mpr:
    for i, (formula, sg) in enumerate(TABLE_S1_COMPOUNDS):
        try:
            results = mpr.materials.search(
                formula=formula,
                spacegroup_number=sg,
                fields=[
                    "material_id",
                    "formula_pretty",
                    "symmetry",
                    "density",
                    "density_atomic",
                    "volume",
                    "nsites",
                    "structure",
                ]
            )

            if not results:
                print(f"[{i+1}/{len(TABLE_S1_COMPOUNDS)}] NOT FOUND: {formula}, SG {sg}")
                records.append({
                    "formula_query"  : formula,
                    "sg_query"       : sg,
                    "material_id"    : None,
                    "formula"        : formula,
                    "spacegroup_num" : sg,
                    "spacegroup_sym" : None,
                    "crystal_system" : None,
                    "point_group"    : None,
                    "volume_A3"      : np.nan,
                    "nsites"         : np.nan,
                    "vol_per_atom"   : np.nan,
                    "density_gcm3"   : np.nan,
                    "structure"      : None,
                })
                continue

            doc = results[0]

            try:
                sg_num         = doc.symmetry.number
                sg_symbol      = doc.symmetry.symbol
                crystal_system = str(doc.symmetry.crystal_system)
                point_group    = doc.symmetry.point_group
            except Exception:
                sg_num = sg; sg_symbol = crystal_system = point_group = None

            records.append({
                "formula_query"  : formula,
                "sg_query"       : sg,
                "material_id"    : doc.material_id,
                "formula"        : doc.formula_pretty,
                "spacegroup_num" : sg_num,
                "spacegroup_sym" : sg_symbol,
                "crystal_system" : crystal_system,
                "point_group"    : point_group,
                "volume_A3"      : doc.volume,
                "nsites"         : doc.nsites,
                "vol_per_atom"   : doc.density_atomic,
                "density_gcm3"   : doc.density,
                "structure"      : doc.structure,
            })
            print(f"[{i+1}/{len(TABLE_S1_COMPOUNDS)}] OK: {formula} SG{sg} → {doc.material_id}")

        except Exception as ex:
            print(f"[{i+1}/{len(TABLE_S1_COMPOUNDS)}] ERROR: {formula} SG{sg}: {ex}")
            continue

df = pd.DataFrame(records)
print(f"\nTotal records: {len(df)}  |  Found: {df['material_id'].notna().sum()}  |  Missing: {df['material_id'].isna().sum()}")

# FEATURE MATRIX with the paper's predicted B and G values also
PAPER_VALUES = {
    ("BN", 216)             : (370.4456, 375.7708),
    ("BN", 160)             : (375.6447, 372.3516),
    ("BN", 186)             : (372.5078, 370.7393),
    ("B1.1N0.9", 216)       : (372.1665, 365.2656),
    ("B2W", 191)            : (346.8825, 241.0972),
    ("B4W", 194)            : (315.2493, 227.3721),
    ("B2W", 194)            : (322.119,  221.9783),
    ("B5W2", 194)           : (327.3862, 219.0632),
    ("B2Mo", 191)           : (322.5343, 218.15),
    ("B2.33Nb", 191)        : (305.3077, 217.8188),
    ("B2.4Nb", 191)         : (306.5213, 217.1913),
    ("B2Ta", 191)           : (310.7968, 214.7584),
    ("B4.3W2", 194)         : (319.3216, 214.6884),
    ("B5W2", 166)           : (323.3349, 213.3051),
    ("CW", 187)             : (384.4973, 212.0319),
    ("CTa", 225)            : (323.2166, 210.4228),
    ("B4Mo", 194)           : (302.9713, 209.9521),
    ("NNb", 187)            : (318.5439, 202.578),
    ("CV", 225)             : (307.478,  199.9887),
    ("BW", 63)              : (358.784,  192.9944),
    ("BCMo0.9W1.1", 63)     : (370.4138, 192.4682),
    ("BTa", 63)             : (300.0818, 186.206),
    ("CSi", 225)            : (312.0894, 182.9941),
    ("MoN", 225)            : (346.0268, 171.4416),
    ("NTa", 186)            : (356.4076, 191.4914),
    ("NTa", 225)            : (342.3178, 186.3634),
    ("NW", 225)             : (397.5958, 165.6844),
    ("Ir3Nb", 221)          : (312.185,  157.0731),
    ("Ir3V", 221)           : (303.3037, 153.2596),
    ("Ir3Ta", 221)          : (317.416,  153.1794),
    ("Mo2N2", 194)          : (314.6139, 153.0213),
    ("Ir3W", 194)           : (346.8903, 151.2844),
    ("Ir3Mo", 194)          : (337.6759, 150.931),
    ("N0.75Tc", 225)        : (357.3303, 150.2552),
}

all_features = []
for _, row in df.iterrows():
    try:
        comp_feat = compute_sdls_features(Composition(row["formula"]))

        struct_feat = compute_structural_features(row) \
                      if row["structure"] is not None \
                      else {k: np.nan for k in compute_structural_features(
                              df[df["structure"].notna()].iloc[0]).keys()}

        key = (row["formula_query"], int(row["sg_query"]))
        paper_B, paper_G = PAPER_VALUES.get(key, (np.nan, np.nan))

        combined = {
            "formula_query"  : row["formula_query"],
            "sg_query"       : row["sg_query"],
            "material_id"    : row["material_id"],
            "formula"        : row["formula"],
            "spacegroup_num" : row["spacegroup_num"],
            "spacegroup_sym" : row["spacegroup_sym"],
            "crystal_system" : row["crystal_system"],
            "point_group"    : row["point_group"],
            "paper_B_GPa"    : paper_B,
            "paper_G_GPa"    : paper_G,
            **comp_feat,
            **struct_feat,
        }
        all_features.append(combined)

    except Exception as ex:
        print(f"Skipping {row['formula']}: {ex}")
        continue

feature_df = pd.DataFrame(all_features)
feature_df.dropna(axis=1, how="all", inplace=True)

# SAVE IN A CSV FILE
output_path = "table_s1_screening_dataset.csv"
feature_df.to_csv(output_path, index=False)

print(f"\nFinal dataset shape : {feature_df.shape}")
print(f"Saved {output_path}")
print(feature_df[["formula", "spacegroup_num", "paper_B_GPa", "paper_G_GPa"]].head(10))