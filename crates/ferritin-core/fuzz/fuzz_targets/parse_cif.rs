//! Any text must parse to `Ok` or `Err`, never panic, and so must every
//! operation on a structure the parser accepted.
#![no_main]

use ferritin_core::columns::TopologyColumns;
use ferritin_core::{AtomCollection, load_model_from_string, load_structure_from_string};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    if let Ok(model) = load_model_from_string(text, "cif") {
        // Parsed symmetry data is only used when expanded.
        for assembly in &model.symmetry.assemblies {
            if let Ok(units) = model.assembly_units(&assembly.id) {
                let _ = units.iter().map(|u| u.coords().count()).sum::<usize>();
            }
        }
        if let Ok(units) = model.crystal_units() {
            let _ = units.iter().map(|u| u.coords().count()).sum::<usize>();
        }
        let _ = TopologyColumns::from_model(&model);
        let ac = AtomCollection::from(&model);
        let _ = ac.to_model();
        let _ = ac.iter_residues().count();
    }
    if let Ok(ac) = load_structure_from_string(text, "cif") {
        let _ = ac.to_model();
        let _ = ac.iter_chains().map(|c| c.residue_count()).sum::<usize>();
        let _ = ac.filter(&vec![true; ac.get_size()]);
    }
});
